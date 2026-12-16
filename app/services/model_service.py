"""EfficientNet-B0 loading, preprocessing, and face PAD inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import timm
from PIL import Image, UnidentifiedImageError


MODEL_INPUT_SIZE = 224
MODEL_MEAN = (0.485, 0.456, 0.406)
MODEL_STD = (0.229, 0.224, 0.225)
CLASS_NAMES = ("Spoof", "Live")


class ModelLoadingError(RuntimeError):
    """Raised when the trained checkpoint cannot be loaded safely."""


class InvalidImageError(ValueError):
    """Raised when an image cannot be decoded or preprocessed."""


def select_device() -> torch.device:
    """Select CUDA, Apple MPS, or CPU in that priority order."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def preprocess_image(image: Image.Image) -> torch.Tensor:
    """Validate and convert an RGB PIL image to an EfficientNet-B0 tensor."""
    if not isinstance(image, Image.Image):
        raise InvalidImageError("Input must be a PIL image.")

    try:
        rgb_image = image.convert("RGB")
        rgb_image = rgb_image.resize((MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), Image.Resampling.BILINEAR)
    except (OSError, ValueError) as exc:
        raise InvalidImageError("The image could not be decoded or resized.") from exc

    array = np.asarray(rgb_image, dtype=np.float32) / 255.0
    for channel, (mean, std) in enumerate(zip(MODEL_MEAN, MODEL_STD)):
        array[:, :, channel] = (array[:, :, channel] - mean) / std

    tensor = torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1)
    return tensor.unsqueeze(0)


def load_image(path_or_file: Any) -> Image.Image:
    """Open an image from a filesystem path or binary file object."""
    try:
        image = Image.open(path_or_file)
        image.load()
        return image
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError("The uploaded file is not a valid readable image.") from exc


class EfficientNetPadModel:
    """Loads and runs the trained two-class EfficientNet-B0 checkpoint."""

    def __init__(self, checkpoint_path: str | Path, device: torch.device | None = None):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = device or select_device()
        self.model = self._load_model()

    def _load_model(self) -> torch.nn.Module:
        if not self.checkpoint_path.is_file():
            raise ModelLoadingError(
                "Trained checkpoint not found. Copy best_efficientnet_b0.pth "
                "to models/best_efficientnet_b0.pth."
            )

        try:
            model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=2)
            checkpoint = torch.load(
                self.checkpoint_path,
                map_location="cpu",
                weights_only=False,
            )

            if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
                raise ModelLoadingError(
                    "Invalid checkpoint structure: model_state_dict key is missing."
                )

            state_dict = checkpoint["model_state_dict"]
            if not isinstance(state_dict, dict):
                raise ModelLoadingError("The model_state_dict checkpoint value is invalid.")

            model.load_state_dict(state_dict, strict=True)
            model.to(self.device)
            model.eval()
            return model
        except ModelLoadingError:
            raise
        except RuntimeError as exc:
            raise ModelLoadingError(
                "Checkpoint is incompatible with EfficientNet-B0 num_classes=2."
            ) from exc
        except Exception as exc:
            raise ModelLoadingError("The trained model checkpoint could not be loaded.") from exc

    def predict(self, image: Image.Image) -> dict[str, Any]:
        """Predict Spoof or Live and return class probabilities."""
        tensor = preprocess_image(image).to(self.device)

        with torch.inference_mode():
            logits = self.model(tensor)
            if logits.ndim != 2 or logits.shape != (1, 2):
                raise RuntimeError("Model returned an unexpected output shape.")
            probabilities = torch.softmax(logits, dim=1)[0]

        values = probabilities.detach().cpu().float().tolist()
        predicted_class = int(probabilities.argmax().item())

        return {
            "predicted_class": predicted_class,
            "predicted_label": CLASS_NAMES[predicted_class],
            "confidence": float(values[predicted_class]),
            "probabilities": {
                "Spoof": float(values[0]),
                "Live": float(values[1]),
            },
        }
