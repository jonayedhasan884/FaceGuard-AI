from pathlib import Path

import pytest
from PIL import Image

import torch

from app.services.model_service import (
    CLASS_NAMES,
    EfficientNetPadModel,
    InvalidImageError,
    MODEL_INPUT_SIZE,
    ModelLoadingError,
    load_image,
    preprocess_image,
    select_device,
)


TEST_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = TEST_ROOT / "models" / "best_efficientnet_b0.pth"


def test_select_device_returns_supported_device():
    device = select_device()
    assert device.type in {"cuda", "mps", "cpu"}


def test_preprocess_image_has_efficientnet_shape():
    image = Image.new("RGB", (640, 480), (125, 160, 200))

    tensor = preprocess_image(image)

    assert tensor.shape == (1, 3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)
    assert tensor.dtype == torch.float32


def test_preprocess_rejects_invalid_image_type():
    with pytest.raises(InvalidImageError):
        preprocess_image("not-a-pil-image")


def test_load_image_rejects_invalid_content(tmp_path):
    invalid_file = tmp_path / "invalid.png"
    invalid_file.write_bytes(b"not an image")

    with pytest.raises(InvalidImageError):
        load_image(invalid_file)


def test_missing_checkpoint_has_clear_error(tmp_path):
    with pytest.raises(ModelLoadingError, match="Copy best_efficientnet_b0.pth"):
        EfficientNetPadModel(tmp_path / "missing.pth")


def test_real_checkpoint_loading_and_prediction_when_available():
    if not CHECKPOINT_PATH.is_file():
        pytest.skip("Real checkpoint is not present")

    pad_model = EfficientNetPadModel(CHECKPOINT_PATH)
    result = pad_model.predict(Image.new("RGB", (224, 224), (127, 127, 127)))

    assert result["predicted_class"] in (0, 1)
    assert result["predicted_label"] in CLASS_NAMES
    assert 0.0 <= result["confidence"] <= 1.0
    assert set(result["probabilities"]) == {"Spoof", "Live"}
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-5
