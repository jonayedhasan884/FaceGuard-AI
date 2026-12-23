"""Face-only ArcFace embedding extraction and identity comparison."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import onnxruntime as ort
from insightface.app import FaceAnalysis
from insightface.utils import face_align
from PIL import Image, ImageDraw


EMBEDDING_DIMENSION = 512


class FaceVerificationError(ValueError):
    """Base face verification error."""


class NoVerificationFaceError(FaceVerificationError):
    """No face detected."""


class MultipleVerificationFacesError(FaceVerificationError):
    """More than one face detected."""


class InvalidFaceEmbeddingError(FaceVerificationError):
    """Invalid face embedding."""


@dataclass(frozen=True)
class FaceEmbeddingResult:
    embedding: list[float]
    face_crop: Image.Image
    aligned_face: Image.Image
    annotated_image: Image.Image


@dataclass(frozen=True)
class FaceVerificationResult:
    verified: bool
    similarity: float
    threshold: float


@lru_cache(maxsize=1)
def _load_face_analysis() -> FaceAnalysis:
    """Load only face detection and recognition models."""
    available = ort.get_available_providers()
    providers = [
        provider
        for provider in ("CoreMLExecutionProvider", "CPUExecutionProvider")
        if provider in available
    ]

    if not providers:
        raise RuntimeError("No supported ONNX Runtime execution provider is available.")

    analyzer = FaceAnalysis(
        name="buffalo_l",
        providers=providers,
        allowed_modules=["detection", "recognition"],
    )
    analyzer.prepare(ctx_id=0, det_size=(640, 640))
    return analyzer


class FaceVerificationService:
    """Extract face-only embeddings and compare identities."""

    def __init__(self, threshold: float = 0.50) -> None:
        if not -1.0 <= threshold <= 1.0:
            raise ValueError("Threshold must be between -1 and 1.")

        self.threshold = float(threshold)
        self._analyzer = None

    @property
    def analyzer(self) -> FaceAnalysis:
        """Load ArcFace models only when face extraction is first requested."""
        if self._analyzer is None:
            self._analyzer = _load_face_analysis()
        return self._analyzer

    def extract_embedding(self, image: Image.Image) -> FaceEmbeddingResult:
        """Detect one face, crop it, align it, and extract its embedding."""
        rgb = np.asarray(image.convert("RGB"))
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])

        faces = self.analyzer.get(bgr)

        if len(faces) == 0:
            raise NoVerificationFaceError("No face was detected.")

        if len(faces) > 1:
            raise MultipleVerificationFacesError(
                "Multiple faces detected. Please provide one face only."
            )

        face = faces[0]

        # Crop only the detected face region for display or preview.
        x1, y1, x2, y2 = [
            int(round(value)) for value in face.bbox
        ]

        height, width = rgb.shape[:2]
        x1 = max(0, min(x1, width))
        x2 = max(0, min(x2, width))
        y1 = max(0, min(y1, height))
        y2 = max(0, min(y2, height))

        if x2 <= x1 or y2 <= y1:
            raise NoVerificationFaceError("Invalid face crop.")

        face_crop = Image.fromarray(rgb[y1:y2, x1:x2].copy())

        # Draw a visible bounding box around the detected face.
        annotated_image = image.convert("RGB").copy()
        draw = ImageDraw.Draw(annotated_image)
        box_width = max(3, min(width, height) // 250)
        draw.rectangle(
            (x1, y1, x2, y2),
            outline=(0, 255, 0),
            width=box_width,
        )

        # Align the face using detected facial landmarks.
        if face.kps is None:
            raise NoVerificationFaceError(
                "Facial landmarks could not be detected."
            )

        aligned = face_align.norm_crop(
            bgr,
            landmark=face.kps,
            image_size=112,
        )

        aligned_rgb = np.ascontiguousarray(aligned[:, :, ::-1])
        aligned_face = Image.fromarray(aligned_rgb.copy())

        # InsightFace already extracted this embedding from its aligned face.
        embedding = np.asarray(
            face.normed_embedding,
            dtype=np.float32,
        )

        if embedding.shape != (EMBEDDING_DIMENSION,):
            raise InvalidFaceEmbeddingError("Expected a 512D embedding.")

        if not np.all(np.isfinite(embedding)):
            raise InvalidFaceEmbeddingError("Embedding contains invalid values.")

        norm = float(np.linalg.norm(embedding))
        if norm <= 0:
            raise InvalidFaceEmbeddingError("Embedding has zero magnitude.")

        embedding = embedding / norm

        return FaceEmbeddingResult(
            embedding=embedding.astype(float).tolist(),
            face_crop=face_crop,
            aligned_face=aligned_face,
            annotated_image=annotated_image,
        )

    def compare_embeddings(
        self,
        registered_embedding: list[float],
        submitted_embedding: list[float],
    ) -> FaceVerificationResult:
        """Compare two face embeddings using cosine similarity."""
        registered = np.asarray(registered_embedding, dtype=np.float32)
        submitted = np.asarray(submitted_embedding, dtype=np.float32)

        if registered.shape != (EMBEDDING_DIMENSION,):
            raise InvalidFaceEmbeddingError("Invalid registered embedding.")

        if submitted.shape != (EMBEDDING_DIMENSION,):
            raise InvalidFaceEmbeddingError("Invalid submitted embedding.")

        if not np.all(np.isfinite(registered)) or not np.all(
            np.isfinite(submitted)
        ):
            raise InvalidFaceEmbeddingError("Embedding contains invalid values.")

        registered_norm = float(np.linalg.norm(registered))
        submitted_norm = float(np.linalg.norm(submitted))

        if registered_norm <= 0 or submitted_norm <= 0:
            raise InvalidFaceEmbeddingError("Cannot compare zero embeddings.")

        similarity = float(
            np.dot(registered, submitted)
            / (registered_norm * submitted_norm)
        )
        similarity = float(np.clip(similarity, -1.0, 1.0))

        return FaceVerificationResult(
            verified=similarity >= self.threshold,
            similarity=similarity,
            threshold=self.threshold,
        )
