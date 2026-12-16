"""OpenCV Haar-cascade face detection for presentation-attack inference."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class FaceDetectionResult:
    face_count: int
    face_image: Image.Image | None


class NoFaceDetectedError(ValueError):
    """Raised when the Haar cascade cannot find a face."""


class MultipleFacesDetectedError(ValueError):
    """Raised when more than one face makes classification ambiguous."""


class HaarFaceDetector:
    """Detect faces with the OpenCV Haar cascade included in cv2.

    This detector is a lightweight academic research baseline. It may miss low-light,
    profile, occluded, or very small faces and can false-positive on non-face regions.
    """

    def __init__(self) -> None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        if cascade.empty():
            raise RuntimeError("OpenCV Haar cascade could not be loaded.")
        self.cascade = cascade

    def detect_and_crop(self, image: Image.Image) -> FaceDetectionResult:
        rgb = np.asarray(image.convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = self.cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(48, 48),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

        if len(faces) == 0:
            raise NoFaceDetectedError("No face was detected in the image.")
        if len(faces) > 1:
            raise MultipleFacesDetectedError(
                "Multiple faces were detected; upload or capture exactly one face."
            )

        x, y, width, height = (int(value) for value in faces[0])
        height_pixels, width_pixels = rgb.shape[:2]

        margin_x = int(width * 0.12)
        margin_y = int(height * 0.12)
        left = max(0, x - margin_x)
        top = max(0, y - margin_y)
        right = min(width_pixels, x + width + margin_x)
        bottom = min(height_pixels, y + height + margin_y)

        face_image = image.convert("RGB").crop((left, top, right, bottom))
        return FaceDetectionResult(face_count=1, face_image=face_image)
