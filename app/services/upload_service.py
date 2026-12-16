"""Secure temporary upload validation and cleanup."""

from __future__ import annotations

import io
import time
import uuid
from pathlib import Path

from PIL import Image, UnidentifiedImageError


class UploadValidationError(ValueError):
    """Raised when an uploaded file fails validation."""


def validate_and_save_upload(
    file_storage,
    upload_dir: Path,
    allowed_extensions: frozenset[str],
    allowed_mime_types: frozenset[str],
    max_bytes: int,
) -> tuple[Path, Image.Image]:
    """Validate, decode, and save an uploaded image under a random filename."""
    if file_storage is None or not file_storage.filename:
        raise UploadValidationError("An image file is required.")

    filename = file_storage.filename
    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if extension not in allowed_extensions:
        raise UploadValidationError("Unsupported image extension.")

    if file_storage.mimetype not in allowed_mime_types:
        raise UploadValidationError("Unsupported image MIME type.")

    payload = file_storage.read(max_bytes + 1)
    if len(payload) > max_bytes:
        raise UploadValidationError("The upload exceeds the configured size limit.")
    if not payload:
        raise UploadValidationError("The uploaded file is empty.")

    try:
        with Image.open(io.BytesIO(payload)) as verified:
            verified.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise UploadValidationError("The uploaded file is corrupted or is not an image.") from exc

    try:
        image = Image.open(io.BytesIO(payload))
        image.load()
        actual_format = (image.format or "").upper()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise UploadValidationError("The uploaded file could not be decoded.") from exc

    expected_formats = {"jpg": "JPEG", "jpeg": "JPEG", "png": "PNG", "webp": "WEBP"}
    if actual_format != expected_formats[extension]:
        raise UploadValidationError("The file content does not match its declared image format.")

    upload_dir.mkdir(parents=True, exist_ok=True)
    random_name = f"{uuid.uuid4().hex}.{extension}"
    saved_path = upload_dir / random_name

    try:
        with saved_path.open("xb") as output:
            output.write(payload)
    except OSError as exc:
        raise UploadValidationError("The upload could not be stored temporarily.") from exc

    return saved_path, image.convert("RGB")


def cleanup_upload(saved_path: Path | None) -> None:
    """Remove a temporary upload immediately after processing."""
    if saved_path is not None:
        try:
            saved_path.unlink(missing_ok=True)
        except OSError:
            pass


def cleanup_expired_uploads(upload_dir: Path, retention_minutes: int) -> int:
    """Remove expired temporary upload files and return the cleanup count."""
    cutoff = time.time() - max(retention_minutes, 0) * 60
    removed = 0
    upload_dir.mkdir(parents=True, exist_ok=True)
    for candidate in upload_dir.iterdir():
        if candidate.is_file() and candidate.stat().st_mtime < cutoff:
            try:
                candidate.unlink()
                removed += 1
            except OSError:
                pass
    return removed
