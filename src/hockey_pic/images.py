from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


SUPPORTED_EXTENSIONS = {".cr2", ".cr3", ".heic", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
RAW_EXTENSIONS = {".cr2", ".cr3"}


@dataclass(frozen=True)
class ImageMetrics:
    width: int
    height: int
    sharpness: float
    exposure: float
    technical_quality: float


def discover_images(root: Path) -> list[Path]:
    root = root.expanduser().resolve()
    if root.is_file():
        return [root] if root.suffix.lower() in SUPPORTED_EXTENSIONS else []
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def prepare_preview(source: Path, destination: Path, max_dimension: int) -> ImageMetrics:
    destination.parent.mkdir(parents=True, exist_ok=True)
    image = _open_image(source)
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)
    metrics = measure_quality(image)
    image.save(destination, "JPEG", quality=90, optimize=True)
    return metrics


def measure_quality(image: Image.Image) -> ImageMetrics:
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    if min(gray.shape) < 3:
        raise ValueError("Image is too small to analyze")

    laplacian = (
        -4 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    sharpness_raw = float(np.var(laplacian))
    sharpness = 100.0 * (1.0 - np.exp(-sharpness_raw / 500.0))

    clipped_dark = float(np.mean(gray < 5))
    clipped_bright = float(np.mean(gray > 250))
    median = float(np.median(gray)) / 255.0
    midpoint_penalty = min(1.0, abs(median - 0.48) / 0.48)
    exposure = 100.0 * max(
        0.0,
        1.0 - 1.8 * clipped_dark - 2.2 * clipped_bright - 0.45 * midpoint_penalty,
    )
    # A geometric score prevents a well-exposed but completely blurred frame
    # from passing the inexpensive pre-inference quality gate.
    technical = sharpness**0.65 * exposure**0.35
    return ImageMetrics(
        width=image.width,
        height=image.height,
        sharpness=round(sharpness, 1),
        exposure=round(exposure, 1),
        technical_quality=round(technical, 1),
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _open_image(path: Path) -> Image.Image:
    if path.suffix.lower() == ".heic":
        from pillow_heif import register_heif_opener

        register_heif_opener()
    if path.suffix.lower() not in RAW_EXTENSIONS:
        image = Image.open(path)
        image.load()
        return image

    import rawpy

    with rawpy.imread(str(path)) as raw:
        rgb = raw.postprocess(
            use_camera_wb=True,
            no_auto_bright=False,
            output_bps=8,
        )
    return Image.fromarray(rgb)
