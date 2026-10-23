"""Image file -> amplitude transmission mask (AC-17, ``LoadMaskFn``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from optray.contracts.source_imaging_types import Mask

# Rec.709 luminance weights on the stored channel values (no gamma decoding); sum to 1.
_LUMA = np.array([0.2126, 0.7152, 0.0722])


def _intensity(image: Image.Image) -> np.ndarray:
    """Pixel intensity I as float64, shape (ny, nx), at the file's native bit depth."""
    if image.mode in ("P", "PA", "RGBA", "RGBa", "CMYK", "YCbCr", "LAB", "HSV", "RGBX"):
        image = image.convert("RGB")
    elif image.mode in ("LA", "La"):
        image = image.convert("L")
    elif image.mode == "1":
        image = image.convert("L")
    data = np.asarray(image, dtype=np.float64)
    if data.ndim == 3:
        data = data @ _LUMA
    return data


def load_mask(path: Path, width_mm: float) -> Mask:
    """Load an 8/16-bit grayscale or RGB image as ``t = sqrt(I / I_max)`` (I_max = brightest pixel).

    The alpha channel of RGBA / LA / PA images is dropped, not composited: transparent pixels keep their
    stored colour. Shape ``(ny, nx)`` follows the file; ``dx_mm = dy_mm = width_mm / nx`` (square pixels).
    """
    path = Path(path)
    if not width_mm > 0.0:
        raise ValueError(f"width_mm must be positive, got {width_mm}")
    with Image.open(path) as image:
        intensity = _intensity(image)
    if intensity.ndim != 2 or intensity.size == 0:
        raise ValueError(f"unsupported image shape {intensity.shape}: {path.name}")
    if not np.all(np.isfinite(intensity)) or intensity.min() < 0.0:
        raise ValueError(f"image has negative or non-finite intensity: {path.name}")
    i_max = float(intensity.max())
    if i_max <= 0.0:
        raise ValueError(f"image is entirely black (I_max = 0): {path.name}")
    t = np.sqrt(intensity / i_max)
    pitch = width_mm / t.shape[1]
    return Mask(t=t, dx_mm=pitch, dy_mm=pitch, name=path.stem)
