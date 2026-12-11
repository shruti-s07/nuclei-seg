"""Loading images and ground-truth masks.

NOTE: this file is named io.py as planned, which collides with the stdlib `io`
module if `src/` ever ends up on sys.path (e.g. `cd src && python pipeline.py`).
Always run from the repo root as a package:  python -m src.pipeline ...
"""
from pathlib import Path

import numpy as np
from PIL import Image
from skimage import measure


def load_gt_mask(path) -> np.ndarray:
    """BBBC039 mask PNG -> int32 label array (0 = background, 1..N = nuclei).

    The PNGs are RGBA, and only the red channel carries information: values
    0..3. They are a *3-colouring*, not instance ids: touching nuclei get
    different values and the same value is reused by nuclei that are far
    apart. So each colour is split into instances with connected components.
    """
    return labels_from_coloured(np.asarray(Image.open(path)))


def labels_from_coloured(arr: np.ndarray) -> np.ndarray:
    """Mask array -> int32 label array. If the array has channels, only the
    first (red) one is used. Works for the BBBC039 3-colouring and for a plain
    label image (one value per nucleus), because each value is split into
    connected components either way."""
    red = arr[..., 0] if arr.ndim == 3 else arr
    labels = np.zeros(red.shape, dtype=np.int32)
    offset = 0
    for value in np.unique(red[red > 0]):
        cc = measure.label(red == value, connectivity=1)  # 4- and 8- agree here
        labels[cc > 0] = cc[cc > 0] + offset
        offset += cc.max()
    return labels


def load_image(path) -> np.ndarray:
    """16-bit TIFF -> float32 array in RAW camera counts (no rescaling).

    We deliberately do NOT scale to 0..1 here: measure.py needs real
    intensities, and different images then stay comparable. Use normalise()
    when a bounded range is wanted.
    """
    import tifffile

    img = tifffile.imread(path)
    if img.ndim != 2:
        raise ValueError(f"expected a 2-D grayscale image, got shape {img.shape}")
    return img.astype(np.float32)


def normalise(img: np.ndarray, p_low: float = 1.0, p_high: float = 99.8) -> np.ndarray:
    """Percentile stretch to [0, 1], clipping outside [p_low, p_high].

    Percentiles instead of min/max so a few hot pixels or one saturated
    debris spot cannot squash everything else into a sliver of the range.
    """
    lo, hi = np.percentile(img, [p_low, p_high])
    if hi <= lo:  # blank image: avoid divide-by-zero
        return np.zeros_like(img, dtype=np.float32)
    return np.clip((img - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
