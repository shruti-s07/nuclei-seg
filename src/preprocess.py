"""Background subtraction and smoothing (all in raw-count units)."""
import numpy as np
from scipy import ndimage as ndi
from skimage import restoration


def estimate_background(img: np.ndarray, method: str = "rolling_ball", size: float = 50) -> np.ndarray:
    """Estimate the slowly varying background under the nuclei.

    method="gaussian":     blur with sigma=size. Cheap, but nuclei themselves
                           leak into the blur, so it OVER-estimates background
                           near bright/crowded regions.
    method="rolling_ball": roll a ball of radius=size under the intensity
                           surface (skimage). Follows the lowest envelope, so
                           objects don't contaminate it, provided the radius is
                           LARGER than a nucleus (nuclei here are up to ~45 px long).
    """
    if method == "gaussian":
        return ndi.gaussian_filter(img, sigma=size)
    if method == "rolling_ball":
        return restoration.rolling_ball(img, radius=size)
    raise ValueError(f"unknown method {method!r}")


def subtract_background(img: np.ndarray, method: str = "rolling_ball", size: float = 50) -> np.ndarray:
    """img - background, clipped at 0 (negative counts are meaningless noise)."""
    out = img - estimate_background(img, method, size)
    return np.clip(out, 0, None).astype(np.float32)


def smooth(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Gaussian smoothing. Suppresses pixel noise that would create spurious
    threshold crossings and spurious watershed peaks, at the cost of blurring
    the boundary between touching nuclei (keep sigma small, ~1-2 px)."""
    return ndi.gaussian_filter(img, sigma=sigma).astype(np.float32)
