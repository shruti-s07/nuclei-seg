"""Classical nuclei segmentation:
Otsu threshold -> distance transform -> peak markers -> watershed -> remove small objects.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage import measure, segmentation
from skimage.feature import peak_local_max


def otsu_threshold(img: np.ndarray, nbins: int = 256) -> float:
    """Otsu's threshold: the cut that maximises between-class variance.

    Histogram the image; for every candidate cut t, split pixels into
    background (<= t) and foreground (> t), with weights w0, w1 and means
    mu0, mu1. Between-class variance is w0*w1*(mu0-mu1)^2; take the t that
    maximises it (equivalent to minimising within-class variance).
    """
    counts, edges = np.histogram(img.ravel(), bins=nbins)
    centers = (edges[:-1] + edges[1:]) / 2
    p = counts / counts.sum()
    w0 = np.cumsum(p)                    # weight of class "<= bin i"
    w1 = 1.0 - w0
    m = np.cumsum(p * centers)           # cumulative mean numerator
    mu_total = m[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mu0 = m / w0
        mu1 = (mu_total - m) / w1
        between = w0 * w1 * (mu0 - mu1) ** 2
    between[~np.isfinite(between)] = 0.0
    return float(centers[np.argmax(between)])


def _remove_small(mask: np.ndarray, min_size: int) -> np.ndarray:
    """Drop connected components with fewer than min_size pixels (version-proof
    replacement for skimage's remove_small_objects, whose argument was renamed)."""
    lab = measure.label(mask)
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[lab]


def segment(img: np.ndarray, min_distance: int = 7, smooth_dt: float = 1.0,
            min_size: int = 30, threshold: float | None = None) -> np.ndarray:
    """img: preprocessed float image (background-subtracted, smoothed).
    Returns int32 label array (0 = background)."""
    t = otsu_threshold(img) if threshold is None else threshold
    mask = img > t
    mask = ndi.binary_fill_holes(mask)
    mask = _remove_small(mask, min_size)

    # Distance transform: each foreground pixel -> distance to nearest background.
    # A round nucleus gives one hill; two touching nuclei give two hills joined by a saddle.
    dist = ndi.distance_transform_edt(mask)
    dist_s = ndi.gaussian_filter(dist, smooth_dt)  # merge jittery sub-peaks

    # Markers = hill tops. min_distance is THE over/under-split knob.
    peaks = peak_local_max(dist_s, min_distance=min_distance, labels=measure.label(mask),
                           exclude_border=False)
    markers = np.zeros(mask.shape, dtype=np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)

    # Flood the inverted distance map from the markers, restricted to the mask.
    labels = segmentation.watershed(-dist_s, markers, mask=mask)

    # Drop fragments below min_size, then relabel 1..N.
    out = np.zeros_like(labels)
    k = 0
    for r in measure.regionprops(labels):
        if r.area >= min_size:
            k += 1
            out[labels == r.label] = k
    return out
