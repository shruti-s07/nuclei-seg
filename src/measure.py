"""Per-nucleus shape/intensity measurements and outlier flags."""
import numpy as np
import pandas as pd
from skimage import measure

FEATURES = ["area", "mean_intensity", "eccentricity", "solidity"]


def measure_nuclei(labels: np.ndarray, intensity: np.ndarray) -> pd.DataFrame:
    """regionprops -> one row per nucleus. `intensity` must be the RAW image
    (counts), not a normalised or background-subtracted one, so values are
    comparable between images."""
    props = measure.regionprops_table(
        labels, intensity_image=intensity,
        properties=("label", "centroid", "area", "mean_intensity", "eccentricity", "solidity"),
    )
    df = pd.DataFrame(props).rename(columns={"centroid-0": "centroid_y", "centroid-1": "centroid_x"})
    return df


def flag_outliers(df: pd.DataFrame, features=FEATURES, z_thresh: float = 3.0,
                  iqr_k: float = 1.5) -> pd.DataFrame:
    """Add boolean columns <feat>_z and <feat>_iqr, plus outlier_z / outlier_iqr.

    Z-score:  |x - mean| / std > z_thresh. Assumes roughly symmetric data and
              is itself distorted by the outliers it hunts (they inflate std).
    IQR rule: x < Q1 - k*IQR or x > Q3 + k*IQR. Uses quartiles, so it is
              robust to the outliers and to skew (areas are right-skewed).
    Meant to be applied to one population at a time (e.g. one image)."""
    out = df.copy()
    if len(out) == 0:
        for c in ("outlier_z", "outlier_iqr"):
            out[c] = pd.Series(dtype=bool)
        return out
    for f in features:
        x = out[f].to_numpy(dtype=float)
        sd = x.std()
        z = np.abs(x - x.mean()) / sd if sd > 0 else np.zeros_like(x)
        q1, q3 = np.percentile(x, [25, 75])
        iqr = q3 - q1
        out[f + "_z"] = z > z_thresh
        out[f + "_iqr"] = (x < q1 - iqr_k * iqr) | (x > q3 + iqr_k * iqr)
    out["outlier_z"] = out[[f + "_z" for f in features]].any(axis=1)
    out["outlier_iqr"] = out[[f + "_iqr" for f in features]].any(axis=1)
    return out
