"""CLI: run segmentation + evaluation on a folder of images.

  python -m src.pipeline --images data/test/images --masks data/test/masks \
        --out results/test --methods classical cellpose

Writes (under --out):
  per_image.csv        one row per (method, image): metrics
  summary.csv          one row per method: macro means + pooled counts
  nuclei_<method>.csv  per-nucleus measurements with outlier flags
  labels/<method>/*.npy  predicted label arrays (reused on re-runs; --force to redo)
  overlays/*.png       GT (green) vs prediction (red) boundaries for a few images
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import classical
from .evaluate import evaluate
from .io import load_gt_mask, load_image, normalise
from .measure import flag_outliers, measure_nuclei
from .preprocess import smooth, subtract_background


def run_classical(raw, bg="rolling_ball", bg_size=50, sigma=0.0, min_distance=11, min_size=30):
    x = raw if bg == "none" else subtract_background(raw, bg, bg_size)
    if sigma > 0:
        x = smooth(x, sigma)
    return classical.segment(x, min_distance=min_distance, min_size=min_size)


def run_cellpose(raw):
    from . import deep
    return deep.segment(raw)


def run_cellpose_cloud(raw):
    """Cellpose-SAM on the Hugging Face Space (GPU). Sends the image off this computer."""
    from . import deep
    return deep.segment_cloud(raw)


RUNNERS = {"cellpose": run_cellpose, "cellpose_cloud": run_cellpose_cloud}


def overlay_rgb(raw, gt, pred) -> np.ndarray:
    """Image with GT boundaries in green (if given) and prediction in red, as uint8 RGB."""
    from skimage.segmentation import find_boundaries
    disp = normalise(raw, 1, 99.7)
    rgb = np.dstack([disp] * 3)
    if gt is not None:
        rgb[find_boundaries(gt, mode="inner")] = (0.1, 1.0, 0.1)
    rgb[find_boundaries(pred, mode="inner")] = (1.0, 0.15, 0.15)
    return (rgb * 255).astype(np.uint8)


def save_overlay(path, raw, gt, preds: dict):
    """Minimal check-your-work figure: image with GT in green and prediction in red."""
    from PIL import Image
    for name, pred in preds.items():
        Image.fromarray(overlay_rgb(raw, gt, pred)).save(f"{path}_{name}.png")


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, g in df.groupby("method"):
        tp, fp, fn = g.tp.sum(), g.fp.sum(), g.fn.sum()
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        rows.append(dict(
            method=method, n_images=len(g), n_gt=g.n_gt.sum(), n_pred=g.n_pred.sum(),
            f1_mean=g.f1.mean(), f1_std=g.f1.std(), precision_mean=g.precision.mean(),
            recall_mean=g.recall.mean(), mean_matched_iou=g.mean_matched_iou.mean(),
            f1_pooled=2 * p * r / max(p + r, 1e-12),
            count_error_total=int(g.count_error.sum()),
            count_error_rel=g.count_error.sum() / g.n_gt.sum(),
            count_abs_error_per_image=g.count_error.abs().mean(),
            pixel_dice_mean=g.pixel_dice.mean(), seconds_per_image=g.seconds.mean()))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="folder of .tif images")
    ap.add_argument("--masks", help="folder of GT mask PNGs (same stems); enables scoring")
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", nargs="+", default=["classical"], choices=["classical", "cellpose", "cellpose_cloud"],
                    help="cellpose = local PyTorch; cellpose_cloud = Hugging Face GPU Space (needs HF_TOKEN)")
    ap.add_argument("--n-overlays", type=int, default=3)
    ap.add_argument("--limit", type=int, help="only the first N images")
    ap.add_argument("--force", action="store_true", help="recompute cached label files")
    # classical knobs (defaults = chosen on the validation split)
    ap.add_argument("--bg", default="rolling_ball", choices=["rolling_ball", "gaussian", "none"])
    ap.add_argument("--bg-size", type=float, default=50)
    ap.add_argument("--sigma", type=float, default=0.0)
    ap.add_argument("--min-distance", type=int, default=11)
    ap.add_argument("--min-size", type=int, default=30)
    a = ap.parse_args(argv)

    out = Path(a.out)
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.images).glob("*.tif"))[: a.limit]
    if not files:
        raise SystemExit(f"no .tif files in {a.images}")
    rows, nuclei = [], {m: [] for m in a.methods}
    for i, f in enumerate(files):
        raw = load_image(f)
        gt = load_gt_mask(Path(a.masks) / f"{f.stem}.png") if a.masks else None
        preds = {}
        for m in a.methods:
            cache = out / "labels" / m / f"{f.stem}.npy"
            cache.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            if cache.exists() and not a.force:
                pred, secs = np.load(cache), float("nan")
                meta = out / "labels" / m / f"{f.stem}.sec"
                if meta.exists():
                    secs = float(meta.read_text())
            else:
                pred = (run_classical(raw, a.bg, a.bg_size, a.sigma, a.min_distance, a.min_size)
                        if m == "classical" else RUNNERS[m](raw))
                secs = time.time() - t0
                np.save(cache, pred)
                (out / "labels" / m / f"{f.stem}.sec").write_text(str(secs))
            preds[m] = pred
            row = dict(method=m, image=f.stem, seconds=secs, n_pred=int(pred.max()))
            if gt is not None:
                row.update(evaluate(gt, pred))
            rows.append(row)
            df = flag_outliers(measure_nuclei(pred, raw))
            df.insert(0, "image", f.stem)
            nuclei[m].append(df)
        if i < a.n_overlays:
            save_overlay(out / "overlays" / f.stem[8:11], raw, gt, preds)
        print(f"[{i+1}/{len(files)}] {f.stem[8:11]} " + " ".join(f"{m}={int(p.max())}" for m, p in preds.items())
              + (f" gt={int(gt.max())}" if gt is not None else ""), flush=True)

    per = pd.DataFrame(rows)
    per.to_csv(out / "per_image.csv", index=False)
    for m, dfs in nuclei.items():
        pd.concat(dfs).to_csv(out / f"nuclei_{m}.csv", index=False)
    if a.masks:
        s = summarise(per)
        s.to_csv(out / "summary.csv", index=False)
        print("\n" + s.round(3).T.to_string(header=False))


if __name__ == "__main__":
    main()
