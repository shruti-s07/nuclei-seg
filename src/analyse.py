"""Post-hoc error analysis from cached label files (no re-segmentation).

  python -m src.analyse --out results/test --masks data/test/masks

Writes f1_vs_iou.csv (F1 at stricter IoU thresholds) and error_taxonomy.csv
(why objects fail to match: merges, splits, misses, false positives; see
evaluate.error_taxonomy for the definitions).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import error_taxonomy, evaluate
from .io import load_gt_mask


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--masks", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]
    f1_rows, tax_rows = [], []
    for mdir in sorted(d for d in (out / "labels").iterdir() if d.is_dir()):
        f1s = {t: [] for t in thresholds}
        for f in sorted(mdir.glob("*.npy")):
            gt, pred = load_gt_mask(Path(a.masks) / f"{f.stem}.png"), np.load(f)
            for t in thresholds:
                f1s[t].append(evaluate(gt, pred, t)["f1"])
            # merges count only GT objects >= 100 px (real nuclei, see biology.MIN_AREA);
            # merge_events_any also counts nucleus + tiny annotated speck
            t = error_taxonomy(gt, pred, merge_min_area=100)["counts"]
            t["merge_events_any"] = error_taxonomy(gt, pred)["counts"]["merge_events"]
            tax_rows.append(dict(method=mdir.name, image=f.stem, **t))
        f1_rows.append(dict(method=mdir.name, **{f"f1@{t}": np.mean(v) for t, v in f1s.items()}))
    f1 = pd.DataFrame(f1_rows)
    per_image = pd.DataFrame(tax_rows)
    tax = per_image.drop(columns="image").groupby("method").sum().reset_index()
    f1.to_csv(out / "f1_vs_iou.csv", index=False)
    per_image.to_csv(out / "error_taxonomy_per_image.csv", index=False)
    tax.to_csv(out / "error_taxonomy.csv", index=False)
    print(f1.round(3).to_string(index=False)); print()
    print(tax.set_index("method").T.to_string())


if __name__ == "__main__":
    main()
