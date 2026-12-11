"""Label-free QC: can agreement between two methods predict accuracy without ground truth?

  python -m src.qc --labels results/test/labels --per-image results/test/per_image.csv \
        --out results/test/qc

For each image, score classical against Cellpose as if Cellpose were the ground truth
(object-level F1 at IoU 0.5; F1 is symmetric, so the choice of reference does not
matter) and take the count ratio. Neither needs annotations. Then ask whether this
agreement tracks the TRUE F1 against the hand annotations (Spearman rank correlation,
because we care about ranking images for review, not about a linear fit).

Built-in blind spot: if both methods make the SAME mistake (e.g. both merge the same
touching pair), they agree and the image looks fine.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .evaluate import evaluate


def agreement(labels_dir, a="classical", b="cellpose") -> pd.DataFrame:
    rows = []
    for f in sorted((Path(labels_dir) / a).glob("*.npy")):
        pa, pb = np.load(f), np.load(Path(labels_dir) / b / f.name)
        r = evaluate(pb, pa)  # treat b as reference; F1 is symmetric anyway
        rows.append(dict(image=f.stem, agreement_f1=r["f1"], agreement_iou=r["mean_matched_iou"],
                         count_ratio=pa.max() / max(pb.max(), 1)))
    return pd.DataFrame(rows)


def spearman_ci(x, y, n_boot=2000, seed=0):
    """Spearman rho with a bootstrap 95% CI (resampling images)."""
    x, y = np.asarray(x), np.asarray(y)
    rho, p = spearmanr(x, y)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) > 0 and np.ptp(y[i]) > 0:
            boots.append(spearmanr(x[i], y[i])[0])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(rho=rho, p=p, ci_low=lo, ci_high=hi, n=len(x))


def flag_overlap(signal_badness, true_badness, k):
    """Practical QC question: if we review the k images the label-free signal calls worst,
    how many of the k truly worst images do we catch? Chance level is k*k/n."""
    worst_signal = set(np.argsort(-np.asarray(signal_badness))[:k])
    worst_truth = set(np.argsort(-np.asarray(true_badness))[:k])
    return len(worst_signal & worst_truth)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--per-image", required=True, help="per_image.csv from src.pipeline (has true F1)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    ag = agreement(a.labels)
    truth = pd.read_csv(a.per_image).pivot(index="image", columns="method", values=["f1", "rel_count_error"])
    truth.columns = [f"true_{m}_{c}" for c, m in truth.columns]
    df = ag.merge(truth, left_on="image", right_index=True)
    df["true_mean_f1"] = df[["true_classical_f1", "true_cellpose_f1"]].mean(axis=1)
    df.to_csv(out / "qc_per_image.csv", index=False)

    tests = {
        "agreement F1 vs classical true F1": ("agreement_f1", "true_classical_f1"),
        "agreement F1 vs Cellpose true F1": ("agreement_f1", "true_cellpose_f1"),
        "agreement F1 vs mean true F1": ("agreement_f1", "true_mean_f1"),
        "count ratio vs classical rel. count error": ("count_ratio", "true_classical_rel_count_error"),
    }
    res = pd.DataFrame({name: spearman_ci(df[x], df[y]) for name, (x, y) in tests.items()}).T
    # badness: low F1 is bad; for counts, a ratio far from 1 / a large |error| is bad
    def badness(col):
        v = df[col].to_numpy(dtype=float)
        if col == "count_ratio":
            return np.abs(np.log(v))
        if "count_error" in col:
            return np.abs(v)
        return -v
    k = max(1, round(0.1 * len(df)))
    res["worst10pct_overlap"] = [flag_overlap(badness(x), badness(y), k) for x, y in tests.values()]
    res["worst10pct_k"] = k
    res["chance_overlap"] = k * k / len(df)
    res.to_csv(out / "qc_correlations.csv")
    plot(df, res, out / "qc_scatter.png")
    pd.set_option("display.width", 160)
    print(res.round(3).to_string())


def plot(df, res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, (y, name) in zip(axes[:2], [("true_classical_f1", "agreement F1 vs classical true F1"),
                                         ("true_cellpose_f1", "agreement F1 vs Cellpose true F1")]):
        ax.scatter(df.agreement_f1, df[y], s=14, color="0.25")
        r = res.loc[name]
        ax.set_title(f"rho {r.rho:.2f} (95% CI {r.ci_low:.2f} to {r.ci_high:.2f})", fontsize=9)
        ax.set_xlabel("classical vs Cellpose F1 (no ground truth)")
        ax.set_ylabel(y.replace("_", " "))
    ax = axes[2]
    ax.scatter(df.count_ratio, df.true_classical_rel_count_error * 100, s=14, color="0.25")
    r = res.loc["count ratio vs classical rel. count error"]
    ax.set_title(f"rho {r.rho:.2f} (95% CI {r.ci_low:.2f} to {r.ci_high:.2f})", fontsize=9)
    ax.set_xlabel("count ratio classical / Cellpose"); ax.set_ylabel("classical count error vs GT (%)")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()
