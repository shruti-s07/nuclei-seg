"""DNA-content (cell-cycle) analysis from Hoechst intensity.

  python -m src.biology --images data/test/images --masks data/test/masks \
        --labels results/test/labels --out results/test/biology

Idea: Hoechst fluorescence summed over a nucleus ~ its DNA content, so the
per-nucleus "integrated intensity" histogram shows a G1 peak (2N) and a G2/M
peak (4N), with S phase in between. We compute it from the GT masks and from
each method's masks ON THE SAME background-subtracted image, so any difference
comes from the masks alone.

Units: each image is scaled so ITS OWN G1 peak sits at 2.0 ("N" units). This
uses only the masks being analysed (no ground truth), as you would in a real
experiment, and cancels staining/exposure differences between wells.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import error_taxonomy, iou_matrix, match
from .io import load_gt_mask, load_image
from .preprocess import subtract_background

SATURATION = 4095  # BBBC039 is effectively 12-bit: 4095 = the camera's ceiling

# Debris gate: objects smaller than this are not cells (annotated specks, micronuclei,
# border slivers; median 31 px vs 645 px for nuclei). Applied to GT and every method alike.
MIN_AREA = 100
# Gates in N units (G1 peak = 2N). Chosen BY HAND at the valleys of the validation-split
# ground-truth histogram (debris removed; G1 peak 1.9 N, S plateau 2.5-3.4, G2 hump peaking
# ~3.8, tail ending ~4.6), then frozen before looking at any test-split result.
GATES = {"sub_G1": (0.0, 1.5), "G1": (1.5, 2.5), "S": (2.5, 3.4), "G2_M": (3.4, 4.6), "above_4N": (4.6, np.inf)}
PHASES = list(GATES)


def background_subtracted(image_path, cache_dir=None) -> np.ndarray:
    """Rolling-ball (r=50) background-subtracted image, cached because it takes ~4 s."""
    image_path = Path(image_path)
    if cache_dir:
        c = Path(cache_dir) / f"{image_path.stem}.npy"
        if c.exists():
            return np.load(c)
    bg = subtract_background(load_image(image_path), "rolling_ball", 50)
    if cache_dir:
        c.parent.mkdir(parents=True, exist_ok=True)
        np.save(c, bg)
    return bg


def integrated_intensity(labels: np.ndarray, bgsub: np.ndarray, raw: np.ndarray | None = None) -> pd.DataFrame:
    """Per object: area, integrated (summed) background-subtracted intensity, and
    whether any of its pixels hit the camera ceiling (saturated -> under-counted)."""
    n = int(labels.max())
    idx = labels.ravel()
    area = np.bincount(idx, minlength=n + 1)[1:]
    total = np.bincount(idx, weights=bgsub.ravel().astype(np.float64), minlength=n + 1)[1:]
    df = pd.DataFrame({"label": np.arange(1, n + 1), "area": area, "integrated": total})
    if raw is not None:
        sat = np.bincount(idx, weights=(raw.ravel() >= SATURATION), minlength=n + 1)[1:]
        df["saturated"] = sat > 0
    return df[df.area > 0].reset_index(drop=True)


def g1_peak(values: np.ndarray) -> float:
    """Most common integrated intensity = the G1 peak (most cells of an asynchronous
    population are in G1). Mode of a kernel density estimate on log scale, which keeps
    the 2x spacing of G1/G2 symmetric. Falls back to the median for tiny samples."""
    v = values[values > 0]
    if len(v) < 20:
        return float(np.median(v))
    from scipy.stats import gaussian_kde
    lv = np.log2(v)
    grid = np.linspace(np.percentile(lv, 1), np.percentile(lv, 99), 512)
    return float(2 ** grid[np.argmax(gaussian_kde(lv)(grid))])


def to_n_units(df: pd.DataFrame) -> pd.DataFrame:
    """Scale integrated intensity so that this image's G1 peak = 2.0 N.
    The peak is found among non-debris objects only."""
    out = df.copy()
    cells = out.loc[out["area"] >= MIN_AREA, "integrated"].to_numpy()
    peak = g1_peak(cells) if len(cells) else np.nan
    out["dna_N"] = 2.0 * out["integrated"] / peak
    return out


def gate(dna_n: np.ndarray, area: np.ndarray | None = None, gates: dict = GATES) -> np.ndarray:
    """Phase name per object; objects below MIN_AREA are 'debris' whatever their DNA."""
    out = np.full(len(dna_n), "unassigned", dtype=object)
    for name, (lo, hi) in gates.items():
        out[(dna_n >= lo) & (dna_n < hi)] = name
    if area is not None:
        out[np.asarray(area) < MIN_AREA] = "debris"
    return out


def fractions(df: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """Fraction of cells (debris excluded) per gate, optionally per group."""
    df = df[df["phase"].isin(PHASES)]
    t = (df.groupby([by, "phase"]).size().unstack("phase", fill_value=0) if by
         else df["phase"].value_counts().to_frame().T)
    t = t.reindex(columns=PHASES, fill_value=0)
    return t.div(t.sum(axis=1), axis=0)


def fit_peaks(dna_n: np.ndarray, lo: float = 1.0, hi: float = 7.0, seed: int = 0) -> dict:
    """2-component Gaussian mixture on log2(DNA) within [lo, hi] N: returns the two
    peak positions (in N) and weights. If Hoechst ~ DNA, G2/G1 should be ~2.0."""
    from sklearn.mixture import GaussianMixture
    v = np.log2(dna_n[(dna_n > lo) & (dna_n < hi)]).reshape(-1, 1)
    gm = GaussianMixture(2, random_state=seed).fit(v)
    order = np.argsort(gm.means_.ravel())
    means = 2 ** gm.means_.ravel()[order]
    sds = np.sqrt(gm.covariances_.ravel()[order])
    w = gm.weights_[order]
    return dict(g1_peak_N=means[0], g2_peak_N=means[1], g2_over_g1=means[1] / means[0],
                g1_weight=w[0], g2_weight=w[1], g1_log2_sd=sds[0], g2_log2_sd=sds[1],
                n_fitted=len(v), _gm=gm, _order=order)


def analyse_image(stem: str, image_dir, mask_dir, label_dirs: dict, cache_dir=None) -> pd.DataFrame:
    """All objects of one image for GT and each method, with DNA (N units), gate and,
    for methods, the error category of each predicted object."""
    raw = load_image(Path(image_dir) / f"{stem}.tif")
    bg = background_subtracted(Path(image_dir) / f"{stem}.tif", cache_dir)
    gt = load_gt_mask(Path(mask_dir) / f"{stem}.png")
    rows = []
    d = to_n_units(integrated_intensity(gt, bg, raw)); d["source"] = "ground_truth"; d["category"] = "ground_truth"
    rows.append(d)
    for name, ldir in label_dirs.items():
        pred = np.load(Path(ldir) / f"{stem}.npy")
        d = to_n_units(integrated_intensity(pred, bg, raw))
        cat = error_taxonomy(gt, pred, merge_min_area=MIN_AREA)["pred_category"]
        d["category"] = cat[d["label"].to_numpy() - 1]
        partner = {j + 1: i + 1 for i, j, _ in match(iou_matrix(gt, pred))}  # matched GT label
        d["gt_partner"] = d["label"].map(partner)
        d["source"] = name
        rows.append(d)
    out = pd.concat(rows, ignore_index=True)
    out.insert(0, "image", stem)
    out["phase"] = gate(out["dna_N"].to_numpy(), out["area"].to_numpy())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--labels", help="folder with one sub-folder of .npy label files per method")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="data/cache/bg_rolling50")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    label_dirs = {d.name: d for d in sorted(Path(a.labels).iterdir()) if d.is_dir()} if a.labels else {}
    stems = sorted(p.stem for p in Path(a.images).glob("*.tif"))
    df = pd.concat([analyse_image(s, a.images, a.masks, label_dirs, a.cache) for s in stems], ignore_index=True)
    df.to_csv(out / "dna_content.csv", index=False)
    report(df, out)


def bootstrap_phase_diff(cells: pd.DataFrame, method: str, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Difference in pooled phase fractions (method - ground truth), with a 95% CI from
    resampling IMAGES with replacement (images, not nuclei, are the independent units:
    nuclei in one well share staining, exposure and treatment)."""
    counts = (cells[cells.source.isin(["ground_truth", method])]
              .groupby(["source", "image", "phase"]).size().unstack("phase", fill_value=0)
              .reindex(columns=PHASES, fill_value=0))
    gt_c, m_c = counts.loc["ground_truth"], counts.loc[method]
    images = gt_c.index.intersection(m_c.index)
    G, M = gt_c.loc[images].to_numpy(float), m_c.loc[images].to_numpy(float)

    def diff(idx):
        g, m = G[idx].sum(0), M[idx].sum(0)
        return m / m.sum() - g / g.sum()

    rng = np.random.default_rng(seed)
    boots = np.array([diff(rng.integers(0, len(images), len(images))) for _ in range(n_boot)])
    est = diff(np.arange(len(images)))
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return pd.DataFrame({"diff": est, "ci_low": lo, "ci_high": hi}, index=PHASES)


def report(df: pd.DataFrame, out: Path):
    sources = ["ground_truth"] + [s for s in df.source.unique() if s != "ground_truth"]
    cells = df[df.phase.isin(PHASES)]
    # 1. cell-cycle fractions per source (debris excluded, but counted)
    fr = fractions(df, "source").reindex(sources)
    fr.insert(0, "n_debris", (df.phase == "debris").groupby(df.source).sum().reindex(sources))
    fr.insert(0, "n_cells", cells.groupby("source").size().reindex(sources))
    fr.to_csv(out / "cell_cycle_fractions.csv")
    # 2. Gaussian-mixture peaks per source (does G2/G1 come out ~2?)
    peaks = pd.DataFrame({s: {k: v for k, v in fit_peaks(cells[cells.source == s].dna_N.to_numpy()).items()
                              if not k.startswith("_")} for s in sources}).T
    peaks.to_csv(out / "gmm_peaks.csv")
    # 3. which error types land in which gate (debris column shows where tiny fragments go)
    if len(sources) > 1:
        by_cat = (df[df.source != "ground_truth"].groupby(["source", "category", "phase"]).size()
                  .unstack("phase", fill_value=0).reindex(columns=["debris"] + PHASES, fill_value=0))
        by_cat.to_csv(out / "phase_by_error_type.csv")
    # 4. counterfactual: method fractions with merges / split fragments removed
    cf = {}
    for s in sources[1:]:
        m = df[df.source == s]
        cf[f"{s}"] = fractions(m).iloc[0]
        cf[f"{s} without merges"] = fractions(m[m.category != "merge"]).iloc[0]
        cf[f"{s} without merges+fragments"] = fractions(m[~m.category.isin(["merge", "split_fragment"])]).iloc[0]
    cf["ground_truth"] = fr.loc["ground_truth", PHASES]
    pd.DataFrame(cf).T.to_csv(out / "fractions_counterfactual.csv")
    # 4b. is each method's shift bigger than image-to-image noise?
    diffs = {s: bootstrap_phase_diff(cells, s) for s in sources[1:]}
    if diffs:
        pd.concat(diffs, names=["source", "phase"]).to_csv(out / "fraction_diff_vs_gt_bootstrap.csv")
    # 4c. boundary bias: integrated intensity of each correctly matched object vs its GT
    # partner, on the same image (no normalisation involved). >1 = masks catch more signal.
    gtv = df[df.source == "ground_truth"].set_index(["image", "label"])
    bias = {}
    for s in sources[1:]:
        m = df[(df.source == s) & (df.category == "correct") & df.gt_partner.notna()]
        keys = list(zip(m.image, m.gt_partner.astype(int)))
        ratio = m.integrated.to_numpy() / gtv.loc[keys, "integrated"].to_numpy()
        area_r = m.area.to_numpy() / gtv.loc[keys, "area"].to_numpy()
        g = gtv.loc[keys, "phase"].to_numpy()
        bias[s] = {"n_pairs": len(m), "dna_ratio_median": np.median(ratio), "area_ratio_median": np.median(area_r),
                   "dna_ratio_median_G1": np.median(ratio[g == "G1"]), "dna_ratio_median_G2_M": np.median(ratio[g == "G2_M"])}
    bias = pd.DataFrame(bias).T
    if len(bias):
        bias.to_csv(out / "boundary_bias.csv")
    # 5. saturation (cells only)
    sat = cells.groupby("source").saturated.mean().reindex(sources)
    sat.to_csv(out / "saturated_fraction.csv")
    json.dump({"min_area_px": MIN_AREA, "gates_N": {k: [v[0], str(v[1])] for k, v in GATES.items()}},
              open(out / "gates.json", "w"), indent=1)
    plot_histograms(cells, sources, out / "dna_histograms.png")
    pd.set_option("display.width", 160)
    print("Cell-cycle fractions (hand gates, N units; debris < %d px excluded):\n" % MIN_AREA, fr.round(3), "\n")
    print("Gaussian mixture peaks:\n", peaks.round(3), "\n")
    if len(sources) > 1:
        plot_by_error_type(df[df.phase != "debris"], sources[1:], out / "dna_by_error_type.png")
        print("Objects per gate by error category:\n", by_cat, "\n")
        print("Counterfactual fractions:\n", pd.DataFrame(cf).T.round(3), "\n")
        print("Boundary bias of correctly matched objects (method / ground truth):\n", bias.round(3), "\n")
        for s, d in diffs.items():
            print(f"{s} - ground truth, percentage points (95% CI over images):")
            print((d * 100).round(2).to_string(), "\n")
    print("Fraction of cells with saturated pixels:\n", sat.round(4))


def _gate_lines(ax):
    for lo, _hi in list(GATES.values())[1:]:
        ax.axvline(lo, color="0.5", lw=0.8, ls="--")


def plot_histograms(df, sources, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bins = np.linspace(0, 8, 81)
    fig, axes = plt.subplots(len(sources), 1, figsize=(7, 2.3 * len(sources)), sharex=True)
    for ax, s in zip(np.atleast_1d(axes), sources):
        v = df[df.source == s].dna_N.to_numpy()
        ax.hist(np.clip(v, 0, 7.99), bins=bins, color="0.35")
        p = fit_peaks(v)
        x = np.linspace(1.0, 7.0, 300)
        gm, order = p["_gm"], p["_order"]
        dens = np.exp(gm.score_samples(np.log2(x).reshape(-1, 1)))  # density in log2 space
        scale = p["n_fitted"] * (bins[1] - bins[0]) / (x * np.log(2))  # -> counts per linear bin
        ax.plot(x, dens * scale, color="tab:red", lw=1.2)
        _gate_lines(ax)
        ax.set_title(f"{s}: G1 {p['g1_peak_N']:.2f} N, G2 {p['g2_peak_N']:.2f} N (ratio {p['g2_over_g1']:.2f}), "
                     f"n={len(v)}", fontsize=9)
        ax.set_ylabel("nuclei")
    np.atleast_1d(axes)[-1].set_xlabel("DNA content (N units; each image's G1 peak = 2N). Dashed: gates")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_by_error_type(df, methods, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cats = ["correct", "merge", "split_fragment", "false_positive", "other"]
    colors = ["0.75", "tab:red", "tab:blue", "tab:orange", "tab:purple"]
    bins = np.linspace(0, 8, 81)
    fig, axes = plt.subplots(len(methods), 1, figsize=(7, 2.5 * len(methods)), sharex=True)
    for ax, m in zip(np.atleast_1d(axes), methods):
        d = df[df.source == m]
        ax.hist([np.clip(d[d.category == c].dna_N, 0, 7.99) for c in cats], bins=bins, stacked=True,
                color=colors, label=cats)
        _gate_lines(ax)
        ax.set_yscale("log"); ax.set_ylabel("objects (log)")
        ax.set_title(f"{m}: DNA content of predicted objects by error type", fontsize=9)
    np.atleast_1d(axes)[0].legend(fontsize=7, ncol=3)
    np.atleast_1d(axes)[-1].set_xlabel("DNA content (N units)")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()
