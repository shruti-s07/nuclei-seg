"""Local web app: upload a nucleus image, segment it, and read the biology off it.

  python -m src.web            then open http://127.0.0.1:5000

Same backend as the CLI. Classical segmentation runs on this computer; Cellpose runs on
the Hugging Face GPU Space (deep.segment_cloud), because Cellpose-SAM is far too slow on
a laptop CPU. Everything else runs locally:
  - DNA content / cell-cycle phases (src.biology, step 6)
  - label-free QC when both methods run (src.qc, step 7)
  - error taxonomy when a ground-truth mask is uploaded (evaluate.error_taxonomy, step 8)
Nothing is saved to disk; results live in the page. Listens on 127.0.0.1 only.

For Cellpose, set a Hugging Face token first:  $env:HF_TOKEN = "hf_..."
"""
import base64
import io as stdio  # our package has its own io.py; keep the stdlib one distinct
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, render_template_string, request
from PIL import Image

from . import classical
from .biology import GATES, MIN_AREA, PHASES, gate, integrated_intensity, to_n_units
from .deep import CloudError
from .evaluate import GT_CATEGORIES, PRED_CATEGORIES, error_taxonomy, evaluate
from .io import labels_from_coloured, normalise
from .measure import flag_outliers, measure_nuclei
from .pipeline import run_cellpose_cloud
from .preprocess import subtract_background

MAX_UPLOAD_MB = 50
MAX_PIXELS = 4096 * 4096  # bigger images would take minutes on a CPU
MAX_MASK_OBJECTS = 5000  # BBBC039 images have up to ~500 nuclei
METHODS = {"classical": ["classical"], "cellpose": ["cellpose"], "both": ["classical", "cellpose"]}
LABELS = {"classical": "CLASSICAL", "cellpose": "CELLPOSE", "ground_truth": "GROUND TRUTH"}
PHASE_NAMES = {"sub_G1": "SUB-G1", "G1": "G1", "S": "S", "G2_M": "G2/M", "above_4N": ">4N"}
GATES_TEXT = "; ".join(f"{p} {lo:g}–{hi:g} N" if np.isfinite(hi) else f"{p} ≥ {lo:g} N"
                       for p, (lo, hi) in GATES.items())
ROOT = Path(__file__).resolve().parent.parent
# Static files live in public/ so Vercel can serve them from its CDN; Flask serves the same folder locally.
app = Flask(__name__, static_folder=str(ROOT / "public" / "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


def _load_qc_reference():
    """Agreement scores of the 50 BBBC039 test images (from `python -m src.qc`), used to
    place a new image's agreement on a known scale. None if not computed yet."""
    p = ROOT / "results" / "test" / "qc" / "qc_per_image.csv"
    c = ROOT / "results" / "test" / "qc" / "qc_correlations.csv"
    if not p.exists():
        return None
    ref = pd.read_csv(p)
    rho = pd.read_csv(c, index_col=0) if c.exists() else None
    return dict(agreement=ref.agreement_f1.to_numpy(), flag_below=float(np.percentile(ref.agreement_f1, 10)),
                rho_classical=float(rho.loc["agreement F1 vs classical true F1", "rho"]) if rho is not None else None,
                rho_cellpose=float(rho.loc["agreement F1 vs Cellpose true F1", "rho"]) if rho is not None else None)


QC_REF = _load_qc_reference()


# ---------- reading uploads ----------

def read_image(data: bytes, filename: str) -> np.ndarray:
    """Uploaded bytes -> 2-D float32 in raw intensity units.

    TIFFs keep their full bit depth (16-bit stays 16-bit, see LEARNING.md step 2).
    PNG/JPEG are read with Pillow; colour images are converted to grayscale,
    which is only right if the nuclei are the bright signal in every channel."""
    if filename.lower().endswith((".tif", ".tiff")):
        import tifffile
        img = tifffile.imread(stdio.BytesIO(data))
        img = np.squeeze(img)
        if img.ndim == 3 and img.shape[-1] in (3, 4):  # RGB(A) TIFF
            img = img[..., :3].mean(axis=-1)
    else:
        pil = Image.open(stdio.BytesIO(data))
        img = np.asarray(pil if pil.mode in ("L", "I", "I;16", "F") else pil.convert("L"))
    if img.ndim != 2:
        raise ValueError(f"expected a single-channel 2-D image, got shape {img.shape}")
    if img.size > MAX_PIXELS:
        raise ValueError(f"image is {img.shape[0]}x{img.shape[1]}; the limit is 4096x4096")
    return img.astype(np.float32)


def read_mask(data: bytes, filename: str) -> np.ndarray:
    if filename.lower().endswith((".tif", ".tiff")):
        import tifffile
        arr = tifffile.imread(stdio.BytesIO(data))
    else:
        arr = np.asarray(Image.open(stdio.BytesIO(data)))
    labels = labels_from_coloured(np.squeeze(arr))
    # A photo uploaded as the mask turns into hundreds of thousands of one-pixel "nuclei",
    # and matching those against the prediction runs out of memory. Real masks have far fewer.
    if labels.max() > MAX_MASK_OBJECTS:
        raise ValueError(f"mask has {labels.max():,} objects; it looks like an image, not a label mask")
    return labels


# ---------- encoding results for the page ----------

def png_data_uri(rgb: np.ndarray) -> str:
    buf = stdio.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def fig_data_uri(fig) -> str:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    FigureCanvasAgg(fig)
    buf = stdio.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def csv_data_uri(text: str) -> str:
    return "data:text/csv;base64," + base64.b64encode(text.encode()).decode()


# ---------- analysis ----------

def dna_table(labels: np.ndarray, bg: np.ndarray, raw: np.ndarray) -> pd.DataFrame:
    """Step 6 for one mask set: DNA content in N units (this mask set's own G1 peak = 2N)
    and a phase per object (debris < MIN_AREA px)."""
    d = to_n_units(integrated_intensity(labels, bg, raw))
    d["phase"] = gate(d["dna_N"].to_numpy(), d["area"].to_numpy())
    return d


def phase_summary(d: pd.DataFrame) -> dict:
    cells = d[d.phase.isin(PHASES)]
    n = len(cells)
    return dict(n_cells=n, n_debris=int((d.phase == "debris").sum()),
                frac={p: (cells.phase == p).mean() if n else float("nan") for p in PHASES},
                few=n < 20)


def dna_histogram(d_method: pd.DataFrame, d_gt: pd.DataFrame | None) -> str:
    """Monochrome DNA histogram for one method: black bars, ground truth as a grey
    outline, gates as dotted lines."""
    import matplotlib
    from matplotlib.figure import Figure  # OO API: safe in a threaded server (no pyplot)
    with matplotlib.rc_context({"font.family": "monospace", "font.size": 8, "axes.linewidth": 1.2}):
        fig = Figure(figsize=(4.6, 2.4), facecolor="white")
        ax = fig.add_subplot()
        bins = np.linspace(0, 8, 41)
        v = d_method.loc[d_method.phase.isin(PHASES), "dna_N"].clip(0, 7.99)
        ax.hist(v, bins=bins, color="black", label="METHOD")
        if d_gt is not None:
            g = d_gt.loc[d_gt.phase.isin(PHASES), "dna_N"].clip(0, 7.99)
            ax.hist(g, bins=bins, histtype="step", lw=1.8, color="0.6", label="GROUND TRUTH")
            ax.legend(fontsize=7, frameon=False, loc="upper right")
        for lo, _hi in list(GATES.values())[1:]:
            ax.axvline(lo, color="black", lw=0.8, ls=":")
        for p, (lo, hi) in GATES.items():
            ax.text((lo + min(hi, 8)) / 2, 1.01, {"sub_G1": "SUB", "G2_M": "G2/M", "above_4N": ">4N"}.get(p, p),
                    transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7)
        ax.set_xlabel("DNA (N)")
        ax.set_ylabel("NUCLEI")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        return fig_data_uri(fig)


# ---------- pixel assets (generated, so nothing is fetched from the internet) ----------

CURSOR_ART = """\
X
XX
XoX
XooX
XoooX
XooooX
XoooooX
XooooooX
XoooooooX
XooooooooX
XoooooXXXXX
XooXooX
XoX XooX
XX  XooX
X    XooX
     XooX
      XX"""


def _png_uri(img: Image.Image) -> str:
    buf = stdio.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _pixel_cursor(scale: int = 2) -> str:
    """Classic arrow cursor drawn pixel by pixel ('X' black, 'o' white), scaled up."""
    rows = CURSOR_ART.splitlines()
    w, h = max(map(len, rows)), len(rows)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch == "X":
                img.putpixel((x, y), (0, 0, 0, 255))
            elif ch == "o":
                img.putpixel((x, y), (255, 255, 255, 255))
    return _png_uri(img.resize((w * scale, h * scale), Image.NEAREST))


def _pattern(rows: list[str]) -> str:
    """Tiny black/white tile for CSS backgrounds ('X' black, anything else white)."""
    img = Image.new("RGB", (len(rows[0]), len(rows)), "white")
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch == "X":
                img.putpixel((x, y), (0, 0, 0))
    return _png_uri(img)


ASSETS = dict(
    cursor=_pixel_cursor(),
    desktop=_pattern(["X...", "....", "..X.", "...."]),  # sparse dots
    stripes=_pattern(["X", ".", "."]),                     # title-bar lines
    blocks=_pattern(["XXXXXXXX.."]),                      # progress-bar blocks
)


def mono_overlay(raw, gt, pred, pred_category=None) -> np.ndarray:
    """1-bit style overlay: categories are told apart by pattern, not colour.
      prediction      solid white outline
      ground truth    black/white dashed outline (visible on dark and bright pixels)
      merge           white diagonal hatching inside the object
      split fragment  white dot pattern inside the object
    The image is dimmed to 55% so white marks stand out on bright nuclei."""
    from skimage.segmentation import find_boundaries
    out = normalise(raw, 1, 99.7) * 0.55
    yy, xx = np.indices(raw.shape)
    if pred_category is not None and len(pred_category):
        merge = np.isin(pred, np.flatnonzero(pred_category == "merge") + 1)
        split = np.isin(pred, np.flatnonzero(pred_category == "split_fragment") + 1)
        out[merge & ((yy + xx) % 6 < 2)] = 1.0
        out[split & (yy % 4 < 2) & (xx % 4 < 2)] = 1.0
    if gt is not None:
        edge = find_boundaries(gt, mode="outer") & (gt == 0)
        dash = ((yy + xx) // 3) % 2 == 0
        out[edge & dash] = 1.0
        out[edge & ~dash] = 0.0
    out[find_boundaries(pred, mode="inner")] = 1.0
    return (np.dstack([out] * 3) * 255).astype(np.uint8)


def _legend_swatch(kind: str, size: int = 22) -> str:
    """Legend chip drawn by mono_overlay itself, so it always matches the image."""
    raw = np.zeros((size, size), np.float32)
    lab = np.zeros((size, size), np.int32)
    raw[4:-4, 4:-4] = 1000.0
    lab[4:-4, 4:-4] = 1
    raw[0, 0] = 0  # keep the percentile stretch from collapsing
    empty = np.zeros_like(lab)
    if kind == "gt":
        rgb = mono_overlay(raw, lab, empty)
    else:
        cat = {"pred": "correct", "merge": "merge", "split": "split_fragment"}[kind]
        rgb = mono_overlay(raw, None, lab, np.array([cat], dtype=object))
    return png_data_uri(np.asarray(Image.fromarray(rgb).resize((size * 2, size * 2), Image.NEAREST)))


ASSETS.update({f"sw_{k}": _legend_swatch(k) for k in ("pred", "gt", "merge", "split")})


def analyse_method(name, pred, secs, raw, bg, gt, filename) -> dict:
    """Everything shown for one method."""
    nuclei = flag_outliers(measure_nuclei(pred, raw))
    dna = dna_table(pred, bg, raw)
    nuclei = nuclei.merge(dna[["label", "integrated", "dna_N", "phase"]], on="label", how="left")
    res = dict(name=name, title=LABELS[name], seconds=secs, count=int(pred.max()), dna=dna)
    tax = None
    if gt is not None:
        res["scores"] = evaluate(gt, pred)
        tax = error_taxonomy(gt, pred, merge_min_area=MIN_AREA)
        nuclei["category"] = tax["pred_category"][nuclei["label"].to_numpy() - 1]
        res["taxonomy"] = tax["counts"]
        cells = nuclei[nuclei.phase.isin(PHASES)]
        res["phase_by_category"] = {c: {p: int(((cells.category == c) & (cells.phase == p)).sum()) for p in PHASES}
                                    for c in PRED_CATEGORIES}
        m = nuclei[nuclei.category == "merge"]
        res["merges_high"] = int(m.phase.isin(["G2_M", "above_4N"]).sum())
    res["overlay"] = png_data_uri(mono_overlay(raw, gt, pred, tax["pred_category"] if tax else None))
    res["n_outlier_z"] = int(nuclei["outlier_z"].sum()) if len(nuclei) else 0
    res["n_outlier_iqr"] = int(nuclei["outlier_iqr"].sum()) if len(nuclei) else 0
    res["stats"] = (nuclei[["area", "mean_intensity", "eccentricity", "solidity", "dna_N"]].describe()
                    .loc[["mean", "50%", "min", "max"]].round(2).rename(index={"50%": "median"})
                    if len(nuclei) else None)
    res["columns"] = (["label", "area", "mean_intensity", "eccentricity", "solidity", "dna_N", "phase"]
                      + (["category"] if gt is not None else []) + ["outlier_z", "outlier_iqr"])
    res["table"] = nuclei.round(3).head(300).to_dict("records")
    res["csv"] = csv_data_uri(nuclei.round(4).to_csv(index=False))
    res["csv_name"] = filename.rsplit(".", 1)[0] + f"_{name}_nuclei.csv"
    return res


def qc_agreement(pred_classical, pred_cellpose) -> dict:
    """Step 7: agreement between the methods, no ground truth needed."""
    r = evaluate(pred_cellpose, pred_classical)
    q = dict(f1=r["f1"], iou=r["mean_matched_iou"],
             count_ratio=pred_classical.max() / max(pred_cellpose.max(), 1))
    if QC_REF is not None:
        q["percentile"] = float((QC_REF["agreement"] < q["f1"]).mean() * 100)
        q["flag_below"] = QC_REF["flag_below"]
        q["flagged"] = q["f1"] < QC_REF["flag_below"]
        q["rho_classical"], q["rho_cellpose"] = QC_REF["rho_classical"], QC_REF["rho_cellpose"]
    return q


# ---------- routes ----------

def _has_token() -> bool:
    return bool(os.environ.get("HF_TOKEN"))


def _page(**kw):
    kw.setdefault("form", {})
    kw.setdefault("r", None)
    kw.setdefault("error", None)
    return render_template_string(PAGE, has_token=_has_token(), phases=PHASES, gates_text=GATES_TEXT, min_area=MIN_AREA,
                                  assets=ASSETS, phase_names=PHASE_NAMES,
                                  pred_categories=PRED_CATEGORIES, gt_categories=GT_CATEGORIES, labels=LABELS, **kw)


@app.get("/")
def index():
    return _page()


@app.post("/segment")
def segment():
    form = request.form
    try:
        up = request.files.get("image")
        if not up or not up.filename:
            raise ValueError("choose an image file first")
        raw = read_image(up.read(), up.filename)
        gt = None
        mup = request.files.get("mask")
        if mup and mup.filename:
            gt = read_mask(mup.read(), mup.filename)
            if gt.shape != raw.shape:
                raise ValueError(f"mask shape {gt.shape} does not match image shape {raw.shape}")
        choice = form.get("method", "classical")
        if choice not in METHODS:
            raise ValueError("unknown method")
        min_distance = int(form.get("min_distance") or 11)
        min_size = int(form.get("min_size") or 30)
        if not (1 <= min_distance <= 100 and 0 <= min_size <= 10000):
            raise ValueError("min distance must be 1-100 and min size 0-10000")

        t0 = time.time()
        bg = subtract_background(raw, "rolling_ball", 50)  # used by classical AND by the DNA analysis
        bg_secs = time.time() - t0

        preds, results, method_errors = {}, [], {}
        for m in METHODS[choice]:
            t = time.time()
            try:
                preds[m] = (classical.segment(bg, min_distance=min_distance, min_size=min_size)
                            if m == "classical" else run_cellpose_cloud(raw))
            except CloudError as e:  # keep the other method's results
                method_errors[m] = str(e)
                continue
            secs = time.time() - t + (bg_secs if m == "classical" else 0)
            results.append(analyse_method(m, preds[m], secs, raw, bg, gt, up.filename))

        gt_dna = dna_table(gt, bg, raw) if gt is not None else None
        for res in results:
            res["cycle"] = phase_summary(res["dna"])
            res["hist"] = dna_histogram(res["dna"], gt_dna)
        r = dict(filename=up.filename, shape=raw.shape, intensity_range=(float(raw.min()), float(raw.max())),
                 results=results, method_errors=method_errors, has_gt=gt is not None,
                 gt_cycle=phase_summary(gt_dna) if gt_dna is not None else None,
                 qc=qc_agreement(preds["classical"], preds["cellpose"]) if len(preds) == 2 else None)
        return _page(r=r, form=form)
    except Exception as e:  # show the problem in the page instead of a stack trace
        return _page(error=str(e), form=form), 400


@app.errorhandler(413)
def too_large(_e):
    return _page(error=f"file is over {MAX_UPLOAD_MB} MB"), 413


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>NUCLEI.EXE</title>
<style>
 @font-face{font-family:Pixel;src:url("{{ url_for('static', filename='fonts/VT323-Regular.ttf') }}") format("truetype")}
 *,*::before,*::after{box-sizing:border-box;border-radius:0 !important;cursor:url({{ assets.cursor }}) 0 0,default !important}
 html{background:#fff url({{ assets.desktop }}) repeat;background-size:8px 8px;image-rendering:pixelated}
 body{margin:0;padding:24px 16px 48px;font:20px/1.2 Pixel,"Courier New",monospace;color:#000;-webkit-font-smoothing:none}
 main{max-width:1180px;margin:0 auto}
 .win{background:#fff;border:2px solid #000;box-shadow:4px 4px 0 #000;margin:0 0 18px}
 .bar{position:relative;height:28px;border-bottom:2px solid #000;display:flex;align-items:center;justify-content:center;
      background:#fff url({{ assets.stripes }}) repeat;background-size:1px 3px}
 .bar b{font-weight:400;background:#fff;padding:0 10px;letter-spacing:2px}
 .bar i{position:absolute;left:10px;top:4px;width:16px;height:16px;border:2px solid #000;background:#fff}
 .body{padding:12px 14px}
 .btn{font:inherit;color:#000;background:#fff;border:2px solid #000;box-shadow:3px 3px 0 #000;padding:1px 14px;
      display:inline-block;text-decoration:none;user-select:none;letter-spacing:1px}
 .btn:active,summary.btn:active{transform:translate(3px,3px);box-shadow:none;background:#000;color:#fff}
 .seg{display:inline-flex;border:2px solid #000;box-shadow:3px 3px 0 #000}
 .seg input{position:absolute;opacity:0;pointer-events:none}
 .seg span{display:block;padding:1px 12px;border-right:2px solid #000;background:#fff;letter-spacing:1px;user-select:none}
 .seg label:last-child span{border-right:0}
 .seg input:checked+span{background:#000;color:#fff}
 .seg label:active span{background:#000;color:#fff}
 .upload{display:flex;flex-wrap:wrap;gap:16px 24px;align-items:center}
 .field{display:flex;align-items:center;gap:8px}
 .k{letter-spacing:2px}
 input[type=file]{display:none}
 input[type=number]{font:inherit;width:64px;border:2px solid #000;padding:0 6px;background:#fff;color:#000;outline:none}
 input[type=number]:focus{background:#000;color:#fff}
 .fname{display:inline-block;width:190px;overflow:hidden;white-space:nowrap;text-overflow:ellipsis;border:2px solid #000;padding:0 6px;background:#fff}
 table{border-collapse:collapse;width:100%;font-size:18px}
 th,td{border:2px solid #000;padding:0 6px;text-align:right;font-weight:400;white-space:nowrap}
 th{background:#000;color:#fff;letter-spacing:1px}
 th:first-child,td:first-child{text-align:left}
 .cols{display:grid;gap:0 22px}
 .cols.n1{grid-template-columns:minmax(0,1fr)}
 .cols.n2{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}
 .cols>.win{margin-bottom:18px;min-width:0}
 .tw{overflow-x:auto}
 .stat{display:flex;gap:10px 26px;align-items:flex-end;flex-wrap:wrap}
 .big{font-size:52px;line-height:.9}
 .mid{font-size:30px;line-height:1}
 .plot{width:100%;border:2px solid #000;display:block}
 .inv{background:#000;color:#fff;padding:1px 10px;display:inline-block;letter-spacing:2px}
 .blink{animation:blink 1s steps(2,start) infinite}
 @keyframes blink{to{visibility:hidden}}
 .legend{margin-top:8px;letter-spacing:1px}
 .legend span{margin-right:16px}
 .sw{width:22px;height:22px;border:2px solid #000;margin-right:6px;vertical-align:middle;image-rendering:pixelated}
 .legend{display:flex;justify-content:center;flex-wrap:wrap}
 .plot{margin:0 auto}
 main.home{min-height:calc(100vh - 72px);display:flex;align-items:center;justify-content:center}
 main.home>.win{width:100%}
 .scroll{max-height:320px;overflow:auto;border:2px solid #000;margin-top:10px}
 .scroll table{font-size:16px}
 .scroll th{position:sticky;top:0}
 .scroll td,.scroll th{border-width:1px}
 tr.m td{background:#000;color:#fff}
 tr.o td{text-decoration:underline}
 details>summary{list-style:none}
 details>summary::-webkit-details-marker{display:none}
 .row2{display:flex;gap:14px;flex-wrap:wrap;margin-top:10px}
 .gap{margin-top:10px}
 ::-webkit-scrollbar{width:16px;height:16px;background:#fff url({{ assets.desktop }});background-size:8px 8px}
 ::-webkit-scrollbar-thumb{background:#fff;border:2px solid #000}
 ::-webkit-scrollbar-corner{background:#000}
 .err{border:2px solid #000;background:#000;color:#fff;padding:4px 12px;margin:0 0 18px;box-shadow:4px 4px 0 #000;letter-spacing:1px}
 #busy{display:none;position:fixed;inset:0;align-items:center;justify-content:center;
       background:url({{ assets.desktop }}) repeat;background-size:4px 4px}
 #busy .win{width:380px}
 .prog{height:24px;border:2px solid #000;padding:2px}
 .prog div{height:100%;width:0;background:url({{ assets.blocks }}) repeat-x;background-size:10px 100%;animation:fill 8s steps(32) infinite}
 @keyframes fill{to{width:100%}}
</style></head><body>
<main{% if not r and not error %} class="home"{% endif %}>

<div class="win"><div class="bar"><i></i><b>NUCLEI.EXE</b></div><div class="body">
<form method="post" action="/segment" enctype="multipart/form-data" class="upload">
 <div class="field"><span class="k">IMAGE</span>
  <label class="btn">BROWSE<input type="file" name="image" accept=".tif,.tiff,.png,.jpg,.jpeg" data-out="fimg"></label>
  <span class="fname" id="fimg">NONE</span></div>
 <div class="field"><span class="k">MASK</span>
  <label class="btn">BROWSE<input type="file" name="mask" accept=".png,.tif,.tiff" data-out="fmask"></label>
  <span class="fname" id="fmask">NONE</span></div>
 <div class="seg">{% for v, t in [('classical', 'CLASSICAL'), ('cellpose', 'CELLPOSE (CLOUD)'), ('both', 'BOTH')] %}
  <label><input type="radio" name="method" value="{{ v }}" {% if form.get('method', 'classical') == v %}checked{% endif %}><span>{{ t }}</span></label>{% endfor %}
 </div>
 {% if not has_token %}<span class="inv">NO HF TOKEN</span>{% endif %}
 <div class="field"><span class="k">MIN DIST</span><input type="number" name="min_distance" min="1" max="100" value="{{ form.get('min_distance', 11) }}"></div>
 <div class="field"><span class="k">MIN SIZE</span><input type="number" name="min_size" min="0" max="10000" value="{{ form.get('min_size', 30) }}"></div>
 <button class="btn" type="submit">ANALYSE</button>
</form>
</div></div>

{% if error %}<div class="err">ERROR: {{ error|upper }}</div>{% endif %}

{% if r %}
<div class="win"><div class="bar"><i></i><b>{{ r.filename|upper }}</b></div><div class="body stat">
 <div><div class="k">SIZE</div><div class="mid">{{ r.shape[1] }}×{{ r.shape[0] }}</div></div>
 <div><div class="k">INTENSITY</div><div class="mid">{{ r.intensity_range[0]|int }}–{{ r.intensity_range[1]|int }}</div></div>
 {% if r.has_gt and r.results %}<div><div class="k">TRUE NUCLEI</div><div class="mid">{{ r.results[0].scores.n_gt }}</div></div>{% endif %}
</div></div>

{% for m, msg in r.method_errors.items() %}<div class="err">{{ labels[m] }} FAILED: {{ msg|upper }}</div>{% endfor %}

{% if r.qc %}{% set q = r.qc %}
<div class="win"><div class="bar"><i></i><b>QC · AGREEMENT</b></div><div class="body stat">
 <div><div class="k">AGREEMENT F1</div><div class="big">{{ '%.3f'|format(q.f1) }}</div></div>
 <div><div class="k">MATCHED IOU</div><div class="big">{{ '%.3f'|format(q.iou) }}</div></div>
 <div><div class="k">COUNT RATIO</div><div class="big">{{ '%.2f'|format(q.count_ratio) }}</div></div>
 {% if q.percentile is defined %}
 <div><div class="k">PERCENTILE</div><div class="big">{{ '%.0f'|format(q.percentile) }}</div></div>
 <div>{% if q.flagged %}<span class="inv blink">REVIEW IMAGE</span>{% else %}<span class="inv">PASS</span>{% endif %}</div>
 {% endif %}
</div></div>
{% endif %}

{% set n = r.results|length %}
{% if n %}
<div class="cols n{{ n }}">

 {% for res in r.results %}
 <div class="win"><div class="bar"><i></i><b>{{ res.title }} · SUMMARY</b></div><div class="body stat">
  <div><div class="k">NUCLEI</div><div class="big">{{ res.count }}</div></div>
  <div><div class="k">TIME</div><div class="mid">{{ '%.1f'|format(res.seconds) }}S</div></div>
  {% if r.has_gt %}
  <div><div class="k">F1</div><div class="mid">{{ '%.3f'|format(res.scores.f1) }}</div></div>
  <div><div class="k">COUNT ERR</div><div class="mid">{{ '%+d'|format(res.scores.count_error) }}</div></div>
  <div><div class="k">DICE</div><div class="mid">{{ '%.3f'|format(res.scores.pixel_dice) }}</div></div>
  {% endif %}
 </div></div>
 {% endfor %}

 {% for res in r.results %}
 <div class="win"><div class="bar"><i></i><b>{{ res.title }} · OVERLAY</b></div><div class="body">
  <img class="plot" src="{{ res.overlay }}" alt="{{ res.title }} overlay">
  <div class="legend">{% for k, t in [('pred', 'PRED'), ('gt', 'GT'), ('merge', 'MERGE'), ('split', 'SPLIT')] %}{% if k == 'pred' or r.has_gt %}<span><img class="sw" src="{{ assets['sw_' ~ k] }}" alt="">{{ t }}</span>{% endif %}{% endfor %}</div>
 </div></div>
 {% endfor %}

 {% for res in r.results %}
 <div class="win"><div class="bar"><i></i><b>{{ res.title }} · CELL CYCLE</b></div><div class="body">
  <div class="tw"><table><tr><th></th><th>CELLS</th>{% for p in phases %}<th>{{ phase_names[p] }}</th>{% endfor %}</tr>
  <tr><td>{{ res.title }}</td><td>{{ res.cycle.n_cells }}</td>{% for p in phases %}<td>{{ '%.1f'|format(100 * res.cycle.frac[p]) }}</td>{% endfor %}</tr>
  {% if r.gt_cycle %}<tr><td>GT</td><td>{{ r.gt_cycle.n_cells }}</td>{% for p in phases %}<td>{{ '%.1f'|format(100 * r.gt_cycle.frac[p]) }}</td>{% endfor %}</tr>{% endif %}
  </table></div>
  {% if res.cycle.few %}<div class="gap"><span class="inv blink">LOW CELL COUNT</span></div>{% endif %}
  <img class="plot gap" src="{{ res.hist }}" alt="{{ res.title }} DNA histogram">
 </div></div>
 {% endfor %}

 {% if r.has_gt %}
 {% for res in r.results %}
 <div class="win"><div class="bar"><i></i><b>{{ res.title }} · ERRORS</b></div><div class="body">
  <div class="tw"><table><tr><th>PREDICTED</th><th>N</th><th>ANNOTATED</th><th>N</th></tr>
  {% for i in range([pred_categories|length, gt_categories|length]|max) %}<tr>
   {% if i < pred_categories|length %}<td>{{ pred_categories[i]|replace('_', ' ')|upper }}</td><td>{{ res.taxonomy['pred_' ~ pred_categories[i]] }}</td>{% else %}<td></td><td></td>{% endif %}
   {% if i < gt_categories|length %}<td>{{ gt_categories[i]|replace('_', ' ')|upper }}</td><td>{{ res.taxonomy['gt_' ~ gt_categories[i]] }}</td>{% else %}<td></td><td></td>{% endif %}
  </tr>{% endfor %}</table></div>
  <div class="tw gap"><table><tr><th></th>{% for p in phases %}<th>{{ phase_names[p] }}</th>{% endfor %}</tr>
  {% for c, t in [('merge', 'MERGE'), ('split_fragment', 'SPLIT')] %}<tr><td>{{ t }}</td>{% for p in phases %}<td>{{ res.phase_by_category[c][p] }}</td>{% endfor %}</tr>{% endfor %}
  </table></div>
 </div></div>
 {% endfor %}
 {% endif %}

 {% for res in r.results %}
 <div class="win"><div class="bar"><i></i><b>{{ res.title }} · MEASUREMENTS</b></div><div class="body">
  {% if res.stats is not none %}
  <div class="tw"><table><tr><th></th>{% for c in res.stats.columns %}<th>{{ c|replace('mean_intensity', 'intensity')|replace('_', ' ')|upper }}</th>{% endfor %}</tr>
  {% for idx, row in res.stats.iterrows() %}<tr><td>{{ idx|upper }}</td>{% for c in res.stats.columns %}<td>{{ row[c] }}</td>{% endfor %}</tr>{% endfor %}
  </table></div>
  <div class="stat gap"><div><div class="k">OUTLIERS IQR</div><div class="mid">{{ res.n_outlier_iqr }}</div></div>
   <div><div class="k">OUTLIERS Z</div><div class="mid">{{ res.n_outlier_z }}</div></div></div>
  {% endif %}
 </div></div>
 {% endfor %}

 {% for res in r.results %}
 <div class="win"><div class="bar"><i></i><b>{{ res.title }} · NUCLEI</b></div><div class="body">
  <details><summary class="btn">TABLE</summary>
   <div class="scroll"><table><tr>{% for c in res.columns %}<th>{{ c|replace('mean_intensity', 'intensity')|replace('_', ' ')|upper }}</th>{% endfor %}</tr>
   {% for row in res.table %}<tr class="{% if row.category == 'merge' %}m{% elif row.outlier_iqr or row.outlier_z %}o{% endif %}">
    {% for c in res.columns %}<td>{{ row[c] }}</td>{% endfor %}</tr>{% endfor %}</table></div>
  </details>
  <div class="row2"><a class="btn" href="{{ res.csv }}" download="{{ res.csv_name }}">CSV</a></div>
 </div></div>
 {% endfor %}

</div>
{% endif %}
{% endif %}
</main>

<div id="busy"><div class="win"><div class="bar"><i></i><b>PROCESSING</b></div><div class="body"><div class="prog"><div></div></div></div></div></div>

<script>
 let ac;
 function blip() {  // retro click: two short square-wave steps, no audio files
   try {
     ac = ac || new (window.AudioContext || window.webkitAudioContext)();
     const t = ac.currentTime, o = ac.createOscillator(), g = ac.createGain();
     o.type = "square";
     o.frequency.setValueAtTime(1200, t);
     o.frequency.setValueAtTime(600, t + 0.025);
     g.gain.setValueAtTime(0.05, t);
     g.gain.setValueAtTime(0, t + 0.05);
     o.connect(g); g.connect(ac.destination);
     o.start(t); o.stop(t + 0.06);
   } catch (e) {}
 }
 document.addEventListener("pointerdown", e => {
   if (e.target.closest(".btn, .seg label, summary, a, input[type=number]")) blip();
 });
 document.querySelectorAll("input[type=file]").forEach(i => i.addEventListener("change", () => {
   const out = document.getElementById(i.dataset.out);
   out.textContent = i.files.length ? i.files[0].name.toUpperCase() : "NONE";
   out.classList.remove("blink");
 }));
 document.querySelector("form").addEventListener("submit", e => {
   const f = document.querySelector("input[name=image]");
   if (!f.files.length) {
     e.preventDefault();
     const out = document.getElementById("fimg");
     out.textContent = "SELECT FILE"; out.classList.add("blink");
     return;
   }
   document.getElementById("busy").style.display = "flex";
 });
 window.addEventListener("pageshow", () => { document.getElementById("busy").style.display = "none"; });
</script>
</body></html>"""


if __name__ == "__main__":
    print("Open http://127.0.0.1:5000 in your browser (Ctrl+C to stop)")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
