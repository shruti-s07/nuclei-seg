# Does the choice of segmentation method change the biology?

A learning project on BBBC039 (Hoechst-stained U2OS nuclei, 16-bit TIFF, 520×696, with
hand-annotated masks). Two segmentation methods: a classical scikit-image pipeline (Otsu →
distance transform → watershed) and Cellpose-SAM. Benchmark scores are the usual way to
compare them. The question here is whether their errors change a **biological conclusion**,
the cell-cycle distribution read from DNA content, and whether we can **detect bad images
without ground truth**.

## Short answer (BBBC039 test split: 50 images, 5263 cells)

- **Classical segmentation shifts the cell cycle; Cellpose barely does.** Compared with the
  hand annotations, classical reports **+1.7 percentage points G2/M** (95% CI 1.1 to 2.3) and
  **+1.0 point above 4N** (0.3 to 1.6, a 50% relative increase: 3.0% vs 2.0%), at the
  expense of G1. Cellpose is within 0.3 points for G2/M and above 4N.
- **Two mechanisms.** (1) *Merges create fake 4N cells*: 104 of classical's 162 merged
  objects land in the G2/M or above-4N gates. Removing them brings above-4N from 3.0% to
  2.2% (GT 2.0%). (2) *An intensity-dependent boundary bias*: a single global threshold trims
  dim nuclei more than bright ones (matched G1 nuclei lose 2.3% of their signal, G2 nuclei
  0.4%), so after per-image normalisation the G2 peak drifts right (3.78 N vs 3.68 N).
- **The benchmark hides most of this.** 107 of the 162 merges still count as *true
  positives* at IoU 0.5, and pixel Dice is 0.95 vs 0.97. A merge is invisible to the usual
  scores but sums two nuclei' DNA.
- **Label-free QC works for the weaker method only.** Agreement between the two methods
  (no ground truth needed) ranks images by classical's true F1 (Spearman ρ 0.63, 95% CI
  0.38 to 0.80); reviewing the 5 lowest-agreement images catches 4 of classical's 5 worst
  (chance: 0.5). It does **not** predict Cellpose's F1 overall (ρ 0.13, CI −0.18 to 0.43).

## 1. DNA content and the cell cycle (`src/biology.py`)

**Why Hoechst ≈ DNA.** Hoechst 33342 binds the DNA minor groove and fluoresces ~30× more
when bound, so with dye in excess, the summed intensity over a nucleus scales with its DNA.
G2 cells (4N) should integrate to twice G1 cells (2N), with S phase in between. That 2:1
ratio is a check on the assumption: the Gaussian-mixture fit gives **G2/G1 = 1.90** on the
ground truth (slightly below 2; plausible causes: thicker G2 nuclei lose more out-of-focus
light in a 2D image, and chromatin condensation changes dye binding).

**Procedure.** Rolling-ball background subtraction (r = 50 px) → integrated intensity per
object → each image scaled so *its own* G1 peak (mode of a log-scale KDE) = 2N. Each mask
set is normalised with its own objects only, as in a real experiment without annotations.
GT, classical and Cellpose masks are measured on the **same** background-subtracted image,
so differences come from the masks alone.

**Gates, set by hand on the validation split** (`results/validation/biology/dna_histograms.png`),
then frozen before looking at test results. First a size gate: objects < 100 px are debris
(the annotations include specks with median area 31 px vs 645 px for nuclei; 37% touch the
image border). Then DNA gates at the valleys of the histogram:

| sub-G1 | G1 | S | G2/M | above 4N |
|---|---|---|---|---|
| < 1.5 N | 1.5–2.5 N | 2.5–3.4 N | 3.4–4.6 N | ≥ 4.6 N |

**Cell-cycle fractions, test split** (`results/test/biology/cell_cycle_fractions.csv`):

| | cells | sub-G1 | G1 | S | G2/M | above 4N | GMM G2/G1 |
|---|---|---|---|---|---|---|---|
| Ground truth | 5263 | 14.0% | 57.4% | 11.7% | 14.9% | 2.0% | 1.90 |
| Cellpose | 5226 | 12.6% | 58.7% | 11.7% | 15.1% | 1.8% | 1.89 |
| Classical | 5016 | 13.0% | 55.7% | 11.6% | **16.6%** | **3.0%** | 1.95 |

**Difference from ground truth, percentage points (95% CI, resampling images)**
(`fraction_diff_vs_gt_bootstrap.csv`). Images, not nuclei, are resampled because nuclei in
one well share staining, exposure and treatment.

| | sub-G1 | G1 | S | G2/M | above 4N |
|---|---|---|---|---|---|
| Cellpose | −1.4 (−2.0, −0.8) | +1.3 (0.8, 1.9) | 0.0 (−0.5, 0.3) | +0.3 (−0.1, 0.7) | −0.2 (−0.4, 0.0) |
| Classical | −1.0 (−1.8, −0.3) | −1.7 (−2.5, −0.7) | 0.0 (−0.6, 0.5) | **+1.7 (1.1, 2.3)** | **+1.0 (0.3, 1.6)** |

**Which errors move which gate** (`phase_by_error_type.csv`, `dna_by_error_type.png`):

| Classical objects | sub-G1 | G1 | S | G2/M | above 4N |
|---|---|---|---|---|---|
| merge (≥ 2 real nuclei) | 5 | 40 | 13 | **59** | **45** |
| split fragment | **50** | 7 | 2 | 2 | 0 |

**Counterfactual** (`fractions_counterfactual.csv`): classical with merges removed gives G2/M
16.0% and above 4N 2.2%, most of the way back to GT (14.9%, 2.0%). The remaining G2/M excess
fits the boundary bias (`boundary_bias.csv`): matched classical masks are 3% smaller in area
than GT; G1 nuclei lose 2.3% of their integrated signal and G2/M nuclei 0.4%. Cellpose's
matched masks are within 1% of GT in both area and signal.

Cellpose's small shift (fewer sub-G1, more G1) is consistent with it missing some of the
low-DNA objects the annotators drew (168 annotated objects missed); not checked object by
object. Unexplained: most of Cellpose's 41 merges (30) land in G1, so they seem to join two
small objects rather than two full nuclei; not investigated.

## 2. Can we detect bad images without ground truth? (`src/qc.py`)

Per image, classical is scored against Cellpose as if Cellpose were the truth (F1 at IoU
0.5) and the count ratio is taken; neither needs annotations. Spearman correlation with the
true scores, 95% CI from resampling images (`results/test/qc/`):

| Label-free signal → true quantity | ρ | 95% CI | worst-5 caught (chance 0.5) |
|---|---|---|---|
| agreement F1 → classical true F1 | **0.63** | 0.38 to 0.80 | **4 / 5** |
| agreement F1 → Cellpose true F1 | 0.13 | −0.18 to 0.43 | 3 / 5 |
| count ratio → classical count error | 0.51 | 0.22 to 0.72 | 3 / 5 |

Without the most extreme image (A12) the correlations barely change (0.60, 0.08, 0.48).
**Honest reading.** Agreement is a good triage signal for the *weaker* method, essentially
because Cellpose is close enough to the truth to stand in for it. It cannot rank Cellpose's
own images: its F1 varies little (0.956 ± 0.041), and the two methods share blind spots (if
both merge the same pair, they agree and the image looks fine). The 3 of 5 worst Cellpose
images it does flag include A12 (saturated and fragmented nuclei), which defeats both methods.

## 3. Supporting evidence: the benchmark

Classical parameters were tuned on the 50 *validation* images (`scripts/tune_classical.py`;
F1 0.870). The 50 *test* images were used once. Cellpose: default settings, not tuned.

| Test split (50 images, 5720 annotated objects) | Classical | Cellpose |
|---|---|---|
| F1 @ IoU 0.5 (mean of images) | 0.900 ± 0.095 | **0.956 ± 0.041** |
| F1 pooled over all nuclei | 0.906 | **0.958** |
| Precision / recall | 0.953 / 0.858 | **0.977 / 0.937** |
| Mean IoU of matched objects | 0.903 | **0.925** |
| Predicted / true count | 5142 / 5720 | 5478 / 5720 |
| Count error (total, relative) | −578 (−10.1%) | **−242 (−4.2%)** |
| Mean absolute count error per image | 11.6 | **5.1** |
| Pixel-level Dice (foreground) | 0.951 | 0.969 |
| Time per image | 3.8–4.9 s, CPU | 14 s on 4-core cloud CPU; ~15 s on the HF GPU Space |

Cellpose scored higher on 48 of 50 images (paired mean +0.056, 95% CI 0.043 to 0.074).

F1 at stricter IoU (`f1_vs_iou.csv`):

| IoU | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|
| Classical | 0.900 | 0.878 | 0.858 | 0.807 | 0.625 |
| Cellpose | 0.956 | 0.945 | 0.934 | 0.905 | 0.766 |

**Error taxonomy** (`error_taxonomy.csv`; definitions in `evaluate.error_taxonomy`). Every
object gets exactly one category, so the rows add up to the counts above.

| Predicted objects | correct | merge | split fragment | false positive | other (boundary) |
|---|---|---|---|---|---|
| Classical (5142) | 4812 | **162** | 70 | 9 | 89 |
| Cellpose (5478) | 5332 | 41 | 39 | 49 | 17 |

| Annotated objects | matched | merged into another | split | missed | other |
|---|---|---|---|---|---|
| Classical (5720) | 4919 | **271** | 17 | 289 | 224 |
| Cellpose (5720) | 5365 | 53 | 8 | 168 | 126 |

A "merge" covers ≥ 50% of each of ≥ 2 annotated nuclei of ≥ 100 px. Counting the tiny
annotated specks too gives 245 (classical) and 100 (Cellpose) merges, but a nucleus joined
to a 30 px speck still holds one nucleus' DNA. Merges are flagged even when they still
match one nucleus at IoU ≥ 0.5: 107 of classical's 162 do.

**Reading the numbers.** Merging, not over-splitting, dominates classical errors. A
larger `min_distance` removes false splits but merges more, and no value fixes both because
nuclei differ in size and in how they touch.

## Limitations

- **One dataset, one stain, one microscope, one cell line.** Nothing here says how either
  method, or the size of the biological shift, behaves elsewhere. BBBC039 comes from a
  compound screen (BBBC022), so wells differ in treatment; each image is normalised to its
  own G1 peak, which assumes most cells in every well are in G1.
- **DNA content is a 2D intensity proxy.** One widefield plane of a 3D nucleus; no flat-field
  correction (rolling ball removes additive background, not vignetting); 0.08% of cells
  contain saturated pixels (camera ceiling 4095) and are under-counted. G2/G1 = 1.90, not
  2.0, shows the proxy is imperfect. No orthogonal measurement (flow cytometry, EdU) was
  available to validate the phases.
- **Hand gates.** Set by eye on the validation ground truth, so the exact fractions depend
  on them. The comparison between methods uses the same gates throughout, which is what
  the conclusion rests on.
- **Ground truth is human annotation, not truth.** It includes debris specks (excluded by
  the 100 px size gate, applied identically to all mask sets) and its own boundary choices.
- **QC on 50 images.** Wide confidence intervals; the agreement signal relies on one method
  being much better than the other.
- **Cellpose training data.** Not verified whether it includes BBBC039-like images; if it
  does, its advantage is partly optimistic.
- **Global threshold fragility.** In test image A12 (saturated and fragmented nuclei)
  classical found 20 of 69 nuclei (F1 0.29; Cellpose 0.71).
- **IoU 0.5 is lenient.** At IoU 0.9 both methods drop sharply (0.63 / 0.77).
- **Outlier flags are descriptive.** Z-score and IQR flags (`nuclei_*.csv`) mark
  statistically unusual nuclei, not errors. IQR flags ~19%, Z-score ~5%; shape features are
  skewed, so the Z-score's symmetry assumption is weak.

## Reproduce
```bash
pip install -r requirements-full.txt                # requirements.txt alone is just the website
# data: BBBC039 images.zip, masks.zip -> unpack so that
#   data/{validation,test}/{images,masks}/ exist (see data/splits/*.txt for the split)
python -m pytest                                   # synthetic-image tests (17)
python scripts/tune_classical.py                   # tune on validation only
python -m src.pipeline --images data/test/images --masks data/test/masks \
       --out results/test --methods classical cellpose
python -m src.analyse --out results/test --masks data/test/masks          # benchmark + taxonomy
python -m src.biology --images data/validation/images --masks data/validation/masks \
       --out results/validation/biology                                   # histogram used to set gates
python -m src.biology --images data/test/images --masks data/test/masks \
       --labels results/test/labels --out results/test/biology            # cell cycle per method
python -m src.qc --labels results/test/labels --per-image results/test/per_image.csv \
       --out results/test/qc                                              # label-free QC
```
Background subtraction is cached in `data/cache/bg_rolling50/`. Run everything from the
repo root as `python -m ...`: `src/io.py` would shadow the standard-library `io` module if
`src/` were on the import path.

## Web app
```bash
python -m src.web        # then open http://127.0.0.1:5000
```
Step-by-step guide with screenshots: [docs/USING_THE_WEBSITE.md](docs/USING_THE_WEBSITE.md).
Upload an image (16-bit TIFF keeps full bit depth; PNG/JPEG are converted to grayscale),
choose classical, Cellpose or both, and optionally upload a ground-truth mask. The page shows:
- count, time and (with a mask) F1, count error and pixel Dice per method;
- **cell cycle from DNA content** (section 1): phase fractions and a DNA histogram per method,
  and for the ground truth when a mask is given, using the same gates as above;
- **label-free QC** (section 2, when both methods run): agreement F1 and count ratio, placed
  against the 50 test images (flagged if in their lowest 10%);
- **error taxonomy** (with a mask): categories per method, which gates merges and split
  fragments land in, and overlays with merges in magenta and split fragments in cyan;
- per-nucleus measurements (with DNA, phase, error category and outlier flags) as a table
  and a CSV download.

It uses the same functions as the CLI (results match it exactly for the same masks), saves
nothing to disk, and listens on 127.0.0.1 only (this computer). With one image (~50–150
cells), phase fractions move by several points per few nuclei; read them as indicative.

**Where each method runs.** Classical runs locally (~4 s per image). Cellpose-SAM runs on
the official Hugging Face Space [`mouseland/cellpose`](https://huggingface.co/spaces/mouseland/cellpose)
on a shared GPU (~15 s including upload), because on a laptop CPU with limited RAM it took
over 30 minutes per image. The image is uploaded to that public Space. Anonymous users get
almost no GPU quota, so set a free Hugging Face access token first:
```powershell
$env:HF_TOKEN = "hf_..."; python -m src.web
```
The Space casts its input to 8-bit without rescaling, which wraps 16-bit values
(700 → 188). `deep.segment_cloud` therefore percentile-stretches to 0–255 before upload.
The same route is available in the CLI as `--methods cellpose_cloud`.

## Layout
`src/` io, preprocess, classical, deep, evaluate (scores + error taxonomy), measure,
biology (DNA content), qc (label-free QC), analyse, pipeline, web · `tests/` ·
`scripts/` tuning · `results/test/` CSVs, cached labels, overlays, `biology/`, `qc/` ·
`results/validation/biology/` gating histogram · `LEARNING.md` concept / decision / surprise log.
