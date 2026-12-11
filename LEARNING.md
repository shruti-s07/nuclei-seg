# Learning log

## Step 1 — Data and ground truth

**Concept.** Instance segmentation ground truth is a label image: every pixel
is 0 (background) or the id of the nucleus it belongs to. Counting and
object-level scoring need *instances*, not just "foreground vs background".

**Key decisions**
- Downloaded the full BBBC039 zips (78 MB images, 2.7 MB masks, metadata) and
  extracted a 10-image dev subset, sampled (seed 0) from the official
  **validation** split. The **test** split is untouched until the final run so
  we never tune on the images we report.
- Masks → labels: `src/io.py::load_gt_mask` (connected components per colour).

**What surprised us**
- The mask PNGs are RGBA and the red channel only holds 0–3. It's a
  3-colouring (touching nuclei differ, distant nuclei share a value), not
  instance ids. Reading it as "label = pixel value" would give 3 nuclei.
- My first sanity check was wrong: I included the alpha channel (255
  everywhere), so "foreground" was the whole image and it reported 1 object.
  Lesson: a sanity check is code too — look at what it actually computes.
- Counting connected blobs of *any* nonzero value gives 64–135 objects/image
  versus 70–175 true nuclei: touching nuclei fuse. This is the same failure a
  plain threshold will have, and we now have numbers for it.
- Sanity numbers: 1223 nuclei across 10 images (~122/image; dataset-wide is
  ~23k/200 images). 4- vs 8-connectivity agree for every colour in every image.
- Images: uint16, shape 520x696, but only use ~115–4095 of the 0–65535 range
  (the camera is effectively 12-bit). Median brightness is tiny relative to max.
- `io.py` shadows the stdlib `io` if `src/` is on sys.path → run as
  `python -m src.pipeline` from the repo root.

## Step 2 — io + preprocess

**Concept.** Load raw counts as float32, keep normalisation as a separate
percentile stretch, remove background, then lightly smooth. Raw intensities are
kept for `measure.py`; normalisation is only for display / scale-dependent params
(Otsu itself is invariant to linear rescaling).

**Key decisions**
- `load_image` returns RAW counts, not 0..1. `normalise` is separate (1–99.8 pct).
- Default background removal: rolling ball, radius 50 (> nucleus radius ~25).
  Gaussian subtraction kept in the code as a contrast, not as the default.
- Smoothing: Gaussian sigma ~1 px (to be tuned against object-level scores).

**What surprised us**
- 16-bit matters because the signal lives in ~12 bits (115–4095 counts). A naive
  /256 conversion leaves 7–16 distinct grey levels (vs ~1200–1900) and the
  dimmest 5% of nuclei sit only 0.5–1.6 levels above background.
- Camera offset: background is ~150–180 counts, not 0. Drift across the field is
  only ~±10–15 counts, so the background is nearly flat in this dataset.
- Gaussian background subtraction made things WORSE: nuclei leak into the blur,
  so the estimate is too high and nucleus signal drops ~30% (516 -> 371).
  Rolling ball keeps it (516) and cuts drift 18.8 -> 4.4. Cost: 4.8 s/image vs 0.07 s.
- Raw intensity separates nucleus pixels from background with AUC ~0.9985 already.
  So foreground detection is NOT the hard part; splitting touching nuclei is, and a
  pixel-level score cannot see that.
- Metric trap: after clipping negatives to 0, background median/drift stats for
  Gaussian looked "perfect" (0.0) — an artefact of clipping, not flatness.

## Step 3 — classical.py (Otsu → distance transform → peaks → watershed)

**Concept.** Otsu picks the intensity cut that maximises between-class variance
w0·w1·(μ0−μ1)². A threshold gives *foreground*, not *instances*: touching nuclei
form one blob. The distance transform turns each blob into hills (a round nucleus =
one hill, two touching nuclei = two hills and a saddle); peaks are markers; watershed
floods the inverted map from the markers and the flood fronts meet at the saddle.

**Key decisions**
- Own histogram-based Otsu, checked against `skimage.filters.threshold_otsu`
  (identical on all 10 dev images). Between two well-separated modes the criterion is
  flat across the empty gap and `argmax` returns the gap's first bin — any t in the gap
  is equivalent, so the unit test checks "separates the modes", not "is mid-gap".
- `min_distance` of the peak finder is THE knob. Too small → over-split (one nucleus,
  several peaks, count error > 0, precision drops). Too large → merges (count error < 0,
  recall drops). No value fixes both because nuclei differ in size and touch unevenly.
- Tuned only on the 50 **validation** images (test sealed): rolling ball r=50, sigma 0,
  min_distance 11 → F1 0.870. F1 is a broad plateau for min_distance 9–13.

**What surprised us**
- The 10-image dev subset gave F1 0.927; the 50-image validation set gave 0.870. Ten
  images was an unrepresentative (easy) sample: a lesson on sample size before any
  tuning claim.
- Preprocessing barely mattered at object level (rolling ball vs none ≈ +0.005 F1;
  extra Gaussian smoothing slightly hurt), consistent with the AUC≈0.9985 finding.
  The bottleneck is splitting, not foreground detection.
- Pixel Dice was 0.91–0.95 while F1 was 0.87: pixel overlap flatters the result.
- A global threshold can be dragged up by a few very bright nuclei (test image A12:
  20 found vs 69 annotated; fragmented/apoptotic nuclei plus saturated ones).

## Step 4 — evaluate.py

**Concept.** Object-level scoring: build the IoU matrix between every GT object and
every predicted object, match one-to-one where IoU ≥ 0.5, then TP = matched pairs,
FP = unmatched predictions, FN = unmatched GT. Precision = TP/(TP+FP), recall =
TP/(TP+FN), F1 = their harmonic mean. Mean matched IoU shows boundary quality of the
objects that *were* found; count error (n_pred − n_gt) shows the biology-relevant bias.

**Key decisions / surprises**
- IoU matrix via one joint histogram of (gt_label, pred_label) pixel pairs, not an
  N×M loop of mask comparisons. Hungarian matching for safety; at IoU ≥ 0.5 matches
  are unique anyway (two objects can't both cover >50% of the same union).
- Unit test: fuse two touching nuclei into one object → pixel Dice = 1.0 but count
  error = −1. A pixel score is blind to merges; a nucleus count is not.
- IoU = 0.5 is generous: merging two equal-sized nuclei gives IoU exactly 0.5 with
  each. Tighter thresholds (analysis below) separate methods more.

## Step 5 — Cellpose, measurements, and the test-split result

**Concept.** Cellpose is trained on many images to predict, per pixel, a flow field
pointing toward the centre of its own nucleus; pixels that flow to the same centre are
one instance. Because it learns what "a nucleus" looks like (and where each one's
centre is) instead of relying on one global intensity cut plus the geometry of a binary
blob, it separates touching nuclei and tolerates dim/uneven ones without per-dataset
tuning. The cost: a ~1.2 GB model, ~14 s/image on CPU (vs ~5 s), weights to download,
less transparent failure modes, and training-data provenance you cannot fully check.

**Test split (50 images, 5720 nuclei), IoU ≥ 0.5**
| | F1 | recall | count error |
|---|---|---|---|
| classical | 0.900 | 0.858 | −10.1 % |
| cellpose | 0.956 | 0.937 | −4.2 % |
Cellpose better on 48/50 images (paired mean +0.056, bootstrap 95 % CI 0.043–0.074).

**What surprised us**
- Merges, not over-splits, dominate classical errors: 372 merged vs 16 split GT nuclei.
  We expected the "watershed over-splits" story; at min_distance=11 the tuned pipeline
  sits on the under-segmentation side. Lower min_distance trades merges for false splits.
- The gap grows with stricter IoU: F1 at IoU 0.9 is 0.625 vs 0.766. Neither method has
  precise boundaries; IoU 0.5 is lenient (two equal fused nuclei give IoU exactly 0.5 with each).
- Pixel Dice was 0.95 vs 0.97 — nearly indistinguishable — while the count errors were
  −10 % vs −4 %. This is the "pixel overlap hides count errors" point in real numbers.
- Test F1 (0.900) was higher than validation F1 (0.870) for the classical pipeline: not a
  sign of cheating (test was sealed) but of per-image variance (std 0.095; one image, A12, at 0.29).
- Z-score vs IQR outliers: IQR flagged ~19 % of nuclei (any of 4 features), Z-score ~5 %.
  Shape features are skewed and bounded (solidity ≤ 1), so the Z-score's symmetry
  assumption is weak; and Z-scores use a std inflated by the very outliers being sought.
- Environment: the sandbox network allowlist blocked the dataset host at first; adding
  the single host (data.broadinstitute.org) fixed it. Worth knowing why a download fails.

**Open questions**
- Does Cellpose's training data overlap BBBC039-like images? Not verified; its advantage
  may be partly optimistic.
- Would an adaptive (local) threshold fix classical's worst images like A12?

## Step 6 — DNA content: does the method change the biology? (biology.py)

**Concept.** Hoechst binds DNA and fluoresces mostly when bound, so the summed
(integrated) intensity over a nucleus ~ its DNA content. G1 = 2N, G2/M = 4N, S in
between. Normalise each image so its own G1 peak = 2N, gate the histogram, and compare
the cell-cycle fractions from GT, classical and Cellpose masks on the same image.

**Key decisions**
- Same background-subtracted image for all three mask sets: differences come only from masks.
- Per-image normalisation uses each mask set's OWN objects (no ground truth), as in a real
  experiment.
- Gates set by hand on the VALIDATION ground truth, frozen before any test result:
  debris < 100 px; sub-G1 < 1.5; G1 1.5–2.5; S 2.5–3.4; G2/M 3.4–4.6; above 4N ≥ 4.6.
- CIs by resampling images, not nuclei (nuclei in one well are not independent).

**What surprised us**
- The assumption checks out reasonably: G2/G1 peak ratio 1.90 (theory 2.0).
- 20% of GT objects first looked "sub-G1". They were annotated debris: median 31 px vs
  645 px, 37% touching the border. A size gate is part of any DNA-content analysis.
- Classical: G2/M +1.7 points, above 4N +1.0 (3.0% vs 2.0%). Cellpose: within 0.3.
- Merges create fake 4N cells, as predicted: 104 of 162 classical merges land in G2/M or
  above 4N. But a third of "merges" first looked harmless: they were a nucleus + a tiny
  speck. Defining a merge as ≥ 2 REAL nuclei mattered.
- A second, subtler mechanism: classical masks trim dim nuclei more than bright ones
  (G1 −2.3% signal, G2 −0.4%), because one global threshold cuts the dim edge harder.
  Normalising to the deflated G1 peak then pushes G2 to the right (3.78 vs 3.68 N).
  A boundary error that F1 cannot see became a biological bias.

## Step 7 — Label-free QC (qc.py)

**Concept.** Without ground truth, run two different methods and measure how much they
agree. If they disagree, at least one is wrong; if they agree, maybe both are right.

**What we found (honestly)**
- Agreement ranks images by classical's true F1 (ρ 0.63, CI 0.38–0.80); the 5 lowest-
  agreement images contain 4 of classical's 5 worst (chance 0.5).
- It does NOT predict Cellpose's F1 (ρ 0.13, CI includes 0). Agreement mostly measures
  the weaker method's error. Shared blind spots (both merging the same pair) are invisible.
- Rank correlation survived removing the one extreme image (A12): 0.60.

## Step 8 — Error taxonomy (evaluate.error_taxonomy)

**Concept.** F1 says how many objects fail, not why. Give every predicted object and
every annotated nucleus exactly one category (merge / split / miss / false positive /
other), so the categories add up to TP, FP and FN.

**What surprised us**
- 107 of classical's 162 merges still count as TRUE POSITIVES at IoU 0.5 (a big nucleus
  merged with a small neighbour still overlaps the big one by > 50%). So "flag merges even
  when matched" was essential: F1 hides most merges.
- Classical: 162 merges vs 70 split fragments. Cellpose: 41 vs 39, but 49 false positives
  (classical 9) — Cellpose finds faint things the annotators did not draw, or debris.
- My first rule-based classifier (FN side only) disagreed with the new one by ~100
  "merged" nuclei, because of the speck issue. Definitions are results too.
