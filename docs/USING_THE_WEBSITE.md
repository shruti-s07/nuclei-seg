# Using the website

The website runs the whole pipeline on one image: segmentation, cell cycle from DNA content,
label-free QC and the error taxonomy. It uses the same code as the command-line tools.
Screenshots below are real results on BBBC039 test images A09 (an easy field) and A12 (a hard one).

## 1. Start it

From the `nuclei-seg` folder, in a **new** PowerShell window (so it picks up your saved token):

```powershell
.\.venv\Scripts\python.exe -m src.web
```

Open **http://127.0.0.1:5000**. The server only answers on this computer. Stop it with `Ctrl+C`.

![Home screen](screenshots/01_home.png)

**Cellpose needs a Hugging Face token.** It runs on a free shared GPU at Hugging Face, and
the token is read from the `HF_TOKEN` environment variable (set once with
`setx HF_TOKEN "hf_..."`). If it is missing, the upload window shows a **NO HF TOKEN** tag.
A free account gets a few minutes of GPU time per day; when it runs out, Cellpose fails with a
quota error until it refills. Classical always works, because it runs on your computer.

## 2. Upload and choose a method

![Upload window, filled in](screenshots/02_upload_filled.png)

| Control | What it does |
|---|---|
| IMAGE · BROWSE | The nucleus image. A 16-bit TIFF keeps full bit depth; PNG/JPEG are converted to grayscale. Max 50 MB, 4096×4096. |
| MASK · BROWSE | Optional hand-annotated mask of the same size (BBBC039 mask PNG, or a label image). Turns on scores and the error taxonomy. |
| CLASSICAL | Otsu → distance transform → watershed, on your computer (~4 s). |
| CELLPOSE (CLOUD) | Cellpose-SAM on the Hugging Face GPU (~15–25 s). **The image is uploaded to the public Space `mouseland/cellpose`**, so don't use images you may not share. |
| BOTH | Runs both, side by side, and adds the label-free QC. |
| MIN DIST | Classical only. Minimum distance between watershed seeds: smaller splits touching nuclei more (and over-splits more); larger merges more. Default 11 was tuned on the validation split. |
| MIN SIZE | Classical only. Objects smaller than this (pixels) are dropped. |

Press **ANALYSE**. A processing window stays up until the results load:

![Processing](screenshots/03_processing.png)

## 3. Read the results, top to bottom

### Image and QC

![File info and QC, A09](screenshots/04_qc_pass.png)

The file window shows the image size, its raw intensity range (here 117–1720 counts: a
16-bit file holding ~12 bits of signal) and, with a mask, the number of annotated nuclei.

**QC · AGREEMENT** appears only with **BOTH**. Classical is scored against Cellpose as if
Cellpose were the truth, so it needs no annotation:

- **AGREEMENT F1**: object-level F1 between the two methods (1.0 = identical objects).
- **MATCHED IOU**: how closely the boundaries of matched objects agree.
- **COUNT RATIO**: classical count ÷ Cellpose count.
- **PERCENTILE**: where this agreement falls among the 50 BBBC039 test images.
- **PASS**, or a blinking **REVIEW IMAGE** if agreement is in the lowest 10% of those images.

On a hard image the methods disagree badly. A12 (saturated and fragmented nuclei) gets the
lowest agreement of all:

![QC on A12: review](screenshots/11_qc_review.png)

**How far to trust it.** On the test split, agreement ranked images by *classical's* true
F1 (Spearman ρ 0.63): the 5 lowest-agreement images held 4 of classical's 5 worst. It did
**not** rank Cellpose's images (ρ 0.13). So REVIEW mostly means "classical is wrong here".
PASS does not prove both are right: if both methods merge the same pair, they agree.

### Summary

![Summary row, A09](screenshots/05_summary.png)

One column per method, every row lined up. **NUCLEI** is the count and **TIME** the run time.
With a mask you also get **F1** (objects matched at IoU ≥ 0.5), **COUNT ERR** (found − true)
and **DICE** (pixel overlap). Dice can be 0.94 while nuclei are merged: trust F1 and the count
error for counting.

### Overlay

![Overlays, A09](screenshots/06_overlay.png)

The image is dimmed so the markings stand out. Without a mask only PRED is drawn.

| Marking | Meaning |
|---|---|
| solid white outline | predicted object |
| black/white dashed outline | annotated nucleus (your mask) |
| diagonal hatching | **merge**: one object covering ≥ 2 real nuclei |
| dot pattern | **split fragment**: one of ≥ 2 pieces of a single nucleus |

On A09, classical has a few hatched merges where nuclei touch; Cellpose has none.

### Cell cycle

![Cell cycle, A09](screenshots/07_cell_cycle.png)

Integrated Hoechst intensity per nucleus ≈ its DNA content. Each mask set is scaled so its
own G1 peak = 2N, then gated (gates set on the validation split):

| SUB-G1 | G1 | S | G2/M | >4N |
|---|---|---|---|---|
| < 1.5 N | 1.5–2.5 N | 2.5–3.4 N | 3.4–4.6 N | ≥ 4.6 N |

Objects under 100 px are debris and are left out. The table gives % of cells per phase; the
histogram shows the method in black and, with a mask, the ground truth as a grey outline. On
A09 both methods are within ~4 points of the ground truth in every phase.

**Read single images with care.** One field holds ~50–150 cells, so a few nuclei move a
phase by several points. Use the 50-image results in the README for conclusions.

**When it breaks.** On A12 classical found only 19 cells, so the page shows **LOW CELL
COUNT**: below 20 cells the G1 peak is taken from the median, and the phases mean little.
Even the ground truth looks abnormal there (37% above 4N), because of saturated and
fragmented nuclei. If QC says REVIEW, don't read the cell cycle from that image.

![Low cell count, A12](screenshots/12_low_cell_count.png)

### Errors (needs a mask)

![Error taxonomy, A09](screenshots/08_errors.png)

Every predicted object and every annotated nucleus gets exactly one category, so the
columns add up to the true and false positives and negatives.

- **PREDICTED**: CORRECT, MERGE, SPLIT FRAGMENT, FALSE POSITIVE (on background), OTHER
  (overlaps, but the boundary is too far off).
- **ANNOTATED**: MATCHED, MERGED (swallowed by a merge), SPLIT, MISSED, OTHER.
- The second table shows which cell-cycle gate the merges and split fragments land in.
  Merges in **G2/M** or **>4N** are fake replicated cells: two nuclei summed into one. Split
  fragments tend to land in **SUB-G1**.

A merge is flagged even when it still matches one nucleus at IoU ≥ 0.5, which is exactly
the case F1 cannot see.

### Measurements and nuclei

![Measurements, A09](screenshots/09_measurements.png)

Mean, median, min and max per nucleus of area (px), mean intensity (raw counts), eccentricity
(0 = circle), solidity (1 = perfectly convex) and DNA content. **OUTLIERS** counts nuclei
flagged as unusual by the IQR rule and by |Z| > 3; they are unusual, not necessarily wrong.

![Per-nucleus table](screenshots/10_nuclei.png)

**TABLE** opens the per-nucleus table (first 300 rows). Underlined rows are outliers;
inverted (black) rows are merges. **CSV** downloads every nucleus with all columns.

## 4. One method, no mask

Choosing a single method gives one full-width column. Without a mask there are no scores, no
error taxonomy and no dashed outlines; the cell cycle is still computed from the method's own
masks.

![Classical only, no mask](screenshots/13_single_method.png)

## 5. When something goes wrong

![Error message](screenshots/14_error.png)

| Message or sign | What to do |
|---|---|
| `ERROR: MIN DISTANCE MUST BE 1-100…` | Fix the number and press ANALYSE again. |
| `MASK SHAPE … DOES NOT MATCH IMAGE SHAPE` | The mask belongs to a different image. |
| `CELLPOSE FAILED: … QUOTA EXCEEDED` | Hugging Face GPU time is used up; wait for it to refill, or use CLASSICAL. With BOTH, the classical column still appears. |
| `CELLPOSE FAILED: COULD NOT REACH…` | No internet, or the Space is asleep or changed. Try again later. |
| NO HF TOKEN tag | `setx HF_TOKEN "hf_..."`, then restart the server from a new PowerShell window. |
| LOW CELL COUNT | Fewer than 20 cells: ignore that column's cell cycle. |
| Page won't load | Is the server running? Start it as in section 1. |

Nothing you upload is saved on disk; results live only in the page. Use **CSV** to keep them.
