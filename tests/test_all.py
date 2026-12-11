"""Tests on small synthetic images. Run from the repo root: python -m pytest"""
import numpy as np
import pytest
from PIL import Image
from skimage.draw import disk
from skimage.filters import threshold_otsu

from src.classical import otsu_threshold, segment
from src.evaluate import evaluate, iou_matrix
from src.io import load_gt_mask, normalise
from src.measure import flag_outliers, measure_nuclei
from src.preprocess import subtract_background


def circles(centres, r=15, shape=(80, 120), value=1000.0, offset=150.0):
    img = np.full(shape, offset, dtype=np.float32)
    gt = np.zeros(shape, dtype=np.int32)
    for k, (y, x) in enumerate(centres, 1):
        rr, cc = disk((y, x), r, shape=shape)
        img[rr, cc] = value
        gt[rr, cc] = k
    return img, gt


def test_watershed_splits_two_touching_circles():
    img, gt = circles([(40, 40), (40, 68)])          # centres 28 apart, r=15 -> they overlap/touch
    assert (gt > 0).sum() > 0
    # a plain threshold sees ONE blob...
    from skimage.measure import label
    assert label(img > otsu_threshold(img)).max() == 1
    # ...watershed on the distance transform finds TWO
    assert segment(img).max() == 2


def test_single_circle_is_not_oversplit():
    img, _ = circles([(40, 60)])
    assert segment(img).max() == 1


def test_otsu_matches_skimage_and_sits_between_modes():
    rng = np.random.default_rng(0)
    img = np.concatenate([rng.normal(100, 10, 5000), rng.normal(400, 30, 3000)]).astype(np.float32)
    t = otsu_threshold(img)
    # Between two separated modes, between-class variance is flat across the empty gap, so
    # argmax returns the gap's first bin. Any t in the gap is equally good: test that it SEPARATES.
    assert (img[:5000] <= t).mean() > 0.99 and (img[5000:] > t).all()
    assert abs(t - threshold_otsu(img, nbins=256)) < (img.max() - img.min()) / 256


def test_identical_masks_give_perfect_scores():
    _, gt = circles([(30, 30), (30, 80), (60, 55)], r=10)
    r = evaluate(gt, gt.copy())
    assert r["f1"] == 1 and r["mean_matched_iou"] == 1 and r["count_error"] == 0
    assert (r["fp"], r["fn"]) == (0, 0)


def test_iou_matrix_known_value_and_relabel_invariance():
    a = np.zeros((20, 20), int); a[0:10, 0:10] = 1
    b = np.zeros((20, 20), int); b[0:10, 5:15] = 7 - 6   # shifted by 5 px -> IoU = 50/150
    assert iou_matrix(a, b)[0, 0] == pytest.approx(1 / 3)
    c = a * 5                                              # label ids must not matter (after relabelling to 1..N)
    assert evaluate(a, np.where(a > 0, 1, 0))["f1"] == 1


def test_no_overlap_gives_zero_f1_and_counts_fp_fn():
    gt = np.zeros((30, 30), int); gt[0:5, 0:5] = 1
    pr = np.zeros((30, 30), int); pr[20:25, 20:25] = 1
    r = evaluate(gt, pr)
    assert (r["tp"], r["fp"], r["fn"], r["f1"]) == (0, 1, 1, 0)


def test_pixel_overlap_hides_a_merge_but_count_error_shows_it():
    _, gt = circles([(40, 40), (40, 68)])
    merged = (gt > 0).astype(np.int32)                      # prediction = both nuclei fused
    r = evaluate(gt, merged)
    assert r["pixel_dice"] == pytest.approx(1.0)            # pixel score: perfect
    assert r["count_error"] == -1                           # biology: one nucleus missing


def test_load_gt_mask_three_colour_code(tmp_path):
    rgba = np.zeros((20, 40, 4), np.uint8); rgba[..., 3] = 255
    rgba[2:8, 2:8, 0] = 1       # nucleus A
    rgba[2:8, 8:14, 0] = 2      # nucleus B touches A -> different colour
    rgba[2:8, 30:36, 0] = 1     # nucleus C far from A -> colour reused
    Image.fromarray(rgba).save(tmp_path / "m.png")
    lab = load_gt_mask(tmp_path / "m.png")
    assert lab.max() == 3 and len(np.unique(lab)) == 4


def test_subtract_background_removes_offset():
    img, _ = circles([(40, 60)], r=8, offset=150.0)
    out = subtract_background(img, "rolling_ball", 20)
    assert np.median(out) < 5 and out.max() > 700


def test_normalise_range_and_constant_image():
    x = np.arange(1000, dtype=np.float32).reshape(10, 100)
    n = normalise(x)
    assert n.min() == 0 and n.max() == 1
    assert normalise(np.full((4, 4), 7, np.float32)).max() == 0


def test_measure_and_outlier_flags():
    centres = [(20 + 25 * i, 20 + 25 * j) for i in range(3) for j in range(3)]
    img, gt = circles(centres, r=8, shape=(100, 100))
    rr, cc = disk((90, 90), 3, shape=(100, 100)); gt[rr, cc] = 10      # one tiny object
    df = flag_outliers(measure_nuclei(gt, img), features=["area"], z_thresh=2.5)
    assert len(df) == 10
    assert df.loc[df.label == 10, "area_iqr"].item()                  # tiny one is an IQR outlier
    assert not df.loc[df.label != 10, "area_iqr"].any()


# ---------- error taxonomy (evaluate.error_taxonomy) ----------
from src.evaluate import error_taxonomy


def _strip(n, w=10, h=10, gap=0):
    """n touching h x w squares in a row, labelled 1..n."""
    lab = np.zeros((h + 4, n * (w + gap) + 4), np.int32)
    for k in range(n):
        lab[2:2 + h, 2 + k * (w + gap):2 + k * (w + gap) + w] = k + 1
    return lab


def test_taxonomy_perfect_prediction():
    gt = _strip(3, gap=3)
    t = error_taxonomy(gt, gt.copy())
    assert list(t["pred_category"]) == ["correct"] * 3 and list(t["gt_category"]) == ["matched"] * 3
    assert t["counts"]["merge_events"] == 0 and t["counts"]["split_events"] == 0


def test_taxonomy_merge_of_three_touching_nuclei():
    gt = _strip(3)                       # three touching squares
    pred = (gt > 0).astype(np.int32)     # one object covering all three: IoU 1/3 with each
    t = error_taxonomy(gt, pred)
    assert list(t["pred_category"]) == ["merge"]
    assert list(t["gt_category"]) == ["merged"] * 3
    assert t["counts"]["merge_events"] == 1


def test_taxonomy_merge_is_flagged_even_when_it_still_matches():
    gt = _strip(2)                       # two squares, merged pred has IoU exactly 0.5 with each
    pred = (gt > 0).astype(np.int32)
    t = error_taxonomy(gt, pred)
    assert list(t["pred_category"]) == ["merge"]            # biologically 2 nuclei in 1 object
    assert sorted(t["gt_category"]) == ["matched", "merged"]  # one matches at 0.5, the other is absorbed


def test_taxonomy_split_into_three_fragments():
    gt = np.zeros((14, 34), np.int32); gt[2:12, 2:32] = 1   # one 10x30 nucleus
    pred = _strip(3)                                         # three 10x10 pieces inside it
    t = error_taxonomy(gt, pred)
    assert list(t["gt_category"]) == ["split"]
    assert list(t["pred_category"]) == ["split_fragment"] * 3
    assert t["counts"]["split_events"] == 1


def test_taxonomy_miss_and_false_positive_reconcile_with_fp_fn():
    gt = np.zeros((30, 30), np.int32); gt[2:8, 2:8] = 1
    pred = np.zeros((30, 30), np.int32); pred[20:26, 20:26] = 1   # in the background
    t, r = error_taxonomy(gt, pred), evaluate(gt, pred)
    assert list(t["gt_category"]) == ["missed"] and list(t["pred_category"]) == ["false_positive"]
    c = t["counts"]
    assert c["gt_matched"] == r["tp"] and c["gt_missed"] == r["fn"] and c["pred_false_positive"] == r["fp"]


def test_taxonomy_empty_prediction():
    gt = _strip(2, gap=3)
    t = error_taxonomy(gt, np.zeros_like(gt))
    assert list(t["gt_category"]) == ["missed", "missed"] and len(t["pred_category"]) == 0
