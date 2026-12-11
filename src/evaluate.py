"""Object-level evaluation of a predicted label image against ground truth."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def overlap_counts(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Pixel counts for every (gt_label, pred_label) pair, background included:
    entry [i, j] = number of pixels with gt == i and pred == j. Row 0 / column 0
    are background, so row sums are GT areas and column sums are predicted areas.
    One joint histogram instead of an O(N*M) loop over masks."""
    g = gt.ravel().astype(np.int64)
    p = pred.ravel().astype(np.int64)
    inter = np.zeros((int(g.max()) + 1, int(p.max()) + 1), dtype=np.int64)
    np.add.at(inter, (g, p), 1)
    return inter


def iou_matrix(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """IoU between every GT object (rows) and every predicted object (cols)."""
    ng, npd = int(gt.max()), int(pred.max())
    if ng == 0 or npd == 0:
        return np.zeros((ng, npd))
    full = overlap_counts(gt, pred)
    area_g = full.sum(axis=1)
    area_p = full.sum(axis=0)
    inter = full[1:, 1:]
    union = area_g[1:, None] + area_p[None, 1:] - inter
    return inter / np.maximum(union, 1)


def match(iou: np.ndarray, thresh: float = 0.5):
    """One-to-one matching of GT and predictions with IoU >= thresh.
    Hungarian assignment (maximises total IoU); at thresh >= 0.5 a pair is
    unique anyway, but the assignment keeps it correct for lower thresholds.
    Returns list of (gt_idx, pred_idx, iou) with 0-based indices."""
    if iou.size == 0:
        return []
    r, c = linear_sum_assignment(-iou)
    return [(i, j, iou[i, j]) for i, j in zip(r, c) if iou[i, j] >= thresh]


def evaluate(gt: np.ndarray, pred: np.ndarray, thresh: float = 0.5) -> dict:
    n_gt, n_pred = int(gt.max()), int(pred.max())
    pairs = match(iou_matrix(gt, pred), thresh)
    tp = len(pairs)
    fp, fn = n_pred - tp, n_gt - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(
        n_gt=n_gt, n_pred=n_pred, tp=tp, fp=fp, fn=fn,
        precision=precision, recall=recall, f1=f1,
        mean_matched_iou=float(np.mean([p[2] for p in pairs])) if pairs else 0.0,
        count_error=n_pred - n_gt,
        rel_count_error=(n_pred - n_gt) / n_gt if n_gt else float("nan"),
        # pixel-level foreground Dice, to contrast with object-level scores
        pixel_dice=2 * np.sum((gt > 0) & (pred > 0)) / max(np.sum(gt > 0) + np.sum(pred > 0), 1),
    )


# Categories, chosen so that every object gets exactly one:
PRED_CATEGORIES = ("correct", "merge", "split_fragment", "false_positive", "other")
GT_CATEGORIES = ("matched", "merged", "split", "missed", "other")


def error_taxonomy(gt: np.ndarray, pred: np.ndarray, thresh: float = 0.5,
                   cover: float = 0.5, inside: float = 0.5, empty: float = 0.1,
                   merge_min_area: int = 0) -> dict:
    """Explain WHY objects fail to match, for both sides.

    Two overlap ratios, from the overlap table:
      GT nucleus i is COVERED by prediction j  if >= `cover`  of i's area lies in j
      prediction j lies INSIDE GT nucleus i    if >= `inside` of j's area lies in i

    Every predicted object gets one category (checked in this order):
      merge           covers >= 2 GT nuclei (biologically it holds 2+ nuclei, so this
                      is flagged even when it still matches one of them at IoU >= 0.5)
      correct         matched one-to-one at IoU >= thresh
      split_fragment  lies inside a GT nucleus that has >= 2 predictions inside it
      false_positive  >= 1 - `empty` of it lies on GT background
      other           overlaps something, but none of the above (boundary error)
    Every GT nucleus gets one category:
      matched  matched at IoU >= thresh
      merged   unmatched, and covered by a merge prediction (it was absorbed)
      split    unmatched, and >= 2 predictions lie inside it
      missed   unmatched, and < `empty` of its area is covered by any prediction
      other    unmatched for another reason (boundary error)
    Event counts: merge_events = predictions covering >= 2 GT nuclei; split_events =
    GT nuclei with >= 2 predictions inside (matched or not).
    merge_min_area: only GT objects at least this big count towards a merge. The BBBC039
    annotations include tiny specks (debris, micronuclei); a nucleus "merged" with a
    30 px speck still holds one nucleus' DNA, so biology.py sets this to its debris gate.
    Returns counts plus per-object category arrays (index k = label k + 1)."""
    n_gt, n_pred = int(gt.max()), int(pred.max())
    full = overlap_counts(gt, pred)
    full = np.pad(full, ((0, n_gt + 1 - full.shape[0]), (0, n_pred + 1 - full.shape[1])))
    area_g = full.sum(axis=1)[1:]
    area_p = full.sum(axis=0)[1:]
    inter = full[1:, 1:]                                         # (n_gt, n_pred)
    covered = inter >= cover * np.maximum(area_g, 1)[:, None]    # GT i covered by pred j
    inside = inter >= inside * np.maximum(area_p, 1)[None, :]    # pred j inside GT i
    pairs = match(iou_matrix(gt, pred), thresh) if n_gt and n_pred else []
    gt_matched = {i for i, _, _ in pairs}
    pred_matched = {j for _, j, _ in pairs}

    big = area_g >= merge_min_area
    is_merge = (covered & big[:, None]).sum(axis=0) >= 2         # per prediction
    n_inside = inside.sum(axis=1)                                # per GT nucleus
    pred_cat = []
    for j in range(n_pred):
        if is_merge[j]:
            c = "merge"
        elif j in pred_matched:
            c = "correct"
        elif np.any(inside[:, j] & (n_inside >= 2)):
            c = "split_fragment"
        elif full[0, j + 1] >= (1 - empty) * area_p[j]:
            c = "false_positive"
        else:
            c = "other"
        pred_cat.append(c)
    gt_cat = []
    for i in range(n_gt):
        if i in gt_matched:
            c = "matched"
        elif np.any(covered[i] & is_merge):
            c = "merged"
        elif n_inside[i] >= 2:
            c = "split"
        elif inter[i].sum() < empty * area_g[i]:
            c = "missed"
        else:
            c = "other"
        gt_cat.append(c)
    pred_cat, gt_cat = np.array(pred_cat, dtype=object), np.array(gt_cat, dtype=object)
    counts = {f"pred_{c}": int((pred_cat == c).sum()) for c in PRED_CATEGORIES}
    counts.update({f"gt_{c}": int((gt_cat == c).sum()) for c in GT_CATEGORIES})
    counts.update(merge_events=int(is_merge.sum()), split_events=int((n_inside >= 2).sum()))
    return dict(counts=counts, pred_category=pred_cat, gt_category=gt_cat)
