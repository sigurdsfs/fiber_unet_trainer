# evaluate_predictions.py
"""Compute per-image binary segmentation metrics against ground truth and write a CSV.

Matches each prediction mask in `--pred-dir` (named `{image_stem}{suffix}`, the convention
used by `predict_tiles.py`/`predict_all.py`) back to its source image via the config's
`data.images_dir`/`data.mask_pattern` (same pairing logic as `dataset.find_pairs`), then
compares it against the corresponding ground-truth mask pixel-by-pixel.

Looks for each prediction under `--pred-dir/<train|validation|test>/` first, matching
`predict_all.py`'s split-subfolder layout, then falls back to a flat `--pred-dir` for
predictions written by `predict_tiles.py` (single image) or older flat `predict_all.py` runs.
"""
from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

from ..config import load_config
from ..dataset import SPLIT_DIRS, _read_gray, find_pairs

FIELDNAMES = [
    "image", "split",
    "accuracy", "precision", "recall", "specificity",
    "dice", "iou", "tversky", "f2",
    "tol_precision", "tol_recall", "tol_f1", "cldice",
    "obj_precision", "obj_recall", "obj_f1",
    "obj_gt", "obj_found", "obj_pred", "obj_real", "obj_fragments",
    "tp", "fp", "fn", "tn",
]

# Fibre-level (object) detection: a fibre/object counts when at least this fraction of
# its centreline lies inside the other mask (grown by the tolerance radius).
OBJECT_MIN_COVERAGE = 0.5
_EIGHT = np.ones((3, 3), dtype=bool)

# Pixel radius for the tolerance-aware metrics (tol_*). Fibers are only a few pixels
# wide, so a 1-2 px disagreement in where the annotator drew the edge - well within
# normal annotation noise - costs strict dice a large fraction of the fiber. tol_*
# forgive offsets up to this radius, so the gap between dice and tol_f1 says how much
# of the "error" is boundary placement rather than missed/phantom fibers.
DEFAULT_TOLERANCE_PX = 2.0

# Kept separate from FIELDNAMES (not a compute_metrics() output) so callers
# that derive a "metric names" list from FIELDNAMES[2:] - predict_all.py and
# postprocess_masks.py, for their raw_*/post_*/delta_* column expansion -
# don't pick this up and try to look it up in a metrics dict that doesn't
# have it. It depends only on the ground-truth mask, not the prediction, so
# it never gets a raw/post/delta split anyway - just added once per row.
GT_FRACTION_COLUMN = "GT Foreground Fraction (%)"


def gt_foreground_fraction(mask: np.ndarray) -> float:
    """Percentage of `mask` that is foreground (`mask > 0`, this codebase's
    convention throughout)."""
    return 100.0 * float((mask > 0).mean())


def _distance_to(mask: np.ndarray) -> np.ndarray:
    """Euclidean distance (px) from every pixel to the nearest True pixel of `mask`
    (all +inf if `mask` is empty)."""
    if not mask.any():
        return np.full(mask.shape, np.inf, dtype=np.float32)
    # distanceTransform measures distance to the nearest ZERO pixel, so invert.
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def tolerance_metrics(
    pred: np.ndarray,
    targ: np.ndarray,
    tolerance_px: float = DEFAULT_TOLERANCE_PX,
    eps: float = 1e-8,
) -> dict[str, float]:
    """Boundary-tolerant precision/recall/F1 plus clDice for boolean masks.

    * tol_precision: fraction of predicted pixels within `tolerance_px` of a GT pixel.
    * tol_recall:    fraction of GT pixels within `tolerance_px` of a predicted pixel.
    * tol_f1:        harmonic mean of the two.
    * cldice:        centerline dice (Shit et al. 2021) - skeleton of the prediction
                     inside the GT vs skeleton of the GT inside the prediction. Scores
                     fiber *topology* (found / broken / phantom), largely independent of
                     how wide either mask draws the fiber. It is width-tolerant, NOT
                     offset-tolerant: a thin fiber drawn a couple of px off puts its
                     skeleton outside the other mask. Use tol_f1 for offset tolerance.
    """
    near_targ = _distance_to(targ) <= tolerance_px
    near_pred = _distance_to(pred) <= tolerance_px
    tol_precision = float(near_targ[pred].sum()) / (pred.sum() + eps)
    tol_recall = float(near_pred[targ].sum()) / (targ.sum() + eps)
    tol_f1 = 2 * tol_precision * tol_recall / (tol_precision + tol_recall + eps)

    skel_pred = skeletonize(pred)
    skel_targ = skeletonize(targ)
    t_prec = float((skel_pred & targ).sum()) / (skel_pred.sum() + eps)
    t_sens = float((skel_targ & pred).sum()) / (skel_targ.sum() + eps)
    cldice = 2 * t_prec * t_sens / (t_prec + t_sens + eps)

    return {
        "tol_precision": tol_precision,
        "tol_recall": tol_recall,
        "tol_f1": tol_f1,
        "cldice": cldice,
        **object_metrics(pred, targ, skel_pred, skel_targ, near_pred, near_targ, eps=eps),
    }


def _centreline_coverage(mask, skel, near_other):
    """Per connected component of `mask` (8-connectivity): the fraction of its centreline
    pixels that fall inside `near_other`. Returns (labels, n_components, coverage[n])."""
    labels, n = ndi.label(mask, structure=_EIGHT)
    if n == 0:
        return labels, 0, np.zeros(0)
    lab = labels[skel]
    total = np.bincount(lab, minlength=n + 1)[1:].astype(np.float64)
    hit = np.bincount(lab, weights=near_other[skel].astype(np.float64), minlength=n + 1)[1:]
    return labels, n, hit / np.maximum(total, 1.0)


def object_metrics(pred, targ, skel_pred, skel_targ, near_pred, near_targ,
                   min_coverage: float = OBJECT_MIN_COVERAGE, eps: float = 1e-8) -> dict[str, float]:
    """Fibre-level detection metrics: fibres are counted, not pixels.

    Objects are 8-connected components. A ground-truth fibre is FOUND when at least
    `min_coverage` of its centreline lies inside the prediction grown by the tolerance
    radius (`near_pred`); a predicted object is REAL when at least `min_coverage` of its
    centreline lies inside the ground truth grown likewise (`near_targ`). Centreline vs
    AREA, so a width disagreement costs nothing and a thick fibre is not penalised; the
    tolerance only forgives a small sideways offset on thin fibres.

    * obj_recall = found / labelled fibres,  obj_precision = real / predicted objects.
    * obj_gt/obj_found/obj_pred/obj_real are the raw counts - sum them over images and
      recompute the ratios for a dataset-level score (per-image ratios are undefined on
      images without fibres). obj_pred - obj_real is the number of false objects.
    * obj_fragments: predicted objects overlapping the found fibres; divided by obj_found
      it is the mean number of pieces a found fibre is predicted in (1.0 = unbroken).

    Limitation: touching or crossing fibres form ONE component and count as one object.
    """
    gt_labels, n_gt, cov_gt = _centreline_coverage(targ, skel_targ, near_pred)
    pred_labels, n_pred, cov_pred = _centreline_coverage(pred, skel_pred, near_targ)
    found = cov_gt >= min_coverage
    real = cov_pred >= min_coverage

    fragments = 0
    if found.any() and n_pred:
        both = (gt_labels > 0) & (pred_labels > 0)
        pairs = np.unique(gt_labels[both].astype(np.int64) * (n_pred + 1) + pred_labels[both])
        pieces = np.bincount(pairs // (n_pred + 1), minlength=n_gt + 1)[1:]
        fragments = int(pieces[found].sum())

    n_found, n_real = int(found.sum()), int(real.sum())
    precision = n_real / (n_pred + eps)
    recall = n_found / (n_gt + eps)
    return {
        "obj_precision": precision,
        "obj_recall": recall,
        "obj_f1": 2 * precision * recall / (precision + recall + eps),
        "obj_gt": float(n_gt),
        "obj_found": float(n_found),
        "obj_pred": float(n_pred),
        "obj_real": float(n_real),
        "obj_fragments": float(fragments),
    }


def compute_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    alpha: float = 0.3,
    beta: float = 0.7,
    eps: float = 1e-8,
    tolerance_px: float = DEFAULT_TOLERANCE_PX,
) -> dict[str, float]:
    """Binary segmentation metrics for one image, using the same tp/fp/fn formulas as
    `lit_module._stats_from_counts` plus classic accuracy/specificity/confusion counts,
    and the boundary-tolerant / topology metrics from `tolerance_metrics`.
    """
    if pred_mask.shape != gt_mask.shape:
        raise ValueError(
            f"Prediction shape {pred_mask.shape} does not match ground truth shape "
            f"{gt_mask.shape}."
        )

    pred = pred_mask > 0
    targ = gt_mask > 0

    tp = float(np.sum(pred & targ))
    fp = float(np.sum(pred & ~targ))
    fn = float(np.sum(~pred & targ))
    tn = float(np.sum(~pred & ~targ))

    return {
        "accuracy": (tp + tn) / (tp + tn + fp + fn + eps),
        "precision": tp / (tp + fp + eps),
        "recall": tp / (tp + fn + eps),
        "specificity": tn / (tn + fp + eps),
        "dice": (2 * tp) / (2 * tp + fp + fn + eps),
        "iou": tp / (tp + fp + fn + eps),
        "tversky": tp / (tp + alpha * fp + beta * fn + eps),
        "f2": (5 * tp) / (5 * tp + 4 * fn + fp + eps),
        **tolerance_metrics(pred, targ, tolerance_px=tolerance_px, eps=eps),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compute per-image segmentation metrics for a folder of prediction "
        "masks against the ground truth referenced by a config, and save them to a CSV."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--pred-dir", required=True, help="Folder containing prediction masks.")
    parser.add_argument(
        "--suffix",
        default="_pred.tif",
        help="Filename suffix used for prediction masks, matching predict_all.py's "
        "--suffix (default: _pred.tif).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output CSV path (default: <pred-dir>/metrics.csv).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    pred_dir = Path(args.pred_dir)

    pairs = find_pairs(cfg.data)

    rows = []
    missing = []

    for pair in pairs:
        # predict_all.py writes into a train/validation/test subfolder by split; older
        # runs (or predict_tiles.py on a single image) may have written flat instead.
        candidates = [
            pred_dir / SPLIT_DIRS[pair.split] / f"{pair.image_path.stem}{args.suffix}",
            pred_dir / f"{pair.image_path.stem}{args.suffix}",
        ]
        pred_path = next((p for p in candidates if p.exists()), None)
        if pred_path is None:
            missing.append(candidates[0])
            continue

        gt_mask = _read_gray(pair.mask_path)
        pred_mask = _read_gray(pred_path)

        metrics = compute_metrics(
            pred_mask,
            gt_mask,
            alpha=cfg.train.loss.tversky_alpha,
            beta=cfg.train.loss.tversky_beta,
        )
        row = {"image": pair.image_path.name, "split": pair.split}
        row[GT_FRACTION_COLUMN] = gt_foreground_fraction(gt_mask)
        row.update(metrics)
        rows.append(row)

    if missing:
        print(
            f"Warning: {len(missing)} prediction files were not found in {pred_dir} "
            f"(first missing: {missing[0].name})."
        )

    if not rows:
        raise FileNotFoundError(
            f"No matching prediction files found in {pred_dir} using suffix {args.suffix!r}."
        )

    output_fieldnames = FIELDNAMES[:2] + [GT_FRACTION_COLUMN] + FIELDNAMES[2:]
    out_path = Path(args.out) if args.out else pred_dir / "metrics.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=output_fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    means = {k: statistics.fmean(row[k] for row in rows) for k in FIELDNAMES[2:]}
    print(f"Wrote {len(rows)} rows to {out_path}")
    print("Mean metrics: " + ", ".join(f"{k}={v:.4f}" for k, v in means.items()))


if __name__ == "__main__":
    main()
