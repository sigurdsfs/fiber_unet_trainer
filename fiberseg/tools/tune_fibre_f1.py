# tune_fibre_f1.py
"""Fibre-level (object) counts for a whole grid of threshold rules, for tuning by fibre F1.

A hysteresis rule (low, high) keeps every connected component of `prob > low` whose maximum
is `> high` (skimage semantics); a fixed threshold t is the special case low = high = t.
For each low the components are labelled and skeletonised ONCE - components are disjoint, so
the skeleton of any kept subset is the matching subset of that skeleton - and each high only
selects components. The fibre-level rules are exactly those of
evaluate_predictions.object_metrics (centreline coverage >= 0.5 within the tolerance).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

from .evaluate_predictions import DEFAULT_TOLERANCE_PX, OBJECT_MIN_COVERAGE, _distance_to

EIGHT = np.ones((3, 3), bool)
# The top values matter for the FIXED threshold (the grid diagonal, low == high): arm C's
# fibre-F1 optimum sat at 0.95, the old top of the grid, in 4 of 5 folds (2026-11-11).
LOWS = np.round(np.concatenate([np.arange(0.05, 0.951, 0.05), [0.97, 0.98, 0.99, 0.995]]), 3)
HIGHS = LOWS.copy()


def gt_parts(gt: np.ndarray, tolerance_px: float = DEFAULT_TOLERANCE_PX) -> dict:
    """Everything about the ground truth the grid needs, computed once per image."""
    gt = gt > 0
    labels, n = ndi.label(gt, structure=EIGHT)
    skel = skeletonize(gt)
    g_sk = labels[skel]
    return {"n_gt": n, "skel": skel, "g_sk": g_sk,
            "sk_len": np.bincount(g_sk, minlength=n + 1)[1:].astype(np.float64),
            "near": _distance_to(gt) <= tolerance_px}


def object_counts_grid(prob: np.ndarray, gt, lows=LOWS, highs=HIGHS,
                       tolerance_px: float = DEFAULT_TOLERANCE_PX,
                       min_coverage: float = OBJECT_MIN_COVERAGE) -> dict:
    """Fibre counts for every (low, high) with high >= low; other cells are -1.

    Returns arrays of shape (len(lows), len(highs)): `found` (labelled fibres found),
    `pred` (predicted objects), `real` (predicted objects on a labelled fibre), plus the
    scalar `gt` (labelled fibres). `gt` may be a mask or the dict from gt_parts().
    """
    g = gt if isinstance(gt, dict) else gt_parts(gt, tolerance_px)
    L, H = len(lows), len(highs)
    found = np.full((L, H), -1.0)
    pred = np.full((L, H), -1.0)
    real = np.full((L, H), -1.0)
    flat_prob = prob.ravel()
    for li, low in enumerate(lows):
        lab, n = ndi.label(prob > low, structure=EIGHT)
        if n == 0:
            for hi, high in enumerate(highs):
                if high >= low:
                    found[li, hi] = pred[li, hi] = real[li, hi] = 0.0
            continue
        flat = lab.ravel()
        fg = flat > 0
        cmax = np.full(n, -np.inf)
        np.maximum.at(cmax, flat[fg] - 1, flat_prob[fg])
        skel = skeletonize(lab > 0)
        sk_lab = lab[skel]
        tot = np.bincount(sk_lab, minlength=n + 1)[1:].astype(np.float64)
        hit = np.bincount(sk_lab, weights=g["near"][skel].astype(np.float64), minlength=n + 1)[1:]
        is_real = hit / np.maximum(tot, 1.0) >= min_coverage
        last_keep, last_found = None, 0.0
        for hi, high in enumerate(highs):
            if high < low:
                continue
            keep = cmax > high
            if last_keep is not None and np.array_equal(keep, last_keep):
                f = last_found
            elif not keep.any() or g["n_gt"] == 0:
                f = 0.0
            else:
                near_pred = _distance_to(np.concatenate([[False], keep])[lab]) <= tolerance_px
                cov = np.bincount(g["g_sk"], weights=near_pred[g["skel"]].astype(np.float64),
                                  minlength=g["n_gt"] + 1)[1:] / np.maximum(g["sk_len"], 1.0)
                f = float((cov >= min_coverage).sum())
            found[li, hi], pred[li, hi], real[li, hi] = f, float(keep.sum()), float((keep & is_real).sum())
            last_keep, last_found = keep, f
    return {"found": found, "pred": pred, "real": real, "gt": float(g["n_gt"])}


def fibre_f1_from_counts(found, pred, real, gt, eps: float = 1e-9):
    """Fibre precision/recall/F1 arrays from summed counts (invalid cells stay -inf)."""
    valid = pred >= 0
    P = np.where(valid, real / np.maximum(pred, 1), 0.0)
    R = np.where(valid, found / max(gt, 1), 0.0)
    f1 = np.where(valid, 2 * P * R / np.maximum(P + R, eps), -np.inf)
    return {"fibre_f1": f1, "fibre_precision": P, "fibre_recall": R}


def mask_counts(mask: np.ndarray, g: dict, tolerance_px: float = DEFAULT_TOLERANCE_PX,
                min_coverage: float = OBJECT_MIN_COVERAGE) -> dict:
    """found/pred/real/gt for ONE binary mask (same rules as object_counts_grid);
    `g` is the dict from gt_parts()."""
    lab, n = ndi.label(mask, structure=EIGHT)
    if n == 0:
        return {"found": 0.0, "pred": 0.0, "real": 0.0, "gt": float(g["n_gt"])}
    skel = skeletonize(mask)
    sk_lab = lab[skel]
    tot = np.bincount(sk_lab, minlength=n + 1)[1:].astype(np.float64)
    hit = np.bincount(sk_lab, weights=g["near"][skel].astype(np.float64), minlength=n + 1)[1:]
    real = float((hit / np.maximum(tot, 1.0) >= min_coverage).sum())
    found = 0.0
    if g["n_gt"]:
        near_pred = _distance_to(mask) <= tolerance_px
        cov = np.bincount(g["g_sk"], weights=near_pred[g["skel"]].astype(np.float64),
                          minlength=g["n_gt"] + 1)[1:] / np.maximum(g["sk_len"], 1.0)
        found = float((cov >= min_coverage).sum())
    return {"found": found, "pred": float(n), "real": real, "gt": float(g["n_gt"])}
