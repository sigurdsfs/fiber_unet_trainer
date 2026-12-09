# auto_tune.py
"""Post-training threshold calibration: tune on validation, score on test, save in the checkpoint.

Runs automatically at the end of every training run (`train.auto_tune_threshold`,
default on) and can be run by hand to backfill an existing checkpoint.

For each mode in `train.auto_tune_modes` the decision rule is tuned on the VALIDATION
split to maximize `train.auto_tune_metric` (micro-averaged, full-image tiled inference):
    fixed      -> train.threshold                        (probability-map sweep)
    hysteresis -> inference.hysteresis_low/high           (exact grid, hysteresis_counts)
    ridge      -> inference.ridge_threshold              (sweep of the enhance_ridges response)
Every image's probability map is computed once and shared by all modes. The TEST split
is then scored per image for each mode at its tuned values (plus `fixed-untuned`, the
untuned config threshold, as a reference), using evaluate_predictions.compute_metrics -
so each `test_metrics_<mode>.csv` feeds straight into `tools.compare_runs`.

Outputs (in `out_dir`, and as MLflow artifacts under `threshold_tuning/` when a run id is
given): `tuned_thresholds.json`, `test_metrics_<mode>.csv`. The tuned values are also
written into the checkpoint under `tuned_thresholds.TUNED_KEY`, which
`predict_tiles.load_predictor` applies automatically. The test split never influences
any tuned value.

Backfill an existing checkpoint:
    python -m fiberseg.tools.auto_tune --config <cfg> --checkpoint <best.ckpt> \
        [--run-id <mlflow run id>] [--out-dir <dir, default: checkpoint's folder>]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..config import load_config
from ..dataset import _normalize_image, _read_gray, find_pairs
from ..predict_tiles import binarize_prob, load_predictor, predict_prob
from ..tuned_thresholds import TUNED_KEY
from .evaluate_predictions import compute_metrics
from .tune_hysteresis_threshold import hysteresis_counts
from .tune_threshold import _best_index, _counts_at, _threshold_grid, metrics_from_counts

FIXED_STEPS = 99
HYST_LOWS = np.round(np.arange(0.05, 0.951, 0.05), 3)
HYST_HIGHS = np.round(np.arange(0.05, 0.9951, 0.005), 4)
REFERENCE_MODE = "fixed-untuned"
REPORT_METRICS = ["dice", "precision", "recall", "iou", "tol_f1", "cldice",
                  "obj_f1", "obj_precision", "obj_recall", "obj_false_per_image",
                  "obj_pieces_per_fibre", "obj_phantom_per_image", "obj_partial_per_image",
                  "obj_split_rate", "obj_merge_rate", "obj_count_error_per_image",
                  "obj_abs_count_error_per_image"]


def _ridge_response(prob: np.ndarray, cfg) -> np.ndarray:
    from .fiber_gap_repair import enhance_ridges

    return enhance_ridges(
        prob,
        method=cfg.inference.ridge_method,
        sigmas=tuple(cfg.inference.ridge_sigmas),
        device=cfg.inference.ridge_device,
    )


def _split_images(cfg, split: str, model, device):
    """Yield (name, prob, gt) for every image of `split`, one probability map each."""
    pairs = [p for p in find_pairs(cfg.data) if p.split == split]
    if not pairs:
        raise RuntimeError(f"No images in split {split!r}.")
    for i, pair in enumerate(pairs, start=1):
        print(f"  [{split} {i}/{len(pairs)}] {pair.image_path.name}", flush=True)
        prob = predict_prob(_normalize_image(_read_gray(pair.image_path)), model, cfg, device)
        yield pair.image_path.name, prob, _read_gray(pair.mask_path) > 0


def _keeping(images, kept: list):
    """Pass (name, prob, gt) through, keeping a float16 copy for the flood-guard step."""
    for name, prob, gt in images:
        kept.append((name, prob.astype(np.float16), gt))
        yield name, prob, gt


FLOOD_GUARD_F1_TOLERANCE = 0.005


def tune_flood_guard(cfg, kept: list, hyst: dict, metric: str) -> dict:
    """Pick inference.hysteresis_max_growth at the tuned hysteresis low/high.

    Every candidate in `cfg.train.auto_tune_flood_guard` plus "off" is scored on the kept
    validation maps (pooled). For a pixel metric the best score wins. Fibre F1 is blind
    to floods (a flood is one object that still covers its fibre), so for `fibre_f1`
    the guard is chosen by DICE among the candidates whose fibre F1 is within
    FLOOD_GUARD_F1_TOLERANCE of the best. "off" wins ties.
    Returns {"chosen": g or None, "scores": {key: metric}, "dice": {key: dice}}.
    """
    from .fiber_gap_repair import flood_guarded_hysteresis
    from .tune_fibre_f1 import fibre_f1_from_counts, gt_parts, mask_counts

    cands = [None, *sorted({float(g) for g in cfg.train.auto_tune_flood_guard})]
    key = lambda g: "off" if g is None else f"{g:g}"           # noqa: E731
    acc = {g: dict.fromkeys(("found", "pred", "real", "gt", "tp", "fp", "fn"), 0.0) for g in cands}
    for i, (name, prob16, gt) in enumerate(kept, start=1):
        prob = prob16.astype(np.float32)
        g_parts = gt_parts(gt) if metric == "fibre_f1" else None
        done = []      # (mask, counts) already scored for this image
        for g in cands:
            mask = flood_guarded_hysteresis(prob, hyst["low"], hyst["high"], g)
            c = next((c for m, c in done if np.array_equal(m, mask)), None)
            if c is None:
                tp = float(np.sum(mask & gt))
                c = {"tp": tp, "fp": float(mask.sum()) - tp, "fn": float(gt.sum()) - tp}
                if metric == "fibre_f1":
                    c.update(mask_counts(mask, g_parts))
                done.append((mask, c))
            for k, v in c.items():
                acc[g][k] += v
        if i % 20 == 0:
            print(f"  [flood guard {i}/{len(kept)}]", flush=True)
    a_, b_ = cfg.train.loss.tversky_alpha, cfg.train.loss.tversky_beta
    px = {key(g): metrics_from_counts(np.array(a["tp"]), np.array(a["fp"]), np.array(a["fn"]), a_, b_)
          for g, a in acc.items()}
    dice = {k: float(m["dice"]) for k, m in px.items()}
    if metric == "fibre_f1":
        scores = {key(g): float(fibre_f1_from_counts(np.array(a["found"]), np.array(a["pred"]),
                                                     np.array(a["real"]), a["gt"])["fibre_f1"])
                  for g, a in acc.items()}
        ok = [g for g in cands if scores[key(g)] >= max(scores.values()) - FLOOD_GUARD_F1_TOLERANCE]
        best = max(ok, key=lambda g: (dice[key(g)], g is None))
    else:
        scores = {k: float(m[metric]) for k, m in px.items()}
        best = max(cands, key=lambda g: (scores[key(g)], g is None))
    print("  flood guard on val (" + metric + " / dice): "
          + ", ".join(f"{k}={scores[k]:.4f}/{dice[k]:.4f}" for k in scores)
          + f" -> {'off' if best is None else f'{best:g}x'}", flush=True)
    return {"chosen": best, "scores": scores, "dice": dice}


def tune_modes_fibre_f1(cfg, model, device, modes, *, split: str = "val", images=None) -> dict:
    """Tune fixed/hysteresis to maximise pooled FIBRE F1 on `split` (tune_fibre_f1 grid).

    The fixed threshold is searched on the grid's diagonal (low = high); hysteresis on the
    cells with high > low. Pixel metrics at the chosen values are reported alongside."""
    from .tune_fibre_f1 import HIGHS, LOWS, fibre_f1_from_counts, object_counts_grid

    L, H = len(LOWS), len(HIGHS)
    obj = {k: np.zeros((L, H)) for k in ("found", "pred", "real")}
    pix = [np.zeros((L, H)) for _ in range(3)]
    n_gt = 0.0
    for _, prob, fiber in images if images is not None else _split_images(cfg, split, model, device):
        g = object_counts_grid(prob, fiber, LOWS, HIGHS)
        for k in obj:
            obj[k] += np.where(g[k] >= 0, g[k], 0.0)
        n_gt += g["gt"]
        tp, fp, fn = hysteresis_counts(prob, fiber, LOWS, HIGHS)
        diag = np.isclose(LOWS[:, None], HIGHS[None, :])
        fixed_tp, fixed_fp, fixed_fn = _counts_at(prob, fiber, LOWS)    # exact for high == low
        for arr, fixed in zip((tp, fp, fn), (fixed_tp, fixed_fp, fixed_fn)):
            arr[diag] = np.broadcast_to(fixed[:, None], arr.shape)[diag]
        for a_, c_ in zip(pix, (tp, fp, fn)):
            a_ += c_
    valid = HIGHS[None, :] >= LOWS[:, None]
    for k in obj:
        obj[k] = np.where(valid, obj[k], -1.0)
    f = fibre_f1_from_counts(obj["found"], obj["pred"], obj["real"], n_gt)
    px = metrics_from_counts(*pix, cfg.train.loss.tversky_alpha, cfg.train.loss.tversky_beta)
    diag = np.isclose(LOWS[:, None], HIGHS[None, :])
    params, val_stats = {}, {}
    for mode in modes:
        cells = diag if mode == "fixed" else valid & ~diag
        score = np.where(cells, f["fibre_f1"], -np.inf)
        li, hi = np.unravel_index(int(np.argmax(score)), score.shape)
        params[mode] = ({"threshold": float(LOWS[li])} if mode == "fixed"
                        else {"low": float(LOWS[li]), "high": float(HIGHS[hi])})
        val_stats[mode] = {**{k: float(v[li, hi]) for k, v in px.items()},
                           **{k: float(v[li, hi]) for k, v in f.items()}}
    return {"modes": params, "val": val_stats}


def tune_modes(cfg, model, device, modes, *, metric: str = "dice", split: str = "val") -> dict:
    """Tune every mode in `modes` on `split`; returns {"modes": params, "val": stats}.

    With hysteresis among the modes and `train.auto_tune_flood_guard` non-empty, the flood
    guard is then picked at the tuned low/high (tune_flood_guard) and stored as
    modes.hysteresis.max_growth, its candidate scores under "flood_guard"."""
    images = _split_images(cfg, split, model, device)
    kept = [] if ("hysteresis" in modes and cfg.train.auto_tune_flood_guard) else None
    if kept is not None:
        images = _keeping(images, kept)
    if metric == "fibre_f1":
        out = tune_modes_fibre_f1(cfg, model, device, modes, split=split, images=images)
    else:
        out = _tune_modes_pixel(cfg, modes, metric, images)
    if "hysteresis" in modes:
        out["modes"]["hysteresis"]["max_growth"] = None
    if kept:
        fg = tune_flood_guard(cfg, kept, out["modes"]["hysteresis"], metric)
        out["modes"]["hysteresis"]["max_growth"] = fg["chosen"]
        out["flood_guard"] = fg
        # The hysteresis val score of record is the one with the chosen guard.
        out["val"]["hysteresis"][metric] = fg["scores"]["off" if fg["chosen"] is None else f"{fg['chosen']:g}"]
    return out


def _tune_modes_pixel(cfg, modes, metric, images) -> dict:
    grid = _threshold_grid(FIXED_STEPS)
    acc = {}
    for mode in modes:
        shape = (len(HYST_LOWS), len(HYST_HIGHS)) if mode == "hysteresis" else grid.shape
        acc[mode] = [np.zeros(shape) for _ in range(3)]

    for _, prob, fiber in images:
        for mode in modes:
            if mode == "fixed":
                counts = _counts_at(prob, fiber, grid)
            elif mode == "ridge":
                counts = _counts_at(_ridge_response(prob, cfg), fiber, grid)
            else:
                counts = hysteresis_counts(prob, fiber, HYST_LOWS, HYST_HIGHS)
            for a, c in zip(acc[mode], counts):
                a += c

    a, b = cfg.train.loss.tversky_alpha, cfg.train.loss.tversky_beta
    params, val_stats = {}, {}
    for mode in modes:
        metrics = metrics_from_counts(*acc[mode], a, b)
        if mode == "hysteresis":
            valid = HYST_LOWS[:, None] < HYST_HIGHS[None, :]
            score = np.where(valid, metrics[metric], -np.inf)
            li, hi = np.unravel_index(int(np.argmax(score)), score.shape)
            params[mode] = {"low": float(HYST_LOWS[li]), "high": float(HYST_HIGHS[hi])}
            val_stats[mode] = {k: float(v[li, hi]) for k, v in metrics.items()}
        else:
            best = _best_index(grid, metrics[metric], FIXED_STEPS)
            val_stats[mode] = {k: float(v[best]) for k, v in metrics.items()}
            if mode == "fixed":
                params[mode] = {"threshold": float(grid[best])}
            else:
                params[mode] = {
                    "ridge_threshold": float(grid[best]),
                    "ridge_method": cfg.inference.ridge_method,
                    "ridge_sigmas": [float(s) for s in cfg.inference.ridge_sigmas],
                }
    return {"modes": params, "val": val_stats}


def _mode_cfg(cfg, mode: str, params: dict):
    """Copy of `cfg` that binarizes with `mode` at the tuned `params`."""
    c = copy.deepcopy(cfg)
    if mode == REFERENCE_MODE:
        c.inference.threshold_mode = "fixed"
        return c
    c.inference.threshold_mode = mode
    p = params[mode]
    if mode == "fixed":
        c.train.threshold = p["threshold"]
    elif mode == "hysteresis":
        c.inference.hysteresis_low, c.inference.hysteresis_high = p["low"], p["high"]
        c.inference.hysteresis_max_growth = p.get("max_growth")
    else:
        c.inference.ridge_threshold = p["ridge_threshold"]
    return c


def evaluate_modes(cfg, model, device, params: dict, *, split: str = "test"):
    """Per-image metrics on `split` for every tuned mode plus the untuned reference.

    Returns ({mode: DataFrame of per-image rows}, {mode: pooled stats}).
    """
    mode_cfgs = {m: _mode_cfg(cfg, m, params) for m in [REFERENCE_MODE, *params]}
    a, b = cfg.train.loss.tversky_alpha, cfg.train.loss.tversky_beta
    rows = {m: [] for m in mode_cfgs}
    for name, prob, fiber in _split_images(cfg, split, model, device):
        for mode, mcfg in mode_cfgs.items():
            m = compute_metrics(binarize_prob(prob, mcfg), fiber, alpha=a, beta=b)
            rows[mode].append({"image": name, "split": split, **m})

    frames, pooled = {}, {}
    for mode, r in rows.items():
        df = pd.DataFrame(r)
        frames[mode] = df
        stats = metrics_from_counts(df.tp.sum(), df.fp.sum(), df.fn.sum(), a, b)
        stats = {k: float(v) for k, v in stats.items()}
        stats.update(pooled_object_stats(df))
        for k in ("tol_f1", "cldice"):
            if k in df:
                stats[f"mean_{k}"] = float(df[k].mean())
        pooled[mode] = stats
    return frames, pooled


def pooled_object_stats(df: pd.DataFrame) -> dict:
    """Dataset-level fibre detection scores from per-image object counts (summed first)."""
    if "obj_gt" not in df:
        return {}
    gt, found, pred, real = (float(df[c].sum()) for c in ("obj_gt", "obj_found", "obj_pred", "obj_real"))
    eps = 1e-8
    p, r = real / (pred + eps), found / (gt + eps)
    return {
        "obj_precision": p,
        "obj_recall": r,
        "obj_f1": 2 * p * r / (p + r + eps),
        "obj_false_per_image": (pred - real) / max(len(df), 1),
        "obj_pieces_per_fibre": float(df["obj_fragments"].sum()) / (found + eps),
        **({
            "obj_phantom_per_image": float(df["obj_phantom"].sum()) / max(len(df), 1),
            "obj_partial_per_image": float(df["obj_partial"].sum()) / max(len(df), 1),
            "obj_split_rate": float(df["obj_split_fibres"].sum()) / (found + eps),
            "obj_merge_rate": float(df["obj_merged_fibres"].sum()) / (gt + eps),
            "obj_count_error_per_image": float(df["obj_count_error"].mean()),
            "obj_abs_count_error_per_image": float(df["obj_count_error"].abs().mean()),
        } if "obj_phantom" in df else {}),
    }


def pick_overlay_images(frames: dict, n: int) -> list[str]:
    """Test images to render: worst, middle and best by tuned-hysteresis dice (or the first
    tuned mode present), roughly n // 3 of each, without duplicates."""
    if n <= 0:
        return []
    key = "hysteresis" if "hysteresis" in frames else next(m for m in frames if m != REFERENCE_MODE)
    order = frames[key].sort_values("dice").image.tolist()
    k = max(1, n // 3)
    mid = len(order) // 2
    picks = order[:k] + order[max(0, mid - k // 2): mid - k // 2 + k] + order[-k:]
    return list(dict.fromkeys(picks))[:n]


def _legend(width: int, modes: list, colors: dict) -> np.ndarray:
    """White strip explaining the overlay colours and which panel is which mode."""
    import cv2

    bar = np.full((70, width, 3), 255, np.uint8)
    x = 10
    for key, text in (("tp", "fibre found (true positive)"),
                      ("fp", "predicted fibre not in label (false positive)"),
                      ("fn", "labelled fibre missed (false negative)")):
        cv2.rectangle(bar, (x, 10), (x + 24, 30), colors[key], -1)
        cv2.putText(bar, text, (x + 32, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1, cv2.LINE_AA)
        x += 32 + 11 * len(text) + 40
    names = {"fixed": "single tuned threshold", "image": "image (no overlay)",
             "hysteresis": "tuned hysteresis", "ridge": "tuned ridge"}
    pos = {1: ["only"], 2: ["left", "right"], 3: ["left", "middle", "right"]}.get(
        len(modes), [f"panel {i + 1}" for i in range(len(modes))])
    panels = "   |   ".join(f"{i}: {names.get(m, m)}" for i, m in zip(pos, modes))
    cv2.putText(bar, f"Panels - {panels}  (thresholds tuned on the validation split)", (10, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1, cv2.LINE_AA)
    return bar


def render_overlays(cfg, model, device, params: dict, frames: dict, out_dir, n: int) -> list:
    """TP/FP/FN overlays of selected test images, one panel per tuned mode, side by side."""
    import cv2

    from .error_overlays import _COLORS_BGR, render_overlay

    names = pick_overlay_images(frames, n)
    if not names:
        return []
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = {p.image_path.name: p for p in find_pairs(cfg.data) if p.split == "test"}
    modes = [m for m in ("fixed", "hysteresis", "ridge") if m in params]
    # Layout: fixed | plain image | hysteresis (| ridge), so the image sits between the two
    # threshold rules it is compared against.
    layout = [m for m in ("fixed",) if m in modes] + ["image"] + [m for m in modes if m != "fixed"]
    key = "hysteresis" if "hysteresis" in frames else modes[0]
    dice_of = frames[key].set_index("image").dice
    files = []
    for rank, name in enumerate(names, start=1):
        p = pairs[name]
        raw = _read_gray(p.image_path)
        prob = predict_prob(_normalize_image(raw), model, cfg, device)
        gt = _read_gray(p.mask_path) > 0
        panels = []
        for mode in layout:
            if mode == "image":
                none = np.zeros_like(gt)
                panels.append(render_overlay(raw, none, none, 1600, f"{name}  (image, no overlay)"))
                continue
            mc = _mode_cfg(cfg, mode, params)
            pred = binarize_prob(prob, mc)
            m = compute_metrics(pred, gt)
            desc = ", ".join(f"{k}={v:.3f}" for k, v in params[mode].items() if isinstance(v, float))
            cap = (f"{mode} ({desc}) | dice {m['dice']:.3f} P {m['precision']:.2f} R {m['recall']:.2f} "
                   f"| fibres {int(m['obj_pred'])} pred / {int(m['obj_gt'])} true, {int(m['obj_phantom'])} phantom")
            panels.append(render_overlay(raw, gt, pred, 1600, cap))
        h = max(x.shape[0] for x in panels)
        panels = [np.pad(x, ((0, h - x.shape[0]), (0, 0), (0, 0)), constant_values=255) for x in panels]
        dst = out_dir / f"{rank:02d}_dice{dice_of[name]:.2f}_{Path(name).stem}.jpg"
        gap = np.full((h, 40, 3), 255, np.uint8)            # white strip between the panels
        row = [panels[0]]
        for x in panels[1:]:
            row += [gap, x]
        img = np.hstack(row)
        cv2.imwrite(str(dst), np.vstack([_legend(img.shape[1], layout, _COLORS_BGR), img]),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        files.append(dst)
    print(f"Wrote {len(files)} tuned-threshold overlays to {out_dir} (green TP, red FP, blue FN)")
    return files


def embed_in_checkpoint(checkpoint: str | Path, tuned: dict) -> None:
    """Store `tuned` in the checkpoint file under TUNED_KEY (atomic replace)."""
    checkpoint = Path(checkpoint)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    ckpt[TUNED_KEY] = tuned
    tmp = checkpoint.with_name(checkpoint.name + ".tmp")
    torch.save(ckpt, tmp)
    os.replace(tmp, checkpoint)


def _log_to_mlflow(client, run_id: str, tuned: dict, files: list[Path]) -> None:
    for mode, p in tuned["modes"].items():
        for k, v in p.items():
            if k in ("ridge_method", "ridge_sigmas"):
                continue
            client.log_param(run_id, f"tuned.{mode}.{k}", "off" if v is None else round(float(v), 4))
    for phase in ("val", "test"):
        for mode, stats in tuned.get(phase, {}).items():
            for k, v in stats.items():
                name = k.replace("mean_", "")
                if name in REPORT_METRICS or name == "f2":
                    client.log_metric(run_id, f"tuned_{phase}/{mode}/{name}", float(v))
    client.set_tag(run_id, "val_best_threshold_mode", tuned["val_best_mode"])
    for f in files:
        client.log_artifact(run_id, str(f), artifact_path="threshold_tuning")


def auto_tune_checkpoint(cfg, checkpoint, out_dir, *, client=None, run_id=None) -> dict:
    """Tune `cfg.train.auto_tune_modes` on val, score them on test, write outputs, embed
    the tuned values in `checkpoint` and (optionally) log everything to an MLflow run.
    `cfg` is not modified. Returns the stored tuned dict."""
    cfg = copy.deepcopy(cfg)
    modes = list(dict.fromkeys(cfg.train.auto_tune_modes))
    metric = cfg.train.auto_tune_metric
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"Auto-tuning thresholds on val (maximize {metric}) for modes: {', '.join(modes)}")
    # Load with a throwaway cfg copy so any values already stored in the checkpoint
    # don't replace the config's own threshold used for the fixed-untuned reference.
    model, device = load_predictor(str(checkpoint), copy.deepcopy(cfg))
    try:
        tuned = tune_modes(cfg, model, device, modes, metric=metric)
        print("Scoring tuned thresholds on test...")
        frames, test_stats = evaluate_modes(cfg, model, device, tuned["modes"])
        overlay_files = render_overlays(cfg, model, device, tuned["modes"], frames,
                                        out_dir / "overlays", cfg.train.auto_tune_overlays)
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    tuned = {
        "version": 1,
        "split": "val",
        "metric": metric,
        **tuned,
        "val_best_mode": max(modes, key=lambda m: tuned["val"][m][metric]),
        "test": test_stats,
        "config_threshold": float(cfg.train.threshold),
    }

    files = []
    json_path = out_dir / "tuned_thresholds.json"
    json_path.write_text(json.dumps(tuned, indent=2), encoding="utf-8")
    files.append(json_path)
    for mode, df in frames.items():
        path = out_dir / f"test_metrics_{mode}.csv"
        df.to_csv(path, index=False)
        files.append(path)

    embed_in_checkpoint(checkpoint, tuned)
    if client is not None and run_id is not None:
        _log_to_mlflow(client, run_id, tuned, files)
        if overlay_files:
            client.log_artifacts(run_id, str(out_dir / "overlays"), artifact_path="threshold_tuning/overlays")

    _print_summary(tuned, metric)
    return tuned


def _print_summary(tuned: dict, metric: str) -> None:
    print("-" * 80)
    print(f"{'mode':14s} {'params':34s} {'val ' + metric:>9s} {'test dice':>9s} "
          f"{'test prec':>9s} {'test rec':>9s}")
    rows = [(REFERENCE_MODE, f"threshold={tuned['config_threshold']:.3f} (untuned)")]
    rows += [(m, ", ".join(f"{k}={v:.3f}" for k, v in p.items() if isinstance(v, float)))
             for m, p in tuned["modes"].items()]
    for mode, desc in rows:
        val = tuned["val"].get(mode, {}).get(metric)
        t = tuned["test"][mode]
        val_s = f"{val:9.4f}" if val is not None else f"{'-':>9s}"
        print(f"{mode:14s} {desc:34s} {val_s} {t['dice']:9.4f} {t['precision']:9.4f} "
              f"{t['recall']:9.4f}")
    print(f"Best mode on val: {tuned['val_best_mode']}  (stored in checkpoint; "
          "load_predictor applies all tuned values)")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="Tune thresholds on val for an existing checkpoint, score on test, "
        "and store the tuned values in the checkpoint."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out-dir", default=None,
                        help="Where to write tuned_thresholds.json and per-mode test CSVs "
                        "(default: the checkpoint's folder).")
    parser.add_argument("--run-id", default=None,
                        help="MLflow run id to log the results into (optional).")
    parser.add_argument("--modes", nargs="+", default=None,
                        choices=["fixed", "hysteresis", "ridge"],
                        help="Override train.auto_tune_modes.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.modes:
        cfg.train.auto_tune_modes = args.modes
    client = None
    if args.run_id:
        import mlflow
        from mlflow.tracking import MlflowClient

        mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
        client = MlflowClient()
    ckpt = Path(args.checkpoint)
    auto_tune_checkpoint(cfg, ckpt, args.out_dir or ckpt.parent, client=client, run_id=args.run_id)


if __name__ == "__main__":
    main()
