# fiberseg/tools/export_torchscript.py
"""Export a trained Lightning checkpoint to a standalone TorchScript model package.

By default, the exported `model_config.yaml`'s `inference.threshold` is a straight
passthrough of the training config's `train.threshold` - NOT re-optimized. Pass
`--tune-threshold` to sweep it on `--tune-split` first (via `tools.tune_threshold.
find_best_threshold`, same mechanism as `predict_all.py --tune-threshold`) and export
that value instead; a `threshold_pr_curve.png` is written alongside the model, and the
`threshold_tuning` section of model_config.yaml records whether tuning ran and the
stats at the chosen threshold.

Validation-tuned thresholds embedded in the checkpoint (see `tuned_thresholds`) are
applied first; `--thresholds-json` then overrides them with a `tuned_thresholds*.json`
file (e.g. the fibre-F1-tuned `tuned_thresholds_fibre_f1.json` that sits next to a
checkpoint). model_config.yaml records the full decision rule (`threshold_mode`, fixed
threshold, hysteresis low/high/flood guard), the inference options (tile blending,
reflect padding, TTA) and both preprocessing steps (per-image percentile normalisation,
then per-channel standardisation), so the exported package can be run without this repo
by the self-contained `run_exported_model.py`, which is copied into the output folder.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import torch
import yaml

from ..config import load_config, to_dict
from ..dataset import _IMAGENET_MEAN_1, _IMAGENET_MEAN_3, _IMAGENET_STD_1, _IMAGENET_STD_3, _hw
from ..lit_module import FiberSegmentationLitModule
from ..tuned_thresholds import apply_tuned
from .tune_threshold import find_best_threshold, plot_pr_curve


def _channel_norm_spec(cfg, image_channels: int) -> dict[str, Any]:
    """The per-channel standardisation `dataset._apply_channel_norm` applies to every tile."""
    mode = cfg.data.image_normalization
    if mode == "minmax":
        return {"mode": "minmax", "mean": None, "std": None}
    if mode == "imagenet":
        if image_channels == 3:
            mean, std = _IMAGENET_MEAN_3.tolist(), _IMAGENET_STD_3.tolist()
        else:
            mean, std = [float(_IMAGENET_MEAN_1)], [float(_IMAGENET_STD_1)]
        return {"mode": "imagenet", "mean": [round(v, 6) for v in mean],
                "std": [round(v, 6) for v in std]}
    if mode == "dataset":
        return {"mode": "dataset", "mean": list(cfg.data.norm_mean), "std": list(cfg.data.norm_std)}
    raise ValueError(f"Unsupported data.image_normalization={mode!r}")


def _make_export_config(
    cfg,
    *,
    model_name: str,
    checkpoint_path: str,
    tune_threshold: bool = False,
    tune_split: str | None = None,
    tune_metric: str | None = None,
    tune_steps: int | None = None,
    tune_stats: dict[str, float] | None = None,
    thresholds_source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    patch_h, patch_w = _hw(cfg.data.patch_size)
    stride_h, stride_w = _hw(cfg.data.stride or cfg.data.patch_size)

    image_channels = int(getattr(cfg.data, "image_channels", cfg.model.in_channels))
    channel_norm = _channel_norm_spec(cfg, image_channels)
    inf = cfg.inference
    max_growth = inf.hysteresis_max_growth

    return {
        "format": "torchscript",
        "format_version": 1,
        "model_name": model_name,
        "checkpoint_source": str(checkpoint_path),
        "model": {
            "architecture": cfg.model.architecture,
            "encoder_name": cfg.model.encoder_name,
            "encoder_weights": cfg.model.encoder_weights,
            "in_channels": cfg.model.in_channels,
            "classes": cfg.model.classes,
        },
        "inference": {
            "patch_size": [patch_h, patch_w],
            "stride": [stride_h, stride_w],
            # Decision rule (see predict_tiles.binarize_prob). "fixed": prob > threshold.
            # "hysteresis": keep connected regions of prob > hysteresis_low that contain a
            # pixel > hysteresis_high; with hysteresis_max_growth set, a region larger than
            # that many times its seed pixels is re-thresholded locally (flood guard, see
            # tools.fiber_gap_repair.flood_guarded_hysteresis).
            "threshold_mode": inf.threshold_mode,
            "threshold": float(cfg.train.threshold),
            "hysteresis_low": float(inf.hysteresis_low),
            "hysteresis_high": float(inf.hysteresis_high),
            "hysteresis_max_growth": None if max_growth is None else float(max_growth),
            "thresholds_source": thresholds_source,
            # Tiled inference (see predict_tiles.predict_prob).
            "tile_blend": inf.tile_blend,
            "reflect_pad": bool(inf.reflect_pad),
            "tta": bool(inf.tta),
            "image_channels": image_channels,
            "input_channels": image_channels,
            "input_range": [0.0, 1.0],
            "input_shape": "NCHW",
            "output": "logits",
            "apply_sigmoid": True,
            "mask_foreground_value": 255,
        },
        "normalization": {
            "kind": "percentile_per_image",
            "percentiles": [1.0, 99.5],
            "channel_norm": channel_norm,
            "description": (
                "Match training preprocessing. For the full source image (before "
                "tiling): convert to float32, replace NaN/inf, normalize using the "
                "1.0 and 99.5 percentiles, then clip to [0, 1]. Tiles must be cropped "
                "from this already-normalized image, not normalized individually. "
                "Each tile is then replicated to image_channels channels and, per "
                "channel, standardised as (x - channel_norm.mean) / channel_norm.std "
                "(skipped when channel_norm.mode is minmax)."
            ),
        },
        "threshold_tuning": {
            "tuned": bool(tune_threshold),
            "split": tune_split if tune_threshold else None,
            "metric": tune_metric if tune_threshold else None,
            "steps": tune_steps if tune_threshold else None,
            "stats_at_best": tune_stats if tune_threshold else None,
        },
        "training_config_snapshot": to_dict(cfg),
    }


def export_torchscript(
    *,
    config_path: str | Path,
    checkpoint_path: str | Path,
    out_dir: str | Path,
    model_name: str,
    device_name: str = "cpu",
    verify: bool = True,
    tune_threshold: bool = False,
    tune_split: str = "val",
    tune_metric: str = "dice",
    tune_steps: int = 99,
    thresholds_json: str | Path | None = None,
    fold: int | None = None,
) -> None:
    config_path = Path(config_path)
    checkpoint_path = Path(checkpoint_path)
    out_dir = Path(out_dir)

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = out_dir / "model.pt"
    config_out_path = out_dir / "model_config.yaml"

    cfg = load_config(config_path)
    if fold is not None:
        # A k-fold config sweeps data.fold; record the fold this checkpoint was trained on.
        cfg.data.fold = int(fold)
        cfg.sweep = {}
    device = torch.device(device_name)

    lit_model = FiberSegmentationLitModule.load_from_checkpoint(
        str(checkpoint_path),
        model_cfg=cfg.model,
        train_cfg=cfg.train,
        map_location=device,
    )
    applied = apply_tuned(cfg, lit_model.tuned_thresholds)
    thresholds_source: dict[str, Any] = {"source": "config"}
    if applied:
        print("Using validation-tuned thresholds from checkpoint: " + "; ".join(applied))
        tuned = lit_model.tuned_thresholds
        thresholds_source = {"source": "checkpoint", "metric": tuned.get("metric"),
                             "split": tuned.get("split")}
    if thresholds_json is not None:
        with open(thresholds_json, encoding="utf-8") as f:
            tuned = json.load(f)
        applied = apply_tuned(cfg, tuned)
        if not applied:
            raise ValueError(f"No tuned modes found in {thresholds_json}")
        print(f"Using thresholds from {thresholds_json}: " + "; ".join(applied))
        thresholds_source = {"source": Path(thresholds_json).name, "metric": tuned.get("metric"),
                             "split": tuned.get("split")}

    lit_model.eval()
    lit_model.to(device)

    tune_stats = None
    if tune_threshold:
        best_threshold, tune_stats, tune_thresholds, tune_metrics = find_best_threshold(
            cfg, lit_model, device,
            split=tune_split, metric=tune_metric, steps=tune_steps,
        )
        print(
            f"Tuned train.threshold on the {tune_split} split: {best_threshold:.3f} "
            f"({tune_metric}={tune_stats[tune_metric]:.4f})."
        )
        cfg.train.threshold = best_threshold

        pr_curve_path = out_dir / "threshold_pr_curve.png"
        pr_auc = plot_pr_curve(
            tune_thresholds, tune_metrics, best_threshold, pr_curve_path,
            title=f"Precision-recall curve, split={tune_split!r}",
        )
        print(f"Wrote precision-recall curve (AUC-PR={pr_auc:.4f}) to {pr_curve_path}")

    model = lit_model.model
    model.eval()
    model.to(device)

    patch_h, patch_w = _hw(cfg.data.patch_size)
    example = torch.zeros(
        1,
        int(cfg.model.in_channels),
        patch_h,
        patch_w,
        dtype=torch.float32,
        device=device,
    )

    with torch.no_grad():
        traced = torch.jit.trace(model, example, strict=False)

    traced.save(str(model_path))

    export_config = _make_export_config(
        cfg,
        model_name=model_name,
        checkpoint_path=str(checkpoint_path),
        tune_threshold=tune_threshold,
        tune_split=tune_split,
        tune_metric=tune_metric,
        tune_steps=tune_steps,
        tune_stats=tune_stats,
        thresholds_source=thresholds_source,
    )

    with open(config_out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(export_config, f, sort_keys=False)

    # The images this model was trained/validated/tested on, if the run recorded them.
    split_files = checkpoint_path.parent / "split_files.json"
    if split_files.exists():
        shutil.copy2(split_files, out_dir / "split_files.json")
    # Standalone runner (no fiberseg imports), so the folder works without this repo.
    runner = Path(__file__).with_name("run_exported_model.py")
    shutil.copy2(runner, out_dir / runner.name)

    if verify:
        loaded = torch.jit.load(str(model_path), map_location=device)
        loaded.eval()

        # Random input (zeros would hide most errors) and a batch of 2, since tiled
        # inference feeds batches while the trace used a batch of 1.
        gen = torch.Generator().manual_seed(0)
        check = torch.randn(2, *example.shape[1:], generator=gen).to(device)
        with torch.no_grad():
            original_out = model(check)
            exported_out = loaded(check)

        max_abs_diff = float((original_out - exported_out).abs().max().cpu())
        print(f"Verification max abs diff: {max_abs_diff:.8f}")

        if max_abs_diff > 1e-2:
            raise RuntimeError(
                f"Export verification failed. Difference was too large: {max_abs_diff}"
            )

    print("Export complete.")
    print(f"Model:  {model_path.resolve()}")
    print(f"Config: {config_out_path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Export a trained Lightning checkpoint to a standalone TorchScript model package."
        )
    )
    parser.add_argument("--config", required=True, help="Training YAML config used for the model.")
    parser.add_argument("--checkpoint", required=True, help="Path to the trained .ckpt checkpoint.")
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Output folder for model.pt and model_config.yaml.",
    )
    parser.add_argument(
        "--model-name",
        default="fiber_unet",
        help="Human-readable exported model name.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device used during export. CPU is safest for deployment exports.",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip loading the exported model and comparing outputs.",
    )
    parser.add_argument(
        "--tune-threshold",
        action="store_true",
        help="Re-tune train.threshold on --tune-split before exporting, so the exported "
        "model_config.yaml records the tuned value instead of the training config's as-is "
        "train.threshold.",
    )
    parser.add_argument(
        "--tune-split",
        default="val",
        choices=["train", "val", "test"],
        help="Split to tune train.threshold on when --tune-threshold is set (default: val; "
        "never tune on test for reporting).",
    )
    parser.add_argument(
        "--tune-metric",
        default="dice",
        choices=["dice", "iou", "f2", "tversky"],
        help="Metric to maximize when --tune-threshold is set (default: dice).",
    )
    parser.add_argument(
        "--tune-steps",
        type=int,
        default=99,
        help="Thresholds tried in (0,1) when --tune-threshold is set (default: 99).",
    )

    parser.add_argument(
        "--thresholds-json",
        default=None,
        help="tuned_thresholds*.json whose modes override the thresholds embedded in the "
        "checkpoint (e.g. tuned_thresholds_fibre_f1.json).",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="For a k-fold config: the fold this checkpoint was trained for (sets data.fold "
        "and drops the sweep section in the recorded config).",
    )

    args = parser.parse_args()

    export_torchscript(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        out_dir=args.out_dir,
        model_name=args.model_name,
        device_name=args.device,
        verify=not args.no_verify,
        tune_threshold=args.tune_threshold,
        tune_split=args.tune_split,
        tune_metric=args.tune_metric,
        tune_steps=args.tune_steps,
        thresholds_json=args.thresholds_json,
        fold=args.fold,
    )


if __name__ == "__main__":
    main()