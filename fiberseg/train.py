# train.py
from __future__ import annotations

import argparse
import copy
import itertools
import json
import logging
import os
import re
import subprocess
import tempfile
import traceback
from datetime import datetime
from pathlib import Path

import lightning.pytorch as pl
import mlflow
import torch
import yaml
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
    StochasticWeightAveraging,
)
from lightning.pytorch.loggers import MLFlowLogger

from .callbacks import (
    BestModelPredictionImageLogger,
    HardNegativeMiningCallback,
    PeriodicPredictionImageLogger,
)
from .config import AppConfig, TrainConfig, load_config, to_dict
from .dataset import FiberDataModule, split_filenames
from .lit_module import FiberSegmentationLitModule
from .tools.auto_tune import auto_tune_checkpoint
from .tools.export_torchscript import export_torchscript
from .tuned_thresholds import apply_tuned

def _set_nested(obj: object, dotted_key: str, value: object) -> None:
    parts = dotted_key.split(".")
    cur = obj
    for part in parts[:-1]:
        if hasattr(cur, part):
            cur = getattr(cur, part)
        elif isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            raise AttributeError(f"Could not set nested value for {dotted_key}")
    setattr(cur, parts[-1], value)


def _format_value(value: object) -> str:
    if isinstance(value, (list, tuple)):
        return json.dumps(list(value))
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True)
    return str(value)


def _iter_sweep_combinations(cfg: AppConfig) -> list[tuple[dict[str, object], list[str]]]:
    if not getattr(cfg, "sweep", None):
        return []

    keys = list(cfg.sweep.keys())
    values = [cfg.sweep[k] for k in keys]
    combos: list[tuple[dict[str, object], list[str]]] = []
    for combo in itertools.product(*values):
        combo_map = {key: value for key, value in zip(keys, combo)}
        suffix_parts = [f"{key.split('.')[-1]}={_format_value(value)}" for key, value in combo_map.items()]
        combos.append((combo_map, suffix_parts))
    return combos


def _expand_sweep_configs(cfg: AppConfig) -> list[AppConfig]:
    if not getattr(cfg, "sweep", None):
        return [cfg]

    expanded: list[AppConfig] = []
    base_name = cfg.mlflow.run_name
    for combo_map, suffix_parts in _iter_sweep_combinations(cfg):
        new_cfg = copy.deepcopy(cfg)
        for key, value in combo_map.items():
            _set_nested(new_cfg, key, value)
        new_cfg.mlflow.run_name = " | ".join(([base_name] if base_name else []) + suffix_parts)
        expanded.append(new_cfg)
    return expanded


_INVALID_PATH_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _sanitize_for_path(name: str) -> str:
    cleaned = _INVALID_PATH_CHARS.sub("_", name)
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._ ")
    return cleaned or "run"


def _print_sweep_summary(cfg: AppConfig) -> None:
    combos = _iter_sweep_combinations(cfg)
    if not combos:
        return

    total_runs = len(combos)
    keys = list(cfg.sweep.keys())

    print("=" * 80)
    print(f"Sweep configuration detected: {total_runs} combinations")
    print("Sweep grid:")
    for run_idx, (_, suffix_parts) in enumerate(combos, start=1):
        print(f"  {run_idx:03d}/{total_runs}: {', '.join(suffix_parts)}")
    print("=" * 80)


def _silence_torch_flop_counter_warnings() -> None:
    for logger_name in (
        "torch.utils.flop_counter",
        "torch._dynamo",
        "torch._inductor",
        "triton",
    ):
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.ERROR)
        logger.propagate = False
        logger.disabled = True


_silence_torch_flop_counter_warnings()


def resolve_trainer_settings(
    cfg: AppConfig | TrainConfig | object,
    *,
    cuda_available: bool | None = None,
):
    if cuda_available is None:
        cuda_available = torch.cuda.is_available()

    train_cfg = cfg.train if hasattr(cfg, "train") else cfg

    accelerator = getattr(train_cfg, "accelerator", "auto")
    devices = getattr(train_cfg, "devices", "auto")
    precision = getattr(train_cfg, "precision", "32-true")

    if accelerator == "auto":
        accelerator = "gpu" if cuda_available else "cpu"
    elif accelerator == "gpu" and not cuda_available:
        raise RuntimeError("CUDA was requested but is not available on this machine.")

    # NOTE: "32-true" (the TrainConfig default) is silently promoted to fp16 AMP on GPU,
    # so a config saying "32-true" does NOT train in fp32. Set "bf16-mixed" explicitly on
    # Ampere+ GPUs: same speed as fp16, but no loss scaling and no fp16 overflow risk.
    if accelerator == "gpu" and precision == "32-true":
        precision = "16-mixed"

    return accelerator, devices, precision


def _training_seed(cfg: AppConfig) -> int:
    """train.seed if set, else data.seed (see TrainConfig.seed)."""
    return cfg.train.seed if cfg.train.seed is not None else cfg.data.seed


def run_training(cfg: AppConfig):
    if getattr(cfg, "sweep", None):
        _print_sweep_summary(cfg)

    configs_to_run = _expand_sweep_configs(cfg)
    if len(configs_to_run) > 1:
        print(f"Expanding sweep into {len(configs_to_run)} training runs")

    for idx, run_cfg in enumerate(configs_to_run, start=1):
        if len(configs_to_run) > 1:
            print(f"\n=== Running sweep combination {idx}/{len(configs_to_run)} ===")
        _run_single_training(run_cfg)


def _log_filtered_tile_stats(cfg: AppConfig, datamodule: FiberDataModule, logger: MLFlowLogger | None) -> None:
    filtered_count = datamodule.filtered_tiles_count
    total_candidates = len(datamodule.train_ds.tiles) + filtered_count
    fraction = datamodule.filtered_tiles_fraction if total_candidates else 0.0

    print(
        "Filtered tiles: "
        f"{filtered_count} / {total_candidates} ({fraction:.2%})"
    )

    try:
        mlflow_cfg = getattr(cfg, "mlflow", None)
        tracking_uri = getattr(mlflow_cfg, "tracking_uri", None)
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)

        metrics = {
            "filtered_tiles_count": float(filtered_count),
            "filtered_tiles_fraction": float(fraction),
        }
        if logger is not None:
            logger.log_metrics(metrics=metrics, step=0)
        else:
            with mlflow.start_run():
                mlflow.log_metrics(metrics)
    except Exception:
        pass


def _save_split_files(cfg: AppConfig, checkpoint_dir: Path, logger: MLFlowLogger) -> None:
    """Write train/validation/test image filenames to checkpoint_dir and log them to MLflow."""
    result = split_filenames(cfg.data)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / "split_files.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(
        "Data split: "
        f"train={len(result['Train'])}, validation={len(result['validation'])}, "
        f"test={len(result['Test'])} files"
    )

    try:
        logger.experiment.log_artifact(
            run_id=logger.run_id,
            local_path=str(path),
            artifact_path="data_split",
        )
    except Exception:
        pass


def _git_sha() -> str:
    """Short git SHA of the working tree, for run provenance.

    Prefers an explicit GIT_COMMIT (set by CI), else asks git directly. Reports
    "<sha>-dirty" when the tree has uncommitted changes, since a bare SHA would
    otherwise imply the run is reproducible from that commit when it is not.
    """
    env_sha = os.environ.get("GIT_COMMIT")
    if env_sha:
        return env_sha
    try:
        root = Path(__file__).resolve().parent.parent
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root, capture_output=True, text=True, timeout=10,
        )
        if sha.returncode != 0:
            return "unknown"
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root, capture_output=True, text=True, timeout=10,
        )
        suffix = "-dirty" if dirty.returncode == 0 and dirty.stdout.strip() else ""
        return sha.stdout.strip() + suffix
    except Exception:
        return "unknown"


def _log_run_provenance(cfg: AppConfig, logger: MLFlowLogger | None) -> None:
    """Record environment/code provenance and the resolved config on the TRAINING run.

    Must go through `logger.experiment` / `logger.run_id` (the same way
    `_save_split_files` does), NOT the bare `mlflow.log_param` / `mlflow.log_artifact`
    fluent API. MLFlowLogger drives its run through the client and never sets the
    fluent global state, so a fluent call here has no active run and no experiment
    set - MLflow then silently spawns a fresh run in the "Default" experiment and
    puts these there, orphaned from the metrics. That is exactly what used to
    happen: every training run left a stray Default-experiment run behind holding
    this config artifact.
    """
    if logger is None:
        return
    try:
        client = logger.experiment
        run_id = logger.run_id
        client.log_param(run_id, "python_env", os.environ.get("CONDA_DEFAULT_ENV", "unknown"))
        client.log_param(run_id, "python_executable", os.environ.get("CONDA_PREFIX", "unknown"))
        client.log_param(run_id, "git_sha", _git_sha())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "resolved_config.yaml"
            with open(path, "w", encoding="utf-8") as f:
                yaml.safe_dump(to_dict(cfg), f, sort_keys=False)
            client.log_artifact(run_id, str(path), artifact_path="config")
    except Exception as exc:
        # Deliberately noisy: swallowing this silently is what hid the stray-run
        # bug for the life of the repo.
        print(f"Warning: could not log run provenance to MLflow: {exc}")


def _run_single_training(cfg: AppConfig):
    # Seeded per run (not once before the sweep loop) so every sweep combination starts
    # from its own seed - required for a train.seed sweep to mean anything.
    pl.seed_everything(_training_seed(cfg), workers=True)

    if cfg.train.matmul_precision:
        torch.set_float32_matmul_precision(cfg.train.matmul_precision)

    # Tile shapes are constant per run (always padded to patch_size), so cuDNN
    # can safely autotune and cache the fastest conv algorithm for that shape.
    torch.backends.cudnn.benchmark = True

    run_name = cfg.mlflow.run_name or (
        f"{cfg.model.architecture}-{cfg.model.encoder_name}-"
        f"p{cfg.data.patch_size}-lr{cfg.train.learning_rate}"
    )

    print("=" * 80)
    print("Starting training run")
    print(f"Run name: {run_name}")

    if getattr(cfg, "sweep", None):
        print("Current selection:")
        for key in cfg.sweep:
            value = None
            parts = key.split(".")
            current = cfg
            for part in parts:
                if hasattr(current, part):
                    current = getattr(current, part)
                    continue
                if isinstance(current, dict) and part in current:
                    current = current[part]
                    continue
                current = None
                break
            if current is not None:
                print(f"  - {key} = {_format_value(current)}")
    else:
        print(
            "Config summary: "
            f"patch_size={cfg.data.patch_size}, stride={cfg.data.stride}, "
            f"lr={cfg.train.learning_rate}, encoder={cfg.model.encoder_name}, "
            f"loss={cfg.train.loss.name}, batch_size={cfg.data.batch_size}"
        )
    print("=" * 80)

    resume_ckpt = cfg.train.resume_from_checkpoint or None
    if resume_ckpt and not Path(resume_ckpt).is_file():
        raise FileNotFoundError(f"train.resume_from_checkpoint not found: {resume_ckpt}")

    logger = MLFlowLogger(
        experiment_name=cfg.mlflow.experiment_name,
        run_name=run_name,
        tracking_uri=cfg.mlflow.tracking_uri,
        tags={
            **cfg.mlflow.tags,
            "seed": str(_training_seed(cfg)),
            **({"fold": str(cfg.data.fold)} if cfg.data.n_folds else {}),
        },
    )

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    checkpoint_dir = (
        Path("checkpoints")
        / _sanitize_for_path(cfg.mlflow.experiment_name)
        / f"{_sanitize_for_path(run_name)}_{timestamp}"
    )
    print(f"Checkpoint dir: {checkpoint_dir}")
    if resume_ckpt:
        print(f"Resuming from checkpoint: {resume_ckpt}")
    logger.log_hyperparams({"checkpoint_dir": str(checkpoint_dir), "resumed_from": resume_ckpt or ""})
    # The LightningModule only sees model/train (see lit_module.save_hyperparameters),
    # so without this the data and inference sections never reach MLflow at all -
    # meaning two runs that differ only in tile_sampling / negative_ratio look
    # identical in the params table and cannot be told apart after the fact.
    logger.log_hyperparams({"data": to_dict(cfg.data), "inference": to_dict(cfg.inference)})
    _save_split_files(cfg, checkpoint_dir, logger)

    if cfg.data.image_normalization == "dataset":
        if cfg.data.norm_mean is None or cfg.data.norm_std is None:
            raise ValueError(
                "image_normalization: 'dataset' requires data.norm_mean/norm_std. "
                "Compute them first:\n"
                f"  python -m fiberseg.tools.compute_dataset_stats --config <cfg> --write"
            )
        if cfg.model.encoder_weights is not None:
            print(
                "Warning: image_normalization: 'dataset' is intended for from-scratch "
                f"training, but encoder_weights={cfg.model.encoder_weights!r} is set. "
                "For a pretrained encoder, 'imagenet' usually matches its expected input better."
            )

    datamodule = FiberDataModule(cfg.data, cfg.augmentations)
    datamodule.setup("fit")
    _log_filtered_tile_stats(cfg, datamodule, logger)
    model = FiberSegmentationLitModule(cfg.model, cfg.train)

    # The LightningModule logs each metric under both "val/x" and "val_x"; the
    # filename template must use the underscore form since "/" is not a valid
    # format key. Derive it from the configured monitor so both always agree.
    monitor_metric = cfg.train.monitor_metric
    monitor_mode = cfg.train.monitor_mode
    monitor_filename_key = monitor_metric.replace("/", "_")

    best_checkpoint_callback = ModelCheckpoint(
        dirpath=str(checkpoint_dir),
        monitor=monitor_metric,
        mode=monitor_mode,
        filename="best-{epoch:03d}-{" + monitor_filename_key + ":.4f}",
        save_top_k=1,
        auto_insert_metric_name=False,
    )
    callbacks = [
        best_checkpoint_callback,
        ModelCheckpoint(dirpath=str(checkpoint_dir), filename="last", save_last=True),
        LearningRateMonitor(logging_interval="epoch"),
    ]

    # Hard-negative mining: only when the datamodule built a WeightedTileSampler.
    # The callback pulls the (possibly re-created) sampler from the datamodule at
    # runtime, so no sampler reference is captured here.
    train_sampler = getattr(datamodule, "train_sampler", None)
    if train_sampler is not None:
        callbacks.append(HardNegativeMiningCallback())
        print(
            f"Tile sampling: weighted (positives={train_sampler.pos.size}, "
            f"negatives/epoch={len(train_sampler) - train_sampler.pos.size} "
            f"of {train_sampler.neg.size}, hard_fraction={cfg.data.hard_negative_fraction})"
        )

    if cfg.logging.log_prediction_images:
        callbacks.append(
            PeriodicPredictionImageLogger(
                max_images=10,
                threshold=cfg.train.threshold,
                artifact_dir=f"{cfg.logging.prediction_artifact_dir}/periodic",
                every_n_epochs=15,
                max_candidate_samples=500,
            )
        )

        callbacks.append(
            BestModelPredictionImageLogger(
                max_images=cfg.logging.prediction_max_images,
                threshold=cfg.train.threshold,
                artifact_dir=f"{cfg.logging.prediction_artifact_dir}/best_model",
                max_candidate_samples=500,
            )
        )

    if cfg.train.max_epochs >= 10:
        callbacks.append(
            EarlyStopping(
                monitor=monitor_metric,
                mode=monitor_mode,
                patience=cfg.train.early_stopping.patience,
                min_delta=cfg.train.early_stopping.min_delta,
            )
        )

    # Stochastic Weight Averaging: cheap tail-of-training weight averaging. Placed
    # after EarlyStopping so both see the same monitored metric; SWA runs one extra
    # epoch at the end to recompute BatchNorm stats on the averaged weights.
    if cfg.train.swa:
        callbacks.append(
            StochasticWeightAveraging(
                swa_lrs=cfg.train.swa_lr,
                swa_epoch_start=0.75,
            )
        )

    accelerator, devices, precision = resolve_trainer_settings(cfg)

    trainer_kwargs = {}
    if cfg.train.limit_train_batches is not None:
        trainer_kwargs["limit_train_batches"] = cfg.train.limit_train_batches
    if cfg.train.limit_val_batches is not None:
        trainer_kwargs["limit_val_batches"] = cfg.train.limit_val_batches

    if cfg.train.profiler:
        print(f"Profiler enabled: {cfg.train.profiler!r} (report printed at the end of this run)")

    trainer = pl.Trainer(
        max_epochs=cfg.train.max_epochs,
        accelerator=accelerator,
        devices=devices,
        precision=precision,
        logger=logger,
        callbacks=callbacks,
        log_every_n_steps=cfg.train.log_every_n_steps,
        val_check_interval=cfg.train.val_check_interval,
        deterministic=cfg.train.deterministic,
        enable_model_summary=True,
        profiler=cfg.train.profiler,
        **trainer_kwargs,
    )

    trainer.fit(model, datamodule=datamodule, ckpt_path=resume_ckpt)
    _log_filtered_tile_stats(cfg, datamodule, logger)

    trainer.test(model, datamodule=datamodule, ckpt_path="best")

    best_ckpt = best_checkpoint_callback.best_model_path
    if cfg.train.auto_tune_threshold and best_ckpt:
        # A tuning failure must not take a finished run (or the rest of a sweep) down
        # with it - the checkpoint is intact and tools.auto_tune can backfill it.
        try:
            tuned = auto_tune_checkpoint(
                cfg, best_ckpt, checkpoint_dir,
                client=logger.experiment, run_id=logger.run_id,
            )
            apply_tuned(cfg, tuned)
        except Exception:
            traceback.print_exc()
            print(
                "Warning: threshold auto-tuning failed; backfill with "
                f"python -m fiberseg.tools.auto_tune --config <cfg> --checkpoint {best_ckpt} "
                f"--run-id {logger.run_id}"
            )

    _log_run_provenance(cfg, logger)

    if cfg.train.model_export_path:
        best_ckpt = best_checkpoint_callback.best_model_path
        if not best_ckpt:
            print("model_export_path is set but no best checkpoint was saved; skipping export.")
        else:
            export_name = _sanitize_for_path(f"{cfg.mlflow.experiment_name}_{run_name}")
            export_dir = Path(cfg.train.model_export_path) / export_name
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    export_config_path = Path(tmp) / "resolved_config.yaml"
                    with open(export_config_path, "w", encoding="utf-8") as f:
                        yaml.safe_dump(to_dict(cfg), f, sort_keys=False)
                    export_torchscript(
                        config_path=export_config_path,
                        checkpoint_path=best_ckpt,
                        out_dir=export_dir,
                        model_name=export_name,
                    )
                print(f"Exported model to: {export_dir.resolve()}")
            except Exception as exc:
                print(f"Model export failed: {exc}")

    return trainer.callback_metrics


def main():
    parser = argparse.ArgumentParser(description="Train binary SEM fiber segmentation model.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument(
        "--resume",
        default=None,
        help="Path to a .ckpt file to resume training from. Overrides train.resume_from_checkpoint.",
    )
    parser.add_argument(
        "--profile",
        default=None,
        choices=["simple", "advanced", "pytorch"],
        help="Attach a Lightning profiler to diagnose bottlenecks. Overrides train.profiler.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.resume:
        cfg.train.resume_from_checkpoint = args.resume
    if args.profile:
        cfg.train.profiler = args.profile
    run_training(cfg)


if __name__ == "__main__":
    main()