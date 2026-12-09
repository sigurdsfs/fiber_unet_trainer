# Fibre segmentation for SEM filter images — project handover

*Status as of 1 December 2026. Written for whoever continues the project.*

This document has two parts. **Part 1** (sections 1–8) is what you need to keep the work going:
what exists, where it is, and how to run another iteration. **Part 2** (the appendix) records
everything that was tried and what came of it, so you do not repeat it.

Other docs in `Documents/`: [CONFIG_GUIDE.md](CONFIG_GUIDE.md) (every config key),
[SCRIPTS.md](SCRIPTS.md) (every script and its arguments),
[REMOTE_TRAINING_WORKFLOW.md](REMOTE_TRAINING_WORKFLOW.md) (SSH/tmux/MLflow details),
[METHODS.md](METHODS.md) (July methods text — **outdated** where it disagrees with this file),
and the draft article in [manuscript/](manuscript/) (`main.pdf`; figures in `manuscript/figures/` as SVG/PDF/PNG).
The repository's [CLAUDE.md](../CLAUDE.md) describes the code architecture.

---

## Part 1 — Running the project

### 1. What the project does

A U-Net-family network marks fibre pixels in large grayscale SEM micrographs of air-filter
samples (asbestos exposure monitoring). Masks are turned into fibre objects, which are counted
and measured, and — via `fiberseg/sem_eds/` — can be targeted with EDS on the Bruker system.
The goal is assisted fibre counting: the model proposes fibres, an analyst confirms.

Where it stands (all numbers out-of-fold over all 505 labelled images, full images, tuned
hysteresis):

| Model | Pixel Dice | Fibre F1 | Fibre precision | Fibre recall | Phantoms / image |
|---|---|---|---|---|---|
| Proxy U-Net ResNet-34, recipe **C + batch Tversky**, thresholds tuned for fibre F1 (**best**) | 0.725 | **0.662** | 0.710 | 0.619 | 2.3 |
| Full-size U-Net++ SE-ResNet-152, same recipe, tuned for fibre F1 | 0.707 | 0.641 | 0.691 | 0.598 | 2.4 |
| Proxy baseline (recipe A), tuned for Dice | 0.693 | 0.649 | 0.616 | 0.687 | 4.0 |

For fibres in the WHO size range (length > 5 µm, width < 3 µm, aspect > 3) the full-size model
finds 76 % with 78 % object precision. Short (< 2 µm) and very thin (< 0.2 µm) fibres are mostly
missed. The bigger network does **not** beat the small one; the main levers have been the
decision rule (hysteresis, tuned for fibre F1), hard-negative sampling, and more/more varied data.

### 2. Where everything is

| What | Where |
|---|---|
| Code | this repo; package `fiberseg/`, entry points `python -m fiberseg.<module>` |
| Images / masks (505 pairs) | `../Current Training Material - fibers only - Preproc/Images` and `.../Masks` (`<stem>_mask.tif`) |
| De-duplicated 246-image subset | `../Current Training Material - fibers only - Preproc/Pruned_2026-10-02/{Images,Masks}`; lists in `notebooks/kept_images_2026-10-02.txt`, `notebooks/pruned_images_2026-10-02.txt` |
| Pixel size per image | `notebooks/pixel_sizes_505_2026-11-05.csv` (`source` = filename or user manifest) |
| Configs | `configs/` — current studies in `configs/proxy/kfold_full_2026-11-05/` and `configs/micronet/unetPlus_C_batchtv_kfold_full_2026-11-05.yaml` |
| Run tracking | MLflow at http://127.0.0.1:5000, store `mlruns/` (6.5 GB) |
| Checkpoints | `checkpoints/<experiment>/<run>/` — `best-*.ckpt`, `tuned_thresholds*.json`, `test_metrics_<rule>.csv` (163 GB total) |
| Analyses and figures | `reports/<study>/` — each folder has its own script(s) at the top |
| Manuscript figures (rebuildable) | `reports/manuscript_figures/` → `Documents/manuscript/figures/` |
| Caches (safe to delete, rebuilt on demand) | `cache/` (224 GB): normalised images and stored probability maps |

The best checkpoints:

- **Best overall:** `checkpoints/proxy-r34-kfold-full-2026-11-05/C+batch-tversky_[all]___fold=<k>_*/best-*.ckpt`
  (one per fold). Its **embedded** thresholds are Dice-tuned; the fibre-F1-tuned values are in
  `tuned_thresholds_fibre_f1.json` next to it and must be copied into `inference:` by hand
  (`threshold_mode: hysteresis`, `hysteresis_low`, `hysteresis_high`).
- **Full size:** `checkpoints/fullsize-kfold-full-2026-11-05/full_C+batch-tversky_[all]___fold=<k>_*/best-*.ckpt`;
  embedded thresholds are fibre-F1-tuned with flood guard, applied automatically.
- These are cross-validation models (each saw 60 % of the images). **No model has yet been
  trained on all 505 images for deployment** — see section 8.
- **TorchScript exports of both** (3 Dec 2026): `exported_models/proxy_unet-resnet34_C-batchtv_505_2026-11-05/fold<k>/`
  and `exported_models/fullsize_unetpp-seresnet152_C-batchtv_505_2026-11-05/fold<k>/`, with the
  fibre-F1-tuned hysteresis written into each `model_config.yaml`. `exported_models/README.md` covers
  per-fold scores and what other software must do to run them. Rebuild with `./export_best_models.sh`.
  The other folders in `exported_models/` are older (May–September) and superseded.

> **Uncommitted work.** Most of the code written after 8 October 2026 (batch Tversky, flood
> guard, fibre-F1 threshold tuning, k-fold configs, several report folders) is not yet committed.
> Run `git status` first and commit before changing anything.

### 3. Set-up (once)

```bash
cd "/work/cfp406/NFA SEM Asbestos/fiber unet trainer"
conda env create -f environment.yaml        # creates "cnn_test"
conda activate cnn_test
# only for encoder_weights: micronet — MUST be --no-deps (it would downgrade smp/timm):
pip install --no-deps "pretrained_microscopy_models @ git+https://github.com/nasa/pretrained-microscopy-models@9b7c4abc1321e81eca7a68d548e5371676fa74fa"
pytest                                       # should pass
./start_mlflow.sh                            # MLflow on 127.0.0.1:5000 in tmux session "mlflow"
```

Always use the dedicated tmux server: `tmux -L fiber ls`. A plain `tmux` puts jobs where
systemd-oomd can kill them (it did, on 2026-09-25). If MLflow is down (after a reboot, for
example), training crashes at start-up — run `./start_mlflow.sh` again.

### 4. Running training

```bash
./run_training.sh configs/proxy/kfold_full_2026-11-05/C_all.yaml          # session "train"
./run_training.sh -n lane2 cfgA.yaml cfgB.yaml                            # second queue
tmux -L fiber attach -t train            # watch (detach: Ctrl-b, then d)
tail -f logs/train_*.log
```

`run_training.sh` validates every config first, then runs `python -m fiberseg.train --config …`
for each one in turn. A `sweep:` section in a config (e.g. `data.fold: [0,1,2,3,4]` or
`train.seed: [1,2,3]`) is expanded into one run per value **by `fiberseg.train` itself**. Do
**not** use `python -m fiberseg.sweep` on such configs: it re-expands the whole grid inside every
run.

Timings on the RTX A5500 (24 GB): proxy (U-Net/ResNet-34, 768-px tiles, batch 8) about 6–8 h per
fold; full size (U-Net++/SE-ResNet-152, batch 6 — batch 8 runs out of memory at 768 px) 1–2 days
per fold. Two proxy runs fit on the GPU at once; a full-size run needs it alone.

After training, every run automatically:
1. tests the best checkpoint (Lightning `test/*` metrics — tile-based, threshold 0.5; ignore these);
2. tunes the decision rules on the **validation** fold (`train.auto_tune_metric`, `auto_tune_modes`,
   `auto_tune_flood_guard`) and scores every rule on full **test** images →
   `test_metrics_<rule>.csv` and MLflow `tuned_test/<rule>/*`. **These are the numbers to report.**
3. embeds the tuned thresholds in the checkpoint, so `predict_tiles`/`predict_all` use them.

Backfill or re-tune an existing checkpoint without retraining:
`python -m fiberseg.tools.auto_tune --config <cfg> --checkpoint <best.ckpt> [--run-id <mlflow id>]`.

### 5. Running a new iteration (the recipe that worked)

1. **State one change.** Copy the current reference config
   (`configs/proxy/kfold_full_2026-11-05/C_batchtv_all_folds012.yaml` / `_folds34.yaml`) and
   change one thing. Mark changed lines with `# CHANGED (control: …)`.
2. **Tag it.** Set `mlflow.experiment_name` (one per study), `run_name`, and `tags: {arm: "<short
   name>", study: "<study>"}`. Keep `data.seed: 42` and `data.n_folds: 5` so folds are identical
   across arms — this is what makes paired comparisons possible.
3. **Screen on the proxy.** Run at least folds 0–2 (148 held-out images on the 246 set; ~300
   on the 505 set). Single-run differences under ~0.02 Dice are noise (seed s.d. was up to 0.04 for
   unstable recipes).
4. **Compare paired.** Write a small script in `reports/<study>/` (copy
   `reports/kfold_full_2026-11-05/compare_batch_tversky.py`): read each run's
   `test_metrics_hysteresis*.csv`, pool counts over images, and bootstrap image-wise paired
   differences. `python -m fiberseg.tools.compare_runs --a … --b …` does the same for `metrics.csv` files.
   Report pixel Dice **and** fibre F1, fibre precision/recall and phantoms per image.
5. **Decide on validation, confirm on test.** Never choose thresholds, post-processing or a winner on
   test images.
6. **Only then go full size** (`configs/micronet/…`), if at all — so far it has not paid off.

Ideas worth testing next are listed in section 8.

### 6. Predicting new images

```bash
# one image
python -m fiberseg.predict_tiles --config <cfg> --checkpoint <best.ckpt> --image img.tif --out mask.tif
# every image/mask pair the config finds, plus metrics.csv (raw and post-processed)
python -m fiberseg.predict_all --config <cfg> --checkpoint <best.ckpt> --out-dir predictions/x
# per-image TP/FP/FN overlays of the worst images
python -m fiberseg.tools.error_overlays --help
# TorchScript export (interactive), or non-interactive:
python export_model.py
python -m fiberseg.tools.export_torchscript --config <cfg> --checkpoint <best.ckpt> --out-dir exported_models/x \
    [--fold k] [--thresholds-json <run>/tuned_thresholds_fibre_f1.json]
# run an exported package (model.pt + model_config.yaml) without the repo
python exported_models/<model>/fold0/run_exported_model.py --images img.tif --out-dir masks/
```

An export folder holds `model.pt`, a `model_config.yaml` with the full preprocessing and decision
rule, `split_files.json`, and the standalone `run_exported_model.py`. This runner reproduces
`predict_tiles` (checked by `tests/test_run_exported_model.py`; if you change inference, change it too).
Any other program that loads `model.pt` must apply the ImageNet channel standardisation and the
hysteresis rule itself. See `exported_models/README.md`.

Inference images must have **the same preprocessing** as training: the config's
`image_normalization` (`imagenet` for all current models) and a pixel size within the training
range (15–52 nm per pixel; `predict_tiles` does not resample). For a standalone script that
draws coloured overlays (pixel-wise or by fibre category) on held-out images, see
`reports/presentation_figures/make_examples.py`.

### 7. Adding labelled data

1. Put `X.tif` in `.../Images` and `X_mask.tif` (fibre > 0) in `.../Masks`. Files ending in `_mask`
   are never treated as inputs.
2. Add the pixel size to a manifest (see `notebooks/pixel_sizes_505_2026-11-05.csv` and
   `fiberseg/tools/pixel_size.py`) unless it is in the file name.
3. Check for **near-duplicates** of existing images (same field of view, different settings).
   50 such images had to be removed in October because they could fall on both sides of a split.
4. Adding images changes the fold assignment. **Results from different image sets are not
   comparable** — re-run the reference recipe on the new set as the control.
5. Splits are by image, not by filter sample. If you can record the sample ID for every image,
   move to sample-level folds; current scores may be optimistic for unseen filters.

### 8. Open problems and suggested next steps

- **Train a deployment model on all 505 images** (recipe C + batch Tversky, proxy size, fixed
  epoch count from the CV runs, thresholds = median of the fold-tuned values), and record it here.
- **Data, not capacity, is the bottleneck.** The train–test gap is ~0.11 Dice for every recipe, and
  a scratch false-positive disappeared only when images with scratches were added. Prioritise
  labelling: wide bundles, short (< 2 µm) and thin (< 0.2 µm) fibres, fibre-like particles, and the
  weakest series (`b`, `A51`, `a`, `A13`, `Stani`; see `Documents/manuscript/figures/Fig6*`).
  `python -m fiberseg.tools.rank_uncertainty` ranks unlabelled images by model uncertainty.
- **Measure label quality**: have two people label the same ~30 images and run
  `python -m fiberseg.tools.annotator_agreement`. This bounds what any model can reach.
- **Sample-level cross-validation** (needs the sample ID per image).
- **Counting rules**: touching or crossing fibres are one object today; WHO/VDI counting of
  bundles and split fibres is not implemented.
- **Confidence-ranked review**: phantom objects have lower mean probability (median 0.63 against
  0.84 for real ones); a review queue sorted by it could make assisted counting efficient.
- **SEM–EDS loop** (`fiberseg/sem_eds/`): bring-up scripts `bringup/step1…step6` and the closed loop
  `run_tiles.py` exist (`--dry-run` works offline). See `Documents/Remote connection to the SEM EDS
  instrument PC.docx`. Status on the instrument: *[to be filled in by the current owner]*.

---

## Part 2 — Appendix: everything that was tested

Unless noted: Dice = pooled pixel Dice on held-out test images with the tuned hysteresis rule;
fibre F1 per the centreline metric (section A.2); differences are paired, with 95 % bootstrap
intervals over images. "n.s." = interval includes zero.

### A.1 Timeline of data sets and studies

| Date (2026) | Data | Study (MLflow experiment) | Runs |
|---|---|---|---|
| 10–15 Jul | 296 | Backbones from scratch (`fiber-sem-simple-sweep`) | 6 |
| 20 Jul | — | Pipeline rewrite: metric fix, MicroNet, Gaussian blending, TTA, losses, sampling | — |
| 21 Jul–2 Aug | 296 | Pre-trained backbones and LR (`fiber-sem-micronet-improved-full`) | 9 |
| Aug–Sep | 296 | Threshold tooling, gap repair, pixel-size standardisation, post-processing tools | — |
| Sep | 296 | Single-factor ablation, 15 arms × 3 seeds (`proxy-r34-scratch-ablation`) | 45 |
| 2 Oct | 296 → 246 | Near-duplicates removed; old runs re-scored on the survivors | — |
| Oct | 246 | 5-fold A/B/C + tuning round of 10 arms (`proxy-r34-kfold-pruned-2026-10-02`) | 45 |
| Oct | 246 | Full-size baseline vs C (`fiber-sem-full-pruned-2026-10-02`) | 2 |
| Oct | 246 | 243-pipeline post-processing study (no training) | — |
| 5 Nov | 246 + 259 = 505 | 5-fold A, C, C + batch Tversky; A and C on the 15–34 nm subset (`proxy-r34-kfold-full-2026-11-05`) | 25 |
| 11–21 Nov | 505 | 5-fold full size, C + batch Tversky (`fullsize-kfold-full-2026-11-05`) | 5 |
| Nov | 505 | Threshold criteria (Dice / Tversky / fibre F1), flood guard, per-fibre analysis (no training) | — |

In total ≈135 training runs and ≈1,440 h of training.

### A.2 Evaluation and metrics

| Item | What was done | Outcome |
|---|---|---|
| Old test metric (before 20 Jul) | Dice averaged per batch of 8 tiles; a batch with no fibre scored 0 even when correct | Only 49 % of test batches contain fibre → ceiling ≈ 0.49. All July scratch-sweep numbers (0.27–0.28) are on this scale. **Fixed**: counts are now accumulated over the epoch. |
| Threshold-free model selection | Early stopping/checkpointing on `val/soft_dice` (probability-weighted counts over the whole validation epoch) | Keeps model selection independent of the not-yet-tuned threshold. Kept. |
| Full-image evaluation | `tuned_test/*` metrics on whole images with blending/TTA, separate from Lightning's tile metrics | The reportable numbers. Kept. |
| Fibre-level (object) metric | Centreline coverage ≥ 50 % within 2 px → found/real; ≥ 10 % → "lies on"; classes match/split/merge/partial/phantom/missed (`evaluate_predictions.object_breakdown`) | Revealed that phantoms and missed short fibres, not splits/merges, dominate errors. Kept; tune and report on it. |
| Tolerance metrics | `tol_precision/recall/f1` (2 px), `cldice` in every `metrics.csv` | Available; not used for decisions. |
| Duplicate removal | 50 near-duplicate images removed (296 → 246) | Old ablation re-scored on the 34 surviving test images: ranks unchanged (Spearman 0.93; largest change 0.025). |
| Seeds | 3 seeds per arm in the ablation | Seed s.d. of test Dice 0.042 for the baseline, 0.002 for recipe 10 — single runs are not enough. |
| k-fold CV | `data.n_folds: 5`, `data.fold` swept; fold k test, k+1 validation | Every image gets one held-out prediction per arm; paired comparisons. Kept. |

### A.3 Decision rules (thresholding)

Final full-size model, 505 images:

| Rule (tuned on validation for) | Dice | Fibre F1 | Phantoms / image |
|---|---|---|---|
| Fixed 0.5 | 0.713 | 0.601 | 5.4 |
| Fixed, tuned for Dice | 0.711 | 0.584 | 7.0 |
| Fixed, tuned for Tversky | 0.705 | 0.547 | 10.0 |
| Fixed, tuned for fibre F1 | 0.704 | 0.605 | 4.0 |
| Hysteresis, tuned for Dice | 0.714 | 0.638 | 1.9 |
| Hysteresis, tuned for Tversky | 0.708 | 0.638 | 3.6 |
| **Hysteresis + flood guard, tuned for fibre F1** (current) | 0.707 | **0.641** | 2.4 |

- Hysteresis vs fixed 0.5: fibre F1 +0.041 (+0.031 to +0.050), phantoms −3.0 per image, Dice unchanged.
- **Ridge filter** (Frangi/Sato) as a threshold mode: Dice 0.28–0.37 in the ablation — abandoned.
- **Flood guard**: stops a large region of middling probability touching one confident seed from
  flooding the mask. Chosen per fold on validation (often 10× or 20×). Negligible effect on pooled
  scores (recipe C: Dice +0.002, fibre F1 −0.002, 4 % fewer false-positive pixels); it is a safeguard
  against rare floods. Kept.
- Fixed-threshold optimum for fibre F1 often hit the top of the old grid (0.95) → grid extended to 0.995.

### A.4 Training recipe — single-factor ablation (296 images, 3 seeds, 45 test images)

U-Net/ResNet-34 (ImageNet), baseline = 512-px tiles, static sampling (keep 25 % of empty tiles),
BCE + focal Tversky (α 0.4, β 0.7, γ 0.75) + clDice 0.25, plateau LR, ≤ 80 epochs.

| Arm | Change | Δ Dice vs 00 (95 % CI) | Verdict |
|---|---|---|---|
| 01 | Balanced Tversky (α = β) | +0.013 (−0.025, 0.053) | n.s. |
| 02 | Resample all images to 50 nm/px | +0.019 (−0.037, 0.080) | n.s. |
| 03 | clDice removed | +0.032 (−0.005, 0.078) | borderline; kept (simpler) |
| 04 | **Hard-negative sampling** | **+0.040 (0.012, 0.076)** | kept |
| 05 | Keep all empty tiles | +0.004 (−0.030, 0.043) | n.s. |
| 06 | 768-px tiles | +0.028 (−0.001, 0.064) | borderline; kept |
| 07 | 04 + 06 | +0.040 (0.001, 0.089) | |
| 08 | 04 + 03 | +0.041 (0.013, 0.077) | |
| 09 | 06 + 03 | +0.043 (0.010, 0.082) | |
| **10** | **04 + 06 + 03 = recipe C** | **+0.056 (0.019, 0.104)** | **adopted** |
| 11 | 10 + 50 nm resampling | +0.038 (−0.017, 0.099) | worse than 10 |
| 12 | 10 + cosine LR, 60 epochs | +0.059 (0.023, 0.107) | ≈ 10 |
| 13 | 04 + 1024-px + 03 + cosine | +0.054 (0.019, 0.101) | ≈ 10 |
| 14 | 04 + 1024-px + 03 | +0.054 (0.020, 0.098) | ≈ 10 |

Hard-negative sampler settings: every positive tile (≥ 0.1 % fibre) + negatives at ratio 1 → 2
over 10 epochs; after 8 warm-up epochs half the negatives are drawn by their recent training loss.

### A.5 Tuning round on the de-duplicated set (246 images, 5-fold, folds 0–2, vs recipe C)

| Arm | Change | Δ fibre F1 (95 % CI) | Verdict |
|---|---|---|---|
| A | Baseline | −0.019 (−0.037, −0.003) | worse |
| B | Hard negatives only (no 768 px, clDice on) | −0.032 (−0.049, −0.015) | worse |
| D1 | BCE + Dice loss | −0.015 (−0.030, −0.001) | worse |
| D2 | Tversky weighted further to recall | −0.016 (−0.030, −0.004) | worse |
| D3 | + focal BCE term | −0.017 (−0.031, −0.003) | worse, more phantoms |
| E1 | LR 1e-4 | −0.009 (−0.022, 0.003) | n.s. |
| E2 | LR 5e-4 | −0.028 (−0.043, −0.013) | worse |
| E3 | Encoder LR ratio 0.3 (vs 0.1) | −0.008 (n.s.); but pooled Dice −0.25 (pixel precision 0.35: flooded masks) | unstable |
| F1 | Early-stopping patience 25 | −0.005 (−0.019, 0.010) | n.s., slower |
| F2 | Select checkpoint on validation loss | −0.009 (−0.023, 0.005) | n.s. |
| G1 | DeepLabV3+, output stride 16 | −0.029 (−0.043, −0.013) | worse |
| G2 | DeepLabV3+, output stride 8 | −0.011 (−0.025, 0.004) | n.s., slower |

Nothing beat recipe C.

### A.6 505-image comparisons (5-fold, all images held out once)

| Comparison | Result |
|---|---|
| C vs A (Dice-tuned) | Dice +0.025 (0.009, 0.045); fibre F1 +0.007 (n.s.); phantoms −0.9 / image |
| **C + batch Tversky vs C** | phantoms −1.5 / image (−1.8, −1.3); fibre precision +0.106; recall −0.082; fibre F1 unchanged. Biggest effect on 37–52 nm images (−4.3 phantoms / image). Kept (fewer false alarms) |
| Thresholds tuned for fibre F1 instead of Dice | C: F1 0.657 → 0.661; C + batch: 0.655 → 0.662 |
| Train only on 15–34 nm images (400) vs all 505, tested on the 400 | baseline Dice +0.042 (−0.005, 0.089), fibre F1 +0.006 — n.s. Not adopted |
| **Full size vs proxy** (C + batch, same folds, both fibre-F1-tuned) | fibre F1 −0.020 (−0.030, −0.010); Dice −0.018 (n.s.); proxy ≥ full size in every fold. At threshold 0.5: Dice equal |
| Original vs added images (final model) | added: higher Dice (0.74 vs 0.69), lower fibre F1 (0.62 vs 0.65); unpaired groups |

### A.7 Architectures and pre-training

| Test | Result |
|---|---|
| From scratch, U-Net vs U-Net++ × ResNet-18/34/50 (July, old metric) | All 0.27–0.28 — no difference |
| MicroNet-pre-trained U-Net++: ResNet-152, SE-ResNeXt-50, DenseNet-121, SE-ResNet-152 (July, old metric, 1 seed) | SE-ResNet-152 0.625, others 0.575–0.590. Basis for the full-size choice; not confirmed later |
| LR 1e-4 … 1e-3 for U-Net++/ResNet-152 (July) | 0.565–0.595, flat |
| U-Net ResNet-34 ImageNet (24 M params) vs U-Net++ SE-ResNet-152 MicroNet (90 M) | Proxy is as good or better (A.6) at ¼ of the training time |
| DeepLabV3+ (A.5) | Not better |
| MicroNet weights install | `pretrained_microscopy_models` pins an old smp; install with `--no-deps`, or snapshot the encoder with `tools/extract_micronet_weights.py` |

### A.8 Inference options

| Option | Result |
|---|---|
| Gaussian tile blending + reflect padding | Default since July; removes tile seams |
| 8× flip/rotate TTA | On for all reported numbers (~8× slower); turn off for quick iterations |
| Batched tile inference | Implemented; speed only |

### A.9 Post-processing and gap repair

| Test | Result |
|---|---|
| 243 pipelines: closing 0–2 px × collinear gap linking 0/15/30 px × min area 0/0.1/0.5 µm² × min elongation 0/3/5 × min mean probability 0/0.6/0.8 (recipe C, 246 set, chosen on validation) | Best on validation: test fibre F1 +0.0002 (n.s.). Min mean probability 0.6 removes 0.28 phantoms / image at no F1 gain. **Not used** (`reports/postprocessing/`) |
| `fiber_gap_repair` (oriented closing + collinear endpoint linking) | Raises recall slightly on fragmented masks at a small Dice cost; splits are rare after hysteresis, so no net gain |
| `postprocess_masks` (closing r1 → remove ≤ 64 px objects → fill ≤ 64 px holes) | Run automatically by `predict_all`; raw and processed masks are both scored (`delta_*` columns). Same operations are inside the 243-pipeline grid above, which found no gain |

### A.10 Data handling

| Test | Result |
|---|---|
| Percentile (1–99.5 %) normalisation, cached as `.npy` | Default; robust to charging pixels |
| `image_normalization: dataset` (own mean/std, `tools/compute_dataset_stats`) | Only for from-scratch encoders; not used now |
| Pixel-size standardisation to 50 nm (`tools/standardize_pixel_size`) | No gain (A.4 arms 02, 11). Note: a model trained on resampled data needs resampled input |
| Static empty-tile filtering (`keep_empty_probability`, `tools/foreground_filter_sweep`) | Superseded by the weighted hard-negative sampler |
| Augmentation (flips, rot90, affine scale 0.75–1.35, brightness/contrast, noise, blur) | Unchanged since July; not ablated |
| Image–mask pair QC (`tools/label_pairs`, `notebooks/check_image_mask_pairs.ipynb`) | Used to rate pairs; ratings in `notebooks/pair_ratings.csv` |

### A.11 External models

| Test | Result |
|---|---|
| Two BAuA TorchScript U-Nets (VGG encoder, 2-class softmax; `Models from BauA/`) on 43 of our images | Qualitative overlays only (`reports/bauA_models/prediction_overlays_our_data/`). They mark 19–36× more area than our labels (median) while covering 83–87 % of labelled fibre pixels — their labelling convention differs. A fair quantitative comparison script exists (`reports/bauA_models/evaluate_bauA.py`, same 5-fold tuning) but its results were not saved |

### A.12 Infrastructure lessons

- systemd-oomd killed tmux jobs on 2026-09-25 → always `tmux -L fiber`, via `run_training.sh` / `start_mlflow.sh`.
- Running 96 CPU workers with default BLAS threading oversubscribed the 192 cores ~150× → analysis scripts set `OMP_NUM_THREADS=1` per worker.
- Full size at 768 px: batch 8 out of memory on 24 GB; batch 6 peaks at ~21 GB.
- `fiberseg.sweep` re-expands the grid inside each run; use `fiberseg.train` with a `sweep:` section.
- Unknown config keys raise an error (deliberately strict) — a typo fails at start-up, not hours in.
