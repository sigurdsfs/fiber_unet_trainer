"""Step 1: score the existing runs on the full (297-image) vs pruned (247-image) dataset.

No retraining and no new inference: every run already saved per-image TEST metrics
(test_metrics_<mode>.csv in its checkpoint dir). The models were trained on the OLD
split, so only the old test images are a fair evaluation; "pruned" here means the old
test images that survived the 2026-10-02 pruning (34 of 45).

Run from the repo root:  python reports/dataset_versions/compare_full_vs_pruned.py
"""
import re
import unicodedata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

OUT = Path("reports/dataset_versions")
MODE = "hysteresis"
BLUE, ORANGE, INK, MUTED, SURFACE = "#2a78d6", "#eb6834", "#0b0b0b", "#898781", "#fcfcfb"
nfc = lambda s: unicodedata.normalize("NFC", s)

kept = {nfc(re.match(r"^\S+\s+\S+\s+[\d.]+\s+(.+\.tif)\s*$", l).group(1))
        for l in Path("notebooks/kept_images_2026-10-02.txt").read_text(encoding="utf-8").splitlines()
        if l.strip()}

mlflow.set_tracking_uri("http://127.0.0.1:5000")
c = MlflowClient()
e = c.get_experiment_by_name("proxy-r34-scratch-ablation")
frames = []
for r in c.search_runs([e.experiment_id], "attributes.status = 'FINISHED'", max_results=500):
    p = Path(r.data.params["checkpoint_dir"]) / f"test_metrics_{MODE}.csv"
    if p.is_file():
        d = pd.read_csv(p)
        d["arm"], d["seed"] = r.data.tags["arm"], int(r.data.tags["seed"])
        frames.append(d)
df = pd.concat(frames, ignore_index=True)
df["kept"] = df.image.map(nfc).isin(kept)
# Arm 02 and 11 were trained/scored on the 50 nm copies; filenames are identical.


def pooled(g):
    tp, fp, fn = g.tp.sum(), g.fp.sum(), g.fn.sum()
    return pd.Series({"dice": 2 * tp / (2 * tp + fp + fn), "precision": tp / (tp + fp),
                      "recall": tp / (tp + fn), "n_images": g.image.nunique()})


rows = []
for name, sub in (("full", df), ("pruned", df[df.kept]), ("removed", df[~df.kept])):
    s = sub.groupby(["arm", "seed"]).apply(pooled, include_groups=False).reset_index()
    a = s.groupby("arm").agg(dice=("dice", "mean"), dice_sd=("dice", "std"),
                             precision=("precision", "mean"), recall=("recall", "mean"),
                             n_images=("n_images", "first")).reset_index()
    a.insert(1, "test_set", name)
    rows.append(a)
summ = pd.concat(rows, ignore_index=True)
wide = summ.pivot(index="arm", columns="test_set", values="dice")
wide["change"] = wide.pruned - wide.full
wide["rank_full"] = wide.full.rank(ascending=False).astype(int)
wide["rank_pruned"] = wide.pruned.rank(ascending=False).astype(int)
wide = wide.sort_values("full")
summ.round(4).to_csv(OUT / "arm_scores_full_vs_pruned.csv", index=False)
wide.round(4).to_csv(OUT / "arm_ranking_full_vs_pruned.csv")
pd.set_option("display.width", 200)
print(wide.round(4).sort_values("pruned", ascending=False).to_string())
print("spearman rank correlation full vs pruned: %.3f" % wide.full.corr(wide.pruned, method="spearman"))

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "figure.facecolor": SURFACE,
                     "axes.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False})

# --- Figure 1: dumbbell, arm dice on full vs pruned test set -----------------------
fig, ax = plt.subplots(figsize=(10, 6.5))
y = np.arange(len(wide))
ax.hlines(y, wide.full, wide.pruned, color=MUTED, lw=1, zorder=1)
ax.scatter(wide.full, y, s=60, color=BLUE, zorder=3, edgecolor=SURFACE, lw=2,
           label="All 45 old test images (full dataset)")
ax.scatter(wide.pruned, y, s=60, color=ORANGE, zorder=3, edgecolor=SURFACE, lw=2, marker="D",
           label="34 kept test images (pruned dataset)")
for yi, (arm, r) in zip(y, wide.iterrows()):
    ax.text(max(r.full, r.pruned) + 0.004, yi,
            f"{r.full:.3f} → {r.pruned:.3f}   rank {int(r.rank_full)} → {int(r.rank_pruned)}",
            va="center", fontsize=8.5, color="#52514e")
ax.set_yticks(y)
ax.set_yticklabels(wide.index)
ax.set_xlabel("Pooled test dice, tuned hysteresis threshold (mean of 3 seeds)")
ax.set_xlim(wide.full.min() - 0.01, wide.pruned.max() + 0.075)
ax.grid(axis="x", color="#e6e5e1", lw=0.8)
ax.set_axisbelow(True)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
fig.suptitle("Same models, scored on the full vs the pruned test set", x=0.01, ha="left", color=INK)
fig.tight_layout()
fig.savefig(OUT / "1_arm_dice_full_vs_pruned.png", dpi=160)
plt.close(fig)

# --- Figure 2: per-image dice, kept vs removed test images (three best arms) -------
best = list(wide.sort_values("full", ascending=False).index[:3])
pi = df[df.arm.isin(best)].groupby(["arm", "image", "kept"]).dice.mean().reset_index()
fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True)
rng = np.random.default_rng(0)
for ax, arm in zip(axes, best):
    for xi, (flag, col, mk) in enumerate(((True, ORANGE, "D"), (False, BLUE, "o"))):
        v = pi[(pi.arm == arm) & (pi.kept == flag)].dice.to_numpy()
        ax.scatter(xi + rng.uniform(-0.16, 0.16, len(v)), v, s=30, color=col, marker=mk,
                   alpha=0.85, edgecolor=SURFACE, lw=0.8)
        ax.hlines(np.median(v), xi - 0.28, xi + 0.28, color=INK, lw=2)
        ax.text(xi, 1.03, f"median {np.median(v):.2f}", ha="center", fontsize=9, color="#52514e")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Kept (34)", "Removed (11)"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(-0.03, 1.1)
    ax.set_title(arm, fontsize=9, loc="left", color=INK)
    ax.grid(axis="y", color="#e6e5e1", lw=0.8)
    ax.set_axisbelow(True)
axes[0].set_ylabel("Per-image test dice (mean of 3 seeds)")
fig.suptitle("Per-image dice on kept vs removed test images, three best arms", x=0.01, ha="left")
fig.tight_layout()
fig.savefig(OUT / "2_per_image_kept_vs_removed.png", dpi=160)
plt.close(fig)

# --- Figure 3: all splits, one checkpoint (arm 10 seed 2) --------------------------
a = pd.read_csv("reports/scratch_ablation/per_image_all_splits_arm10_seed2.csv")
a["kept"] = a.image.map(nfc).isin(kept)
res = []
for split in ("train", "validation", "test"):
    for name, sub in (("full", a[a.split == split]), ("pruned", a[(a.split == split) & a.kept])):
        res.append({"split": split, "test_set": name, **pooled(sub).to_dict()})
res = pd.DataFrame(res)
res.round(4).to_csv(OUT / "arm10_seed2_by_split_full_vs_pruned.csv", index=False)
print(res.round(3).to_string(index=False))
fig, ax = plt.subplots(figsize=(7, 4.2))
x = np.arange(3)
for off, name, col in ((-0.2, "full", BLUE), (0.2, "pruned", ORANGE)):
    v = res[res.test_set == name]
    bars = ax.bar(x + off, v.dice, width=0.36, color=col,
                  label="Full dataset" if name == "full" else "Pruned dataset")
    for b, d, n in zip(bars, v.dice, v.n_images):
        ax.text(b.get_x() + b.get_width() / 2, d + 0.01, f"{d:.3f}\nn={int(n)}", ha="center",
                fontsize=8.5, color="#52514e")
ax.set_xticks(x)
ax.set_xticklabels(["Train", "Validation", "Test"])
ax.set_ylabel("Pooled dice")
ax.set_ylim(0, 1.05)
ax.grid(axis="y", color="#e6e5e1", lw=0.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper right")
ax.set_title("One checkpoint (arm 10, seed 2) by split", loc="left", color=INK)
fig.tight_layout()
fig.savefig(OUT / "3_arm10_seed2_by_split.png", dpi=160)
plt.close(fig)
