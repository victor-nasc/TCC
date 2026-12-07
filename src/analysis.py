import glob
import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.patches import Patch
from sklearn.metrics import precision_recall_curve, roc_curve

from src import config

CONFIG_DIR = "configs"

MODEL_DISPLAY = {
    "DeterministicBackbone": ("Deterministic", "#7f7f7f"),
    "MCDropout":             ("MC Dropout",    "#1f77b4"),
    "BNN":                   ("BNN",           "#ff7f0e"),
    "ProbUNet":              ("Prob. U-Net",   "#2ca02c"),
    "SSN":                   ("SSN",           "#d62728"),
    "SWAG":                  ("SWAG",          "#9467bd"),
    "DeepEnsemble":          ("Deep Ensemble", "#8c564b"),
    "TTA":                   ("TTA",           "#17becf"),
}

SEG_METRICS = ["F1", "IOU", "Precision", "Recall", "AP", "AUROC",
               "ASD", "FSS W3", "FSS W5", "FSS W9", "FSS W15"]
CALIB_METRICS = ["ECE", "ACE", "Brier", "NLL"]
UQ_METRICS = ["AUSE", "AURC", "E AURC", "Uncertainty AUROC", "Uncertainty AUPR"]
ENSEMBLE_METRICS = ["Spread Skill Ratio", "Rank Histogram CHI2"]

RANK_METRICS = {
    "F1": True, "IOU": True, "AP": True, "AUROC": True,
    "ECE": False, "ACE": False, "Brier": False, "NLL": False,
    "AUSE": False, "E AURC": False, "Uncertainty AUROC": True,
}


def display_name(model_name):
    return MODEL_DISPLAY.get(model_name, (model_name, "#333333"))[0]


def color(model_name):
    return MODEL_DISPLAY.get(model_name, (model_name, "#333333"))[1]



def discover_runs(config_dir=CONFIG_DIR):
    runs = {}
    for path in sorted(glob.glob(os.path.join(config_dir, "*.yaml"))):
        module = config.load(path)
        summary_path = os.path.join(module.PRED_DIR, "summary.json")
        if not os.path.exists(summary_path):
            continue
        with open(summary_path) as f:
            rows = json.load(f)
        if not rows:
            continue
        row = rows[0]
        name = row["Model"]
        npz_path = os.path.join(module.PRED_DIR, f"{name}_test_predictions.npz")
        ckpt_path = os.path.join(module.CHECKPOINT_DIR, f"{name}_best.pt")
        with open(path) as f:
            raw_yaml = yaml.safe_load(f)
        runs[name] = {
            "name": name,
            "config_path": path,
            "config_name": module.CONFIG_NAME,
            "summary_row": row,
            "npz_path": npz_path if os.path.exists(npz_path) else None,
            "checkpoint_path": ckpt_path if os.path.exists(ckpt_path) else None,
            "test_samples": raw_yaml.get("model", {}).get("test_samples", 1),
        }
    order = list(MODEL_DISPLAY)
    ordered = [runs[n] for n in order if n in runs]
    ordered += [runs[n] for n in runs if n not in order]
    return ordered


_TAG_RE = re.compile(r"^(.*) \((\w+)\)$")


def build_summary_table(runs):
    records = {}
    for r in runs:
        row = dict(r["summary_row"])
        name = row.pop("Model")
        shared, by_tag = {}, {}
        for k, v in row.items():
            m = _TAG_RE.match(k)
            key, tag = (m.group(1), m.group(2)) if m else (k, None)
            if key.startswith("Test "):
                key = key[len("Test "):]
            if tag is None:
                shared[key] = v
            else:
                by_tag.setdefault(tag, {})[key] = v
        shared.pop("Loss", None)
        shared.pop("CRPS", None)
        for metrics in by_tag.values():
            metrics.pop("CRPS", None)
        extra = {
            "Test Samples": r["test_samples"],
            "Checkpoint MB": (
                os.path.getsize(r["checkpoint_path"]) / 1e6 if r["checkpoint_path"] else np.nan),
        }
        for tag, metrics in by_tag.items():
            row_name = "TTA" if tag == "tta" else name
            clean = {**shared, **metrics, **extra}
            clean["Model"] = row_name
            clean["Display Name"] = display_name(row_name)
            clean["UQ Source"] = tag
            records[row_name] = clean
    df = pd.DataFrame(records.values()).set_index("Model")
    order = [n for n in MODEL_DISPLAY if n in records]
    order += [n for n in records if n not in MODEL_DISPLAY]
    return df.loc[order]


def load_predictions(run):
    d = np.load(run["npz_path"])
    return d["probs"], float(d["threshold"])


def load_test_split(config_path="configs/deterministic.yaml"):
    from src.data.data import get_datasets
    config.load(config_path)
    _, _, test_ds = get_datasets()
    return test_ds.X, test_ds.Y


def load_test_targets(config_path="configs/deterministic.yaml"):
    return load_test_split(config_path)[1]


def _flatten_valid(p, t):
    p = np.asarray(p).reshape(-1)
    t = np.asarray(t).reshape(-1)
    valid = t != -1
    return p[valid], t[valid]


def _entropy(p, eps=1e-6):
    pc = np.clip(p, eps, 1 - eps)
    return -(pc * np.log(pc) + (1 - pc) * np.log(1 - pc))


def per_image_iou(probs, targets, threshold):
    probs = np.asarray(probs)
    targets = np.asarray(targets)
    pred = probs >= threshold
    valid = targets != -1
    pos = valid & (targets == 1)
    neg = valid & (targets == 0)
    axes = tuple(range(1, targets.ndim))
    tp = (pred & pos).sum(axis=axes)
    fp = (pred & neg).sum(axis=axes)
    fn = (~pred & pos).sum(axis=axes)
    denom = tp + fp + fn
    fire_present = pos.sum(axis=axes) > 0

    iou = np.full(targets.shape[0], np.nan)
    keep = fire_present & (denom > 0)
    iou[keep] = tp[keep] / denom[keep]
    return iou



def save_table(df, out_dir, name="comparison_table"):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.csv")
    df.to_csv(path)
    return path


def overall_ranking(df):
    cols = list(RANK_METRICS)
    sub = df[cols].astype(float)
    norm = pd.DataFrame(index=sub.index, columns=cols, dtype=float)
    for c in cols:
        vals = sub[c]
        lo, hi = vals.min(), vals.max()
        if hi - lo < 1e-12:
            norm[c] = 1.0
            continue
        scaled = (vals - lo) / (hi - lo)
        norm[c] = scaled if RANK_METRICS[c] else 1 - scaled
    norm["Overall Score"] = norm.mean(axis=1)
    return norm.sort_values("Overall Score", ascending=False)



def _finish(fig, path):
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130, bbox_inches="tight")
    return fig


def _bar_group(ax, df, columns):
    models = list(df.index)
    n = len(models)
    x = np.arange(len(columns))
    width = 0.8 / max(n, 1)
    for i, m in enumerate(models):
        vals = df.loc[m, columns].astype(float).values
        ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=display_name(m), color=color(m))
    ax.set_xticks(x)
    ax.set_xticklabels(columns, rotation=30, ha="right")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.3)


def plot_segmentation_metrics(df, path=None):
    cols = ["F1", "IOU", "Precision", "Recall", "AP", "AUROC"]
    fig, ax = plt.subplots(figsize=(10, 5))
    _bar_group(ax, df, cols)
    ax.set_ylabel("Score (higher is better)")
    ax.set_title("Segmentation performance")
    return _finish(fig, path)


def plot_calibration_metrics(df, path=None):
    fig, ax = plt.subplots(figsize=(9, 5))
    _bar_group(ax, df, CALIB_METRICS)
    ax.set_ylabel("Error (lower is better)")
    ax.set_title("Calibration quality")
    return _finish(fig, path)


def plot_uq_metrics(df, path=None):
    cols = UQ_METRICS
    models = list(df.index)
    fig, axes = plt.subplots(1, len(cols), figsize=(3 * len(cols), 4.5))
    for ax, col in zip(axes, cols):
        vals = df.loc[models, col].astype(float).values
        ax.bar(range(len(models)), vals, color=[color(m) for m in models])
        ax.set_title(col, fontsize=10)
        ax.set_xticks([])
        ax.grid(axis="y", alpha=0.3)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color(m)) for m in models]
    fig.legend(handles, [display_name(m) for m in models], loc="upper center",
               ncol=len(models), bbox_to_anchor=(0.5, 1.08), fontsize=9)
    fig.suptitle("Uncertainty-quality metrics", y=1.16)
    return _finish(fig, path)


def plot_ensemble_diagnostics(df, path=None):
    sub = df.dropna(subset=["Spread Skill Ratio"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    colors = [color(m) for m in sub.index]
    axes[0].bar(sub.index.map(display_name), sub["Spread Skill Ratio"], color=colors)
    axes[0].axhline(1.0, ls="--", c="k", lw=1, label="Ideal (=1)")
    axes[0].set_title("Spread / skill ratio")
    axes[0].legend(fontsize=8)
    axes[0].tick_params(axis="x", rotation=30)
    axes[1].bar(sub.index.map(display_name), sub["Rank Histogram CHI2"], color=colors)
    axes[1].set_title("Rank-histogram chi2 (lower = more uniform)")
    axes[1].tick_params(axis="x", rotation=30)
    for ax in axes:
        ax.grid(axis="y", alpha=0.3)
    return _finish(fig, path)


def plot_cost_tradeoff(df, path=None):
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    cost_cols = [("FLOPs G", "FLOPs (G)"), ("Checkpoint MB", "Checkpoint size (MB)")]
    quality_cols = [("IOU", "Test IOU", "Accuracy"), ("ECE", "ECE", "Calibration")]
    for i, (cost_col, cost_label) in enumerate(cost_cols):
        for j, (qual_col, qual_label, qual_title) in enumerate(quality_cols):
            ax = axes[i, j]
            for m in df.index:
                ax.scatter(df.loc[m, cost_col], df.loc[m, qual_col], s=90, color=color(m), label=display_name(m))
            ax.set_xlabel(cost_label)
            ax.set_ylabel(qual_label)
            ax.set_xscale("log")
            ax.set_title(f"{qual_title} vs. {cost_label.lower()}")
            ax.grid(alpha=0.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.04), fontsize=8)
    return _finish(fig, path)


def plot_ranking_heatmap(norm_df, path=None):
    cols = [c for c in norm_df.columns if c != "Overall Score"]
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(norm_df) + 2))
    data = norm_df[cols].astype(float).values
    im = ax.imshow(data, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=30, ha="right")
    ax.set_yticks(range(len(norm_df)))
    ax.set_yticklabels([display_name(m) for m in norm_df.index])
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="Normalized score (1 = best)")
    ax.set_title("Per-metric normalized ranking")
    return _finish(fig, path)



def _reliability_bins(p, t, n_bins=15):
    pos = p[t == 1]
    if pos.size == 0:
        edges = np.linspace(0, 1, n_bins + 1)
    else:
        edges = np.quantile(pos, np.linspace(0, 1, n_bins + 1))
        edges[0], edges[-1] = 0.0, 1.0
        edges = np.unique(edges)
    centers, accs = [], []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == len(edges) - 2 else p < hi)
        if mask.sum() == 0:
            continue
        centers.append(float(p[mask].mean()))
        accs.append(float(t[mask].mean()))
    return centers, accs


def plot_reliability_overlay(runs, targets, n_bins=15, path=None):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    for r in runs:
        probs, _ = load_predictions(r)
        p, t = _flatten_valid(probs, targets)
        centers, accs = _reliability_bins(p, t, n_bins)
        ax.plot(centers, accs, "o-", ms=3, label=display_name(r["name"]), color=color(r["name"]))
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Reliability diagram (all models)")
    ax.legend(fontsize=8)
    return _finish(fig, path)


def plot_pr_overlay(runs, targets, path=None):
    fig, ax = plt.subplots(figsize=(6, 6))
    for r in runs:
        probs, _ = load_predictions(r)
        p, t = _flatten_valid(probs, targets)
        precision, recall, _ = precision_recall_curve(t, p)
        ax.plot(recall, precision, label=display_name(r["name"]), color=color(r["name"]))
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall (all models)")
    ax.legend(fontsize=8)
    return _finish(fig, path)


def plot_roc_overlay(runs, targets, path=None):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    for r in runs:
        probs, _ = load_predictions(r)
        p, t = _flatten_valid(probs, targets)
        fpr, tpr, _ = roc_curve(t, p)
        ax.plot(fpr, tpr, label=display_name(r["name"]), color=color(r["name"]))
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC (all models)")
    ax.legend(fontsize=8)
    return _finish(fig, path)


def plot_sparsification_overlay(runs, targets, path=None, fractions=None):
    fractions = np.linspace(0, 0.95, 20) if fractions is None else fractions
    fig, ax = plt.subplots(figsize=(6, 6))
    for r in runs:
        probs, _ = load_predictions(r)
        p, t = _flatten_valid(probs, targets)
        u, _ = _flatten_valid(_entropy(probs), targets)
        error = (p - t) ** 2
        order = np.argsort(-u)
        sorted_error = error[order]
        n = len(sorted_error)
        curve = np.array([sorted_error[-int(n * (1 - f)):].mean() if int(n * (1 - f)) > 0 else 0.0
                           for f in fractions])
        ax.plot(fractions, curve, label=display_name(r["name"]), color=color(r["name"]))
    ax.set_xlabel("Fraction removed (most uncertain first)")
    ax.set_ylabel("MSE on remaining pixels")
    ax.set_title("Sparsification -- predictive-entropy uncertainty")
    ax.legend(fontsize=8)
    return _finish(fig, path)



_MASK_COLORS = {-1: (0.55, 0.55, 0.55), 0: (0.0, 0.0, 0.0), 1: (1.0, 1.0, 1.0)}

_CONFUSION_COLORS = {
    "TP": (0.17, 0.63, 0.17),
    "FP": (0.84, 0.15, 0.16),
    "FN": (1.00, 0.60, 0.00),
    "TN": (1.00, 1.00, 1.00),
    "Uncertain": (0.55, 0.55, 0.55),
}

_MAX_ENTROPY = float(_entropy(np.array([0.5]))[0])


def _mask_rgb(mask):
    rgb = np.empty(mask.shape + (3,))
    for v, c in _MASK_COLORS.items():
        rgb[mask == v] = c
    return rgb


def _confusion_rgb(pred_mask, target):
    pred_mask = np.asarray(pred_mask, dtype=bool)
    valid = target != -1
    pos = valid & (target == 1)
    neg = valid & (target == 0)
    rgb = np.empty(target.shape + (3,))
    rgb[:] = _CONFUSION_COLORS["TN"]
    rgb[pred_mask & pos] = _CONFUSION_COLORS["TP"]
    rgb[pred_mask & neg] = _CONFUSION_COLORS["FP"]
    rgb[~pred_mask & pos] = _CONFUSION_COLORS["FN"]
    rgb[~valid] = _CONFUSION_COLORS["Uncertain"]
    return rgb


def select_example_indices(ious, n=5):
    pool = np.where(~np.isnan(ious))[0]
    if len(pool) == 0:
        return {"Best": np.array([], dtype=int), "Median": np.array([], dtype=int),
                "Worst": np.array([], dtype=int)}
    order = pool[np.argsort(-ious[pool])]
    n = min(n, len(order))
    mid_start = max((len(order) - n) // 2, 0)
    return {
        "Best": order[:n],
        "Median": order[mid_start:mid_start + n],
        "Worst": order[-n:][::-1],
    }


def plot_qualitative_examples(run, X, targets, n=5, prev_fire_index=None, path=None):
    probs, threshold = load_predictions(run)
    probs = probs[:, 0]
    targets = np.asarray(targets)[:, 0]
    ious = per_image_iou(probs[:, None], targets[:, None], threshold)
    buckets = select_example_indices(ious, n=n)
    rows = [(label, i) for label, idxs in buckets.items() for i in idxs]

    show_input = X is not None and prev_fire_index is not None
    col_titles = (["Prev. fire mask"] if show_input else []) + \
                 ["Ground truth", "Output (P(fire))", "Uncertainty (entropy)", "TP/FP/FN/TN"]
    n_cols = len(col_titles)

    fig, axes = plt.subplots(len(rows), n_cols, figsize=(2.6 * n_cols, 2.6 * len(rows)), squeeze=False)
    prob_col, entropy_col = n_cols - 3, n_cols - 2

    for r, (label, i) in enumerate(rows):
        t = targets[i]
        p = probs[i]
        pred_mask = p >= threshold
        col = 0
        if show_input:
            axes[r][col].imshow(_mask_rgb(X[i, prev_fire_index]))
            col += 1
        axes[r][col].imshow(_mask_rgb(t))
        col += 1
        prob_im = axes[r][col].imshow(p, cmap="inferno", vmin=0, vmax=1)
        col += 1
        entropy_im = axes[r][col].imshow(_entropy(p), cmap="magma", vmin=0, vmax=_MAX_ENTROPY)
        col += 1
        axes[r][col].imshow(_confusion_rgb(pred_mask, t))

        for c in range(n_cols):
            axes[r][c].set_xticks([])
            axes[r][c].set_yticks([])
        axes[r][0].set_ylabel(f"{label}\nIOU={ious[i]:.2f}", fontsize=9, rotation=0, ha="right", va="center", labelpad=35)

        if r == len(rows) - 1:
            fig.colorbar(prob_im, ax=axes[r][prob_col], fraction=0.046, pad=0.04, label="P(fire)")
            fig.colorbar(entropy_im, ax=axes[r][entropy_col], fraction=0.046, pad=0.04, label="Entropy (nats)")

    for c, title in enumerate(col_titles):
        axes[0][c].set_title(title, fontsize=10)

    legend_elems = [Patch(facecolor=c, edgecolor="black", label=label) for label, c in _CONFUSION_COLORS.items()]
    fig.legend(handles=legend_elems, loc="lower center", ncol=len(legend_elems),
               bbox_to_anchor=(0.5, -0.01), fontsize=8)

    fig.suptitle(f"{display_name(run['name'])} -- qualitative examples", y=1.0 + 0.3 / len(rows))
    return _finish(fig, path)
