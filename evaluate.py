"""Threshold optimization + full test-set evaluation (segmentation metrics
+ UQ report). Runs standalone against already-trained checkpoints
(python evaluate.py -c <config> [--model Name|all]), or is called by
train.py right after each model finishes training.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from src import config
from src.data.data import get_datasets
from src.models import all_model_names, build_model
from src.training import metrics as metrics_mod

# Short tag used for each generative model's own sample_probs() UQ source,
# both in report keys and in saved figure filenames (e.g. "..._flow.png").
NATIVE_TAG = {"FlowMatching": "flow", "Diffusion": "diffusion", "SSN": "ssn", "ProbUNet": "probunet"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("-c", "--config", default=None, help="Path to a config YAML (default: configs/deterministic.yaml)")
    p.add_argument("--model", default="all", help="A registered model name, or 'all'")
    p.add_argument("--save-predictions", action="store_true",
                   help="Also save each model's per-image test probs/preds to an .npz in PRED_DIR")
    return p.parse_args()


def _figures_dir():
    d = os.path.join(config.LOG_DIR, "figures")
    os.makedirs(d, exist_ok=True)
    return d


@torch.no_grad()
def _predict_probs(model, loader, device):
    all_probs, all_targets = [], []
    for images, masks in loader:
        images = images.to(device)
        logits = model(images)
        all_probs.append(torch.sigmoid(logits).cpu())
        all_targets.append(masks)
    return torch.cat(all_probs), torch.cat(all_targets)


def optimize_threshold(model, val_loader, device):
    """F1-optimal probability threshold on val: searches the full PR curve
    (every distinct probability value in val, not a fixed grid)."""
    probs, targets = _predict_probs(model, val_loader, device)
    p, t = metrics_mod.flatten_valid(probs.numpy(), targets.numpy())

    precision, recall, thresh = precision_recall_curve(t, p)
    f1_scores = 2 * precision * recall / (precision + recall + 1e-12)
    if len(thresh) == 0:
        return 0.5, 0.0
    best_idx = int(np.nanargmax(f1_scores[:-1]))
    return float(thresh[best_idx]), float(f1_scores[best_idx])


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------

def _ece(p, t, n_bins=15):
    edges = np.linspace(0, 1, n_bins + 1)
    n = len(p)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / n) * abs(t[mask].mean() - p[mask].mean())
    return float(ece)


def _ace(p, t, n_bins=15):
    """Adaptive calibration error: equal-count (not equal-width) bins."""
    order = np.argsort(p)
    p_sorted, t_sorted = p[order], t[order]
    errors = []
    for bp, bt in zip(np.array_split(p_sorted, n_bins), np.array_split(t_sorted, n_bins)):
        if len(bp) > 0:
            errors.append(abs(bt.mean() - bp.mean()))
    return float(np.mean(errors)) if errors else float("nan")


def _brier(p, t):
    return float(np.mean((p - t) ** 2))


def _nll(p, t, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(t * np.log(p) + (1 - t) * np.log(1 - p)))


def _crps_ensemble(samples, t):
    """NRG estimator: CRPS = E|X - y| - 0.5*E|X - X'| for iid ensemble
    members X, X' -- reduces to the Brier score when there's only 1 sample."""
    S = samples.shape[0]
    if S == 1:
        return _brier(samples[0], t)
    term1 = np.mean(np.abs(samples - t[None, :]), axis=0)
    term2 = np.zeros_like(term1)
    for i in range(S):
        term2 += np.mean(np.abs(samples[i][None, :] - samples), axis=0)
    term2 /= S
    return float(np.mean(term1 - 0.5 * term2))


def _reliability_diagram(p, t, path, n_bins=15):
    edges = np.linspace(0, 1, n_bins + 1)
    centers, accs = [], []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if mask.sum() == 0:
            continue
        centers.append(p[mask].mean())
        accs.append(t[mask].mean())
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.plot(centers, accs, "o-", label="Model")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.legend()
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# Sparsification / risk-coverage
# --------------------------------------------------------------------------

def _sparsification(p, t, u, path, fractions=None):
    """Removes the most-uncertain pixels progressively and tracks mean
    squared error over the remaining pixels. AUSE is the area between this
    curve and the oracle curve (sorted by true error instead)."""
    error = (p - t) ** 2
    fractions = np.linspace(0, 0.95, 20) if fractions is None else fractions

    def curve(order_key):
        order = np.argsort(-order_key)
        sorted_error = error[order]
        n = len(sorted_error)
        return np.array([sorted_error[-int(n * (1 - f)):].mean() if int(n * (1 - f)) > 0 else 0.0
                          for f in fractions])

    model_curve = curve(u)
    oracle_curve = curve(error)
    ause = float(np.mean(np.abs(model_curve - oracle_curve)))

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fractions, model_curve, label="Model (uncertainty-sorted)")
    ax.plot(fractions, oracle_curve, "--", label="Oracle (error-sorted)")
    ax.set_xlabel("Fraction removed")
    ax.set_ylabel("MSE on remaining pixels")
    ax.legend()
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return ause


def _risk_coverage(image_uncertainty, image_error, path):
    order = np.argsort(image_uncertainty)
    sorted_error = image_error[order]
    n = len(sorted_error)
    risks = np.cumsum(sorted_error) / (np.arange(n) + 1)
    aurc = float(np.mean(risks))

    oracle_sorted = np.sort(image_error)
    oracle_risks = np.cumsum(oracle_sorted) / (np.arange(n) + 1)
    e_aurc = aurc - float(np.mean(oracle_risks))

    coverage = np.arange(1, n + 1) / n
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(coverage, risks, label="Model")
    ax.plot(coverage, oracle_risks, "--", label="Oracle")
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Risk (mean error)")
    ax.legend()
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return aurc, e_aurc


# --------------------------------------------------------------------------
# Ensemble diagnostics (real ensembles only: native sampling)
# --------------------------------------------------------------------------

def _rank_histogram(samples, t, path):
    """samples: (S, N); t: (N,) in {0,1}. rank = count of samples <= y, per
    pixel -- a well-calibrated ensemble gives a roughly uniform histogram."""
    S = samples.shape[0]
    ranks = (samples <= t[None, :]).sum(axis=0)
    hist, _ = np.histogram(ranks, bins=np.arange(S + 2) - 0.5)
    expected = hist.mean()
    chi2 = float(np.sum((hist - expected) ** 2 / max(expected, 1e-8)))

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(np.arange(S + 1), hist)
    ax.set_xlabel("Rank")
    ax.set_ylabel("Count")
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return chi2


def _spread_skill(samples, t, path):
    mean_pred = samples.mean(axis=0)
    spread = samples.std(axis=0)
    skill = np.sqrt(np.mean((mean_pred - t) ** 2))
    mean_spread = float(spread.mean())
    ratio = mean_spread / skill if skill > 1e-8 else float("nan")

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(spread, np.abs(mean_pred - t), s=2, alpha=0.2)
    ax.set_xlabel("Ensemble spread (std)")
    ax.set_ylabel("Absolute error")
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return ratio


def _uncertain_pixel_agreement(u, raw_targets):
    """Does the model's predictive uncertainty line up with pixels the
    dataset itself marked -1 (uncertain, excluded from every other metric)?"""
    is_uncertain = (raw_targets == -1).astype(np.int64)
    ratio = float(is_uncertain.mean())
    if is_uncertain.max() == is_uncertain.min():
        return float("nan"), float("nan"), ratio
    return float(roc_auc_score(is_uncertain, u)), float(average_precision_score(is_uncertain, u)), ratio


# --------------------------------------------------------------------------
# Per-source UQ report
# --------------------------------------------------------------------------

def _report_source(model_name, tag, probs, samples, targets, threshold, figures_dir):
    """probs: (N,1,H,W) point-estimate (mean over samples if an ensemble is
    available, else the single naive forward pass). samples: (S,N,1,H,W) or
    None for the naive (non-ensemble) source."""
    raw_targets = targets.numpy()
    p_flat, t_flat = metrics_mod.flatten_valid(probs.numpy(), raw_targets)

    if samples is not None:
        uncertainty = samples.std(dim=0).numpy()
    else:
        pc = probs.clamp(1e-6, 1 - 1e-6)
        uncertainty = (-(pc * pc.log() + (1 - pc) * (1 - pc).log())).numpy()
    u_flat, _ = metrics_mod.flatten_valid(uncertainty, raw_targets)

    out = {}
    out["ece"] = _ece(p_flat, t_flat)
    out["ace"] = _ace(p_flat, t_flat)
    out["brier"] = _brier(p_flat, t_flat)
    out["nll"] = _nll(p_flat, t_flat)
    if samples is not None:
        s_flat_list = []
        for s in range(samples.shape[0]):
            sp, _ = metrics_mod.flatten_valid(samples[s].numpy(), raw_targets)
            s_flat_list.append(sp)
        s_flat = np.stack(s_flat_list, axis=0)
        out["crps"] = _crps_ensemble(s_flat, t_flat)
    else:
        out["crps"] = _brier(p_flat, t_flat)

    _reliability_diagram(p_flat, t_flat, os.path.join(figures_dir, f"reliability_{model_name}_{tag}.png"))

    out["uncertainty_auroc"], out["uncertainty_aupr"], out["uncertain_pixel_ratio"] = \
        _uncertain_pixel_agreement(uncertainty.reshape(-1), raw_targets.reshape(-1))

    out["ause"] = _sparsification(
        p_flat, t_flat, u_flat, os.path.join(figures_dir, f"sparsification_{model_name}_{tag}.png"))

    image_error = ((probs - targets.clamp(min=0)) ** 2).mean(dim=(1, 2, 3)).numpy()
    image_uncertainty = torch.as_tensor(uncertainty).mean(dim=(1, 2, 3)).numpy()
    out["aurc"], out["e_aurc"] = _risk_coverage(
        image_uncertainty, image_error, os.path.join(figures_dir, f"risk_coverage_{model_name}_{tag}.png"))

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(u_flat, bins=50)
    ax.set_xlabel("Predictive uncertainty")
    ax.set_ylabel("Pixel count")
    fig.savefig(os.path.join(figures_dir, f"uncertainty_dist_{model_name}_{tag}.png"), dpi=100, bbox_inches="tight")
    plt.close(fig)

    if samples is not None and samples.shape[0] > 1:
        s_np = samples.reshape(samples.shape[0], -1).numpy()
        t_np = targets.clamp(min=0).reshape(-1).numpy()
        valid_mask = raw_targets.reshape(-1) != -1
        out["rank_histogram_chi2"] = _rank_histogram(
            s_np[:, valid_mask], t_np[valid_mask],
            os.path.join(figures_dir, f"rank_histogram_{model_name}_{tag}.png"))
        out["spread_skill_ratio"] = _spread_skill(
            s_np[:, valid_mask], t_np[valid_mask],
            os.path.join(figures_dir, f"spread_skill_{model_name}_{tag}.png"))

    fig, axes = plt.subplots(1, min(4, probs.shape[0]), figsize=(4 * min(4, probs.shape[0]), 4))
    axes = np.atleast_1d(axes)
    for i, ax in enumerate(axes):
        ax.imshow(uncertainty[i, 0], cmap="viridis")
        ax.set_title(f"sample {i}")
        ax.axis("off")
    fig.savefig(os.path.join(figures_dir, f"uncertainty_samples_{model_name}_{tag}.png"), dpi=100, bbox_inches="tight")
    plt.close(fig)

    return out


# --------------------------------------------------------------------------
# Full test-set evaluation
# --------------------------------------------------------------------------

def _save_predictions(model_name, probs, threshold):
    """Persist the test-set point estimate (probs) and its thresholded mask to
    an .npz in PRED_DIR -- the standalone-inference output formerly produced by
    predict.py, now folded into evaluate.py behind --save-predictions. Uses the
    F1-optimal threshold evaluate already computed on val (predict.py used a
    fixed 0.5 you had to pass in)."""
    preds = (probs >= threshold).float()
    out_path = os.path.join(config.PRED_DIR, f"{model_name}_test_predictions.npz")
    np.savez(out_path, probs=probs.numpy(), preds=preds.numpy(), threshold=threshold)
    print(f"Predictions saved to {out_path}")


def evaluate_test(model, model_name, test_loader, device, threshold, save_predictions=False):
    model.eval()
    figures_dir = _figures_dir()

    probs, targets = _predict_probs(model, test_loader, device)
    if save_predictions:
        _save_predictions(model_name, probs, threshold)
    raw_targets = targets.numpy()
    p_flat, t_flat = metrics_mod.flatten_valid(probs.numpy(), raw_targets)

    seg = metrics_mod.compute_full_metrics(probs.to(device), targets.to(device), threshold)

    precision, recall, _ = precision_recall_curve(t_flat, p_flat)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(recall, precision)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    fig.savefig(os.path.join(figures_dir, f"pr_curve_{model_name}.png"), dpi=100, bbox_inches="tight")
    plt.close(fig)

    fpr, tpr, _ = roc_curve(t_flat, p_flat)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr)
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    fig.savefig(os.path.join(figures_dir, f"roc_curve_{model_name}.png"), dpi=100, bbox_inches="tight")
    plt.close(fig)

    row = {"Model": model_name, "Best Threshold": threshold}
    row["Test Loss"] = float(np.nan)  # test loss isn't recomputed here; segmentation metrics are
    for key, value in seg.items():
        row[f"Test {_titleize(key)}"] = value

    sources = {"naive": (probs, None)}

    if hasattr(model, "sample_probs"):
        tag = NATIVE_TAG.get(model_name, "native")
        sources[tag] = _collect_native(model, test_loader, device)

    for tag, (source_probs, source_samples) in sources.items():
        if tag == "naive":
            out = _report_source(model_name, "naive", probs, None, targets, threshold, figures_dir)
        else:
            out = _report_source(model_name, tag, source_probs, source_samples, targets, threshold, figures_dir)
        for key, value in out.items():
            row[f"Test {_titleize(key)} ({tag})"] = value

    return row


_ACRONYMS = {
    "ap", "iou", "asd", "fss", "ece", "ace", "nll", "crps",
    "auroc", "aupr", "aucpr", "ause", "aurc", "chi2",
}


def _titleize(key):
    return " ".join(w.upper() if w in _ACRONYMS else w.capitalize() for w in key.split("_"))


@torch.no_grad()
def _collect_native(model, loader, device):
    all_samples = []
    for images, _ in loader:
        images = images.to(device)
        all_samples.append(model.sample_probs(images).cpu())
    # each element: (S, B, 1, H, W) -> concat along batch dim
    samples = torch.cat(all_samples, dim=1)
    return samples.mean(dim=0), samples


def write_summary(rows):
    if not rows:
        return
    df = pd.DataFrame(rows)
    path = os.path.join(config.LOG_DIR, "summary.csv")
    df.to_csv(path, index=False)
    print(f"Summary written to {path}")
    for _, row in df.iterrows():
        print()
        print(f"--- {row['Model']} ---")
        for key, value in row.items():
            if key == "Model":
                continue
            if isinstance(value, float):
                print(f"{key:>35s}  {value:.6f}")
            else:
                print(f"{key:>35s}  {value}")


def main():
    args = parse_args()
    config.load(args.config)

    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    _, val_ds, test_ds = get_datasets()
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS)
    test_loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS)

    model_names = all_model_names() if args.model == "all" else [args.model]

    rows = []
    for name in model_names:
        ckpt_path = os.path.join(config.CHECKPOINT_DIR, f"{name}_best.pt")
        if not os.path.exists(ckpt_path):
            print(f"Skipping {name}: no checkpoint at {ckpt_path}")
            continue
        model = build_model(name).to(device)
        checkpoint = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])

        threshold, val_f1 = optimize_threshold(model, val_loader, device)
        print(f"BEST THRESHOLD : {threshold:.4f} (val F1 {val_f1:.4f})")
        row = evaluate_test(model, name, test_loader, device, threshold,
                            save_predictions=args.save_predictions)
        rows.append(row)

    write_summary(rows)


if __name__ == "__main__":
    main()
