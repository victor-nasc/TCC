import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from thop import profile as thop_profile
from thop.vision.calc_func import calculate_conv2d_flops
from torch.utils.data import DataLoader

from src import config
from src.data.data import get_datasets
from src.models import all_model_names, build_model
from src.models.bayesian_backbone import BayesianConv2d
from src.training import metrics as metrics_mod
from src.tta import tta_samples

NATIVE_TAG = {"SSN": "ssn", "ProbUNet": "probunet", "BNN": "bnn", "SWAG": "swag", "MCDropout": "mcdropout",
              "DeepEnsemble": "ensemble"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("-c", "--config", default=None)
    p.add_argument("--model", default="all")
    p.add_argument("--save-predictions", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--tta", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--output-dir", default=None)
    return p.parse_args()


def _figures_dir(pred_dir):
    d = os.path.join(pred_dir, "figures")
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
    probs, targets = _predict_probs(model, val_loader, device)
    p, t = metrics_mod.flatten_valid(probs.numpy(), targets.numpy())

    precision, recall, thresh = precision_recall_curve(t, p)
    f1_scores = 2 * precision * recall / (precision + recall + 1e-12)
    best_idx = int(np.nanargmax(f1_scores[:-1]))
    return float(thresh[best_idx]), float(f1_scores[best_idx])



def _ece(p, t, n_bins=15):
    edges = np.linspace(0, 1, n_bins + 1)
    gaps = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if mask.sum() == 0:
            continue
        gaps.append(abs(t[mask].mean() - p[mask].mean()))
    return float(np.mean(gaps)) if gaps else float("nan")


def _ace(p, t, n_bins=15):
    per_class = []
    for cls in (0, 1):
        mask = t == cls
        if mask.sum() == 0:
            continue
        order = np.argsort(p[mask])
        p_sorted, t_sorted = p[mask][order], t[mask][order]
        gaps = [abs(bt.mean() - bp.mean())
                for bp, bt in zip(np.array_split(p_sorted, n_bins), np.array_split(t_sorted, n_bins))
                if len(bp) > 0]
        if gaps:
            per_class.append(np.mean(gaps))
    return float(np.mean(per_class)) if per_class else float("nan")


def _brier(p, t):
    return float(np.mean((p - t) ** 2))


def _nll(p, t, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(t * np.log(p) + (1 - t) * np.log(1 - p)))


def _crps_ensemble(samples, t):
    S = samples.shape[0]
    if S == 1:
        return _brier(samples[0], t)
    term1 = np.mean(np.abs(samples - t[None, :]), axis=0)
    term2 = np.zeros_like(term1)
    for i in range(S):
        term2 += np.mean(np.abs(samples[i][None, :] - samples), axis=0)
    term2 /= S
    return float(np.mean(term1 - 0.5 * term2))


def _reliability_bins(p, t, n_bins=15):
    pos = p[t == 1]
    if pos.size == 0:
        edges = np.linspace(0, 1, n_bins + 1)
    else:
        edges = np.quantile(pos, np.linspace(0, 1, n_bins + 1))
        edges[0], edges[-1] = 0.0, 1.0
        edges = np.unique(edges)
    centers, accs, counts = [], [], []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == len(edges) - 2 else p < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        centers.append(float(p[mask].mean()))
        accs.append(float(t[mask].mean()))
        counts.append(n)
    return centers, accs, counts


def _reliability_diagram(p, t, path, n_bins=15):
    centers, accs, counts = _reliability_bins(p, t, n_bins)
    total = sum(counts) if counts else 1
    sizes = [20 + 480 * np.sqrt(c / total) for c in counts]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.plot(centers, accs, "-", color="tab:blue", lw=1, zorder=1)
    ax.scatter(centers, accs, s=sizes, color="tab:blue", label="Model (size = bin population)", zorder=2)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)



def _sparsification(p, t, u, path, fractions=None):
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



def _rank_histogram(samples, t, path):
    S = samples.shape[0]
    draws = (np.random.rand(*samples.shape) < samples).astype(np.int64)
    truth = t[None, :]
    lower = (draws < truth).sum(axis=0)
    ties = (draws == truth).sum(axis=0)
    ranks = lower + np.floor(np.random.rand(t.shape[0]) * (ties + 1)).astype(np.int64)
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


def _uncertain_pixel_pr(u, probs, raw_targets, threshold, path):
    is_uncertain = raw_targets == -1
    preds = probs >= threshold
    correct = preds == (raw_targets == 1)
    keep = is_uncertain | correct
    y = is_uncertain[keep].astype(np.int64)
    scores = u[keep]

    ratio = float(is_uncertain.mean())
    if y.max() == y.min():
        return float("nan"), float("nan"), ratio

    auroc = float(roc_auc_score(y, scores))
    aupr = float(average_precision_score(y, scores))

    precision, recall, _ = precision_recall_curve(y, scores)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(recall, precision)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Uncertainty-Noise PR (uncertain pixels)")
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)

    return auroc, aupr, ratio



def _report_source(model_name, tag, probs, samples, targets, threshold, figures_dir):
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

    out["uncertainty_auroc"], out["uncertainty_aupr"], out["uncertain_pixel_ratio"] = _uncertain_pixel_pr(
        uncertainty.reshape(-1), probs.numpy().reshape(-1), raw_targets.reshape(-1), threshold,
        os.path.join(figures_dir, f"un_pr_{model_name}_{tag}.png"))

    out["ause"] = _sparsification(
        p_flat, t_flat, u_flat, os.path.join(figures_dir, f"sparsification_{model_name}_{tag}.png"))

    image_error = ((probs - targets.clamp(min=0)) ** 2).mean(dim=(1, 2, 3)).numpy()
    image_uncertainty = torch.as_tensor(uncertainty).mean(dim=(1, 2, 3)).numpy()
    out["aurc"], out["e_aurc"] = _risk_coverage(
        image_uncertainty, image_error, os.path.join(figures_dir, f"risk_coverage_{model_name}_{tag}.png"))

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

    return out



def _bayesian_conv2d_ops(m, x, y):
    ops = calculate_conv2d_flops(
        input_size=list(x[0].shape), output_size=list(y.shape),
        kernel_size=list(m.weight_mu.shape), groups=1, bias=True)
    m.total_ops += 2 * ops


@torch.no_grad()
def _flops_g(model, device):
    dummy = torch.zeros(1, len(config.INPUT_FEATURES), config.IMAGE_SIZE, config.IMAGE_SIZE, device=device)
    macs, _ = thop_profile(model, inputs=(dummy,), custom_ops={BayesianConv2d: _bayesian_conv2d_ops},
                            verbose=False)
    return float(macs) / 1e9


@torch.no_grad()
def _inference_time_ms(model, loader, device, n_reps=20, warmup=5):
    image = next(iter(loader))[0][:1].to(device)
    sync = device.type == "cuda"
    for _ in range(warmup):
        model(image)
    if sync:
        torch.cuda.synchronize()
    times = []
    for _ in range(n_reps):
        t0 = time.perf_counter()
        model(image)
        if sync:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))



def _save_predictions(model_name, probs, threshold, pred_dir):
    preds = (probs >= threshold).float()
    os.makedirs(pred_dir, exist_ok=True)
    out_path = os.path.join(pred_dir, f"{model_name}_test_predictions.npz")
    np.savez(out_path, probs=probs.numpy(), preds=preds.numpy(), threshold=threshold)
    print(f"Predicoes salvas em {out_path}")


def evaluate_test(model, model_name, test_loader, device, threshold, save_predictions=True, tta=True,
                   pred_dir=None, ckpt_path=None):
    pred_dir = pred_dir or config.PRED_DIR
    model.eval()
    figures_dir = _figures_dir(pred_dir)

    probs, targets = _predict_probs(model, test_loader, device)
    if save_predictions:
        _save_predictions(model_name, probs, threshold, pred_dir)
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
    row["Test Loss"] = float(np.nan)
    for key, value in seg.items():
        row[f"Test {_titleize(key)}"] = value

    row["Model Size MB"] = os.path.getsize(ckpt_path) / 1e6
    row["FLOPs G"] = _flops_g(model, device)
    row["Inference Time Ms"] = _inference_time_ms(model, test_loader, device)

    if hasattr(model, "sample_probs"):
        tag = NATIVE_TAG.get(model_name, "native")
        sources = {tag: _collect_native(model, test_loader, device)}
    else:
        sources = {"naive": (probs, None)}

    if tta:
        sources["tta"] = _collect_tta(model, test_loader, device)

    for tag, (source_probs, source_samples) in sources.items():
        out = _report_source(model_name, tag, source_probs, source_samples, targets, threshold, figures_dir)
        for key, value in out.items():
            row[f"Test {_titleize(key)} ({tag})"] = value

    return row


_ACRONYMS = {
    "ap", "iou", "asd", "fss", "ece", "ace", "nll", "crps",
    "auroc", "aupr", "ause", "aurc", "chi2",
}


def _titleize(key):
    return " ".join(w.upper() if w in _ACRONYMS else w.capitalize() for w in key.split("_"))


@torch.no_grad()
def _collect_native(model, loader, device):
    all_samples = []
    for images, _ in loader:
        images = images.to(device)
        all_samples.append(model.sample_probs(images).cpu())
    samples = torch.cat(all_samples, dim=1)
    return samples.mean(dim=0), samples


@torch.no_grad()
def _collect_tta(model, loader, device):
    all_samples = []
    for images, _ in loader:
        images = images.to(device)
        all_samples.append(tta_samples(model, images).cpu())
    samples = torch.cat(all_samples, dim=1)
    return samples.mean(dim=0), samples


def write_summary(rows, pred_dir=None):
    if not rows:
        return
    pred_dir = pred_dir or config.PRED_DIR
    os.makedirs(pred_dir, exist_ok=True)
    path = os.path.join(pred_dir, "summary.json")
    with open(path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"Resumo salvo em {path}")
    for row in rows:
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
    pred_dir = args.output_dir or config.PRED_DIR
    if args.output_dir:
        print(f"Salvando em {pred_dir}")

    rows = []
    for name in model_names:
        ckpt_path = os.path.join(config.CHECKPOINT_DIR, f"{name}_best.pt")
        model = build_model(name).to(device)
        checkpoint = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()

        threshold, val_f1 = optimize_threshold(model, val_loader, device)
        print(f"Best threshold: {threshold:.4f} (val F1 {val_f1:.4f})")
        row = evaluate_test(model, name, test_loader, device, threshold,
                            save_predictions=args.save_predictions, tta=args.tta, pred_dir=pred_dir,
                            ckpt_path=ckpt_path)
        rows.append(row)

    write_summary(rows, pred_dir=pred_dir)


if __name__ == "__main__":
    main()
