"""Trains every architecture in config.ARCHITECTURES (see configs/deterministic.yaml)
on one config's data protocol, then runs threshold optimization and a full
test-set evaluation for each. See CLAUDE.md for the architecture."""

import argparse
import os
import time

import torch
from torch.optim import Adam
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy
import random 

import evaluate
from src import config
from src.data.data import get_datasets
from src.models import all_model_names, build_model
from src.training.losses import CombinedLoss
from src.training.metrics import compute_epoch_metrics


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("-c", "--config", default=None, help="Path to a config YAML (default: configs/deterministic.yaml)")
    return p.parse_args()


def run_epoch(model, loader, criterion, optimizer=None, device="cuda"):
    """Training dispatches on hasattr(model, "training_step"): the generative
    UQ models (FlowMatching, ...) use their own multi-term objective and
    return this epoch's train-set probs from their cheap discriminative
    anchor pass; baselines go through a plain forward() + CombinedLoss.
    Validation dispatches on hasattr(model, "validation_forward"): models
    that define a cheap point-estimate path use it there instead of
    forward() (see FlowMatching.validation_forward's docstring -- a full
    stochastic-sampling forward() turned out to be a poor, unstable
    per-epoch training monitor for a model whose generative pathway may
    still be warming up); models without one just go through forward()."""
    train = optimizer is not None
    model.train(train)

    total_loss, total_bce, total_dice, total_velocity, n_batches = 0.0, 0.0, 0.0, 0.0, 0
    all_probs, all_targets = [], []

    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)

        if train:
            optimizer.zero_grad()
            if hasattr(model, "training_step"):
                loss, components, probs = model.training_step(images, masks, criterion)
            else:
                logits = model(images)
                loss, components = criterion(logits, masks)
                probs = torch.sigmoid(logits.detach())

            loss.backward()
            optimizer.step()
        else:
            with torch.no_grad():
                if hasattr(model, "validation_forward"):
                    logits = model.validation_forward(images)
                else:
                    logits = model(images)
                loss, components = criterion(logits, masks)
                probs = torch.sigmoid(logits)

        total_loss += loss.item()
        total_bce += components.get("bce", 0.0)
        total_dice += components.get("dice", 0.0)
        total_velocity += components.get("velocity", 0.0)
        n_batches += 1
        all_probs.append(probs.detach().cpu())
        all_targets.append(masks.cpu())

    probs = torch.cat(all_probs).to(device)
    targets = torch.cat(all_targets).to(device)
    epoch_metrics = compute_epoch_metrics(probs, targets)
    return (total_loss / n_batches, total_bce / n_batches, total_dice / n_batches,
            total_velocity / n_batches, epoch_metrics)


def train_model(model_name, train_loader, val_loader, device):
    model = build_model(model_name).to(device)
    criterion = CombinedLoss()
    optimizer = Adam(model.parameters(), lr=config.LR)

    tb_dir = os.path.join(config.LOG_DIR, "tensorboard", model_name)
    writer = SummaryWriter(tb_dir)
    ckpt_path = os.path.join(config.CHECKPOINT_DIR, f"{model_name}_best.pt")

    print()
    print("=" * 90)
    print(f"Training Model : {model_name}")
    print("=" * 90)
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters : {n_params:,} total / {n_trainable:,} trainable")

    best_metric = -float("inf")
    best_epoch = 0
    epochs_since_improve = 0

    for epoch in range(1, config.EPOCHS + 1):
        if hasattr(model, "set_epoch"):
            model.set_epoch(epoch)
        if hasattr(model, "warmup_epochs") and epoch == model.warmup_epochs + 1:
            # The validation basis just changed (e.g. FlowMatching's
            # validation_forward switches from a cheap anchor-only estimate
            # to real ODE sampling once warmup ends) -- reset early-stopping
            # bookkeeping so patience judges the new, harder metric on its
            # own terms instead of measuring it against a peak set under an
            # easier pre-transition metric it may never re-reach quickly.
            print(f"Validation basis changed at epoch {epoch} (warmup ended) -- resetting early-stopping state")
            best_metric = -float("inf")
            epochs_since_improve = 0

        t0 = time.time()
        train_loss, train_bce, train_dice, train_velocity, train_metrics = run_epoch(
            model, train_loader, criterion, optimizer, device)

        val_loss, val_bce, val_dice, val_velocity, val_metrics = run_epoch(
            model, val_loader, criterion, None, device)

        monitor_value = val_metrics[config.MONITOR]
        improved = monitor_value > best_metric
        if improved:
            best_metric = monitor_value
            best_epoch = epoch
            epochs_since_improve = 0
            torch.save({"model_state": model.state_dict(), "epoch": epoch, "metric": best_metric}, ckpt_path)
        else:
            epochs_since_improve += 1

        elapsed = time.time() - t0

        velocity_part = f"velocity {train_velocity:.3f}/{val_velocity:.3f} | " if hasattr(model, "training_step") else ""
        print(
            f"Epoch {epoch:3d}/{config.EPOCHS} | "
            f"loss {train_loss:.3f}/{val_loss:.3f} "
            f"(bce {train_bce:.3f}/{val_bce:.3f}, dice {train_dice:.3f}/{val_dice:.3f}) | "
            f"{velocity_part}"
            f"f1 {train_metrics['f1']:.3f}/{val_metrics['f1']:.3f} | "
            f"iou {train_metrics['iou']:.3f}/{val_metrics['iou']:.3f} | "
            f"mAP {train_metrics['mAP']:.3f}/{val_metrics['mAP']:.3f} | "
            f"best {config.MONITOR} {best_metric:.3f} | "
            f"{elapsed:.1f}s | saved {'YES' if improved else 'NO'}"
        )

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("loss_bce/train", train_bce, epoch)
        writer.add_scalar("loss_bce/val", val_bce, epoch)
        writer.add_scalar("loss_dice/train", train_dice, epoch)
        writer.add_scalar("loss_dice/val", val_dice, epoch)
        if hasattr(model, "training_step"):
            writer.add_scalar("loss_velocity/train", train_velocity, epoch)
            writer.add_scalar("loss_velocity/val", val_velocity, epoch)
        for metric_name in train_metrics:
            writer.add_scalar(f"{metric_name}/train", train_metrics[metric_name], epoch)
            writer.add_scalar(f"{metric_name}/val", val_metrics[metric_name], epoch)

        if epochs_since_improve >= config.PATIENCE:
            print(f"Early stopping: no val {config.MONITOR} improvement in {config.PATIENCE} epochs "
                  f"(best {best_metric:.4f} at epoch {best_epoch})")
            break

    print(f"Training Completed. Best Val {config.MONITOR} : {best_metric:.6f} (epoch {best_epoch})")

    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])

    writer.close()
    return model
    


def main():
    args = parse_args()
    config.load(args.config)

    config.seed_everything(config.SEED)

    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    print(f"DEVICE : {device}")
    print(f"GPU    : {gpu_name}")

    train_ds, val_ds, test_ds = get_datasets()
    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True,
                               num_workers=config.NUM_WORKERS, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False,
                             num_workers=config.NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE, shuffle=False,
                              num_workers=config.NUM_WORKERS, pin_memory=True)

    model_names = all_model_names()

    summary_rows = []
    for name in model_names:
        model = train_model(name, train_loader, val_loader, device)
        threshold, val_f1 = evaluate.optimize_threshold(model, val_loader, device)
        print(f"BEST THRESHOLD : {threshold:.4f} (val F1 {val_f1:.4f})")
        row = evaluate.evaluate_test(model, name, test_loader, device, threshold)
        summary_rows.append(row)

    evaluate.write_summary(summary_rows)


if __name__ == "__main__":
    main()
