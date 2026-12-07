import argparse
import os
import time

import torch
from torch.optim import Adam
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

import evaluate
from src import config
from src.data.data import get_datasets
from src.models import all_model_names, build_model
from src.training.losses import CombinedLoss
from src.training.metrics import compute_epoch_metrics


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("-c", "--config", default=None)
    return p.parse_args()


def run_epoch(model, loader, criterion, optimizer=None, device="cuda"):
    train = optimizer is not None
    model.train(train)

    total_loss, n_batches = 0.0, 0
    totals = {}
    all_probs, all_targets = [], []

    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)

        if train:
            optimizer.zero_grad()
            loss, components, probs = model.training_step(images, masks, criterion)
            loss.backward()
            optimizer.step()
        else:
            with torch.no_grad():
                logits = model(images)
                loss, components = criterion(logits, masks)
                probs = torch.sigmoid(logits)

        total_loss += loss.item()
        for key, value in components.items():
            totals[key] = totals.get(key, 0.0) + value
        n_batches += 1
        all_probs.append(probs.detach().cpu())
        all_targets.append(masks.cpu())

    probs = torch.cat(all_probs).to(device)
    targets = torch.cat(all_targets).to(device)
    epoch_metrics = compute_epoch_metrics(probs, targets)
    components = {key: value / n_batches for key, value in totals.items()}
    return total_loss / n_batches, components, epoch_metrics


def train_model(model_name, train_loader, val_loader, device):
    model = build_model(model_name).to(device)
    criterion = CombinedLoss()
    optimizer = Adam(model.parameters(), lr=config.LR)

    writer = SummaryWriter(os.path.join(config.OUTPUT_DIR, "tensorboard", model_name))
    ckpt_path = os.path.join(config.CHECKPOINT_DIR, f"{model_name}_best.pt")

    print()
    print(f"Treinando {model_name}")
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parametros: {n_params:,} total, {n_trainable:,} trainable")

    best_metric = -float("inf")
    best_epoch = 0
    epochs_since_improve = 0

    for epoch in range(1, config.EPOCHS + 1):
        if hasattr(model, "set_epoch"):
            model.set_epoch(epoch)
        if hasattr(model, "warmup_epochs") and epoch == model.warmup_epochs + 1:
            print(f"Epoch {epoch}: fim do warmup, reiniciando o early stopping")
            best_metric = -float("inf")
            epochs_since_improve = 0

        t0 = time.time()
        train_loss, train_comp, train_metrics = run_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_comp, val_metrics = run_epoch(model, val_loader, criterion, None, device)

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

        extra = "".join(f"{k} {train_comp[k]:.3f}/{val_comp.get(k, 0.0):.3f} | "
                        for k in train_comp if k not in ("bce", "dice"))
        print(
            f"Epoch {epoch:3d}/{config.EPOCHS} | "
            f"loss {train_loss:.3f}/{val_loss:.3f} "
            f"(bce {train_comp['bce']:.3f}/{val_comp['bce']:.3f}, dice {train_comp['dice']:.3f}/{val_comp['dice']:.3f}) | "
            f"{extra}"
            f"f1 {train_metrics['f1']:.3f}/{val_metrics['f1']:.3f} | "
            f"iou {train_metrics['iou']:.3f}/{val_metrics['iou']:.3f} | "
            f"best {config.MONITOR} {best_metric:.3f} | "
            f"{elapsed:.1f}s | {'checkpoint salvo' if improved else '-'}"
        )

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        for key in train_comp:
            writer.add_scalar(f"loss_{key}/train", train_comp[key], epoch)
            writer.add_scalar(f"loss_{key}/val", val_comp.get(key, 0.0), epoch)
        for metric_name in train_metrics:
            writer.add_scalar(f"{metric_name}/train", train_metrics[metric_name], epoch)
            writer.add_scalar(f"{metric_name}/val", val_metrics[metric_name], epoch)

        if epochs_since_improve >= config.PATIENCE:
            print(f"Early stopping: val {config.MONITOR} nao melhorou em {config.PATIENCE} epochs "
                  f"(best {best_metric:.4f} na epoch {best_epoch})")
            break

    print(f"Treino concluido. Best val {config.MONITOR}: {best_metric:.6f} (epoch {best_epoch})")

    model.load_state_dict(torch.load(ckpt_path, map_location=device)["model_state"])
    writer.close()
    return model


def main():
    args = parse_args()
    config.load(args.config)

    config.seed_everything(config.SEED)

    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    print(f"Device: {device}")
    print(f"GPU: {gpu_name}")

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
        if config.DO_TEST:
            threshold, val_f1 = evaluate.optimize_threshold(model, val_loader, device)
            print(f"Best threshold: {threshold:.4f} (val F1 {val_f1:.4f})")
            ckpt_path = os.path.join(config.CHECKPOINT_DIR, f"{name}_best.pt")
            row = evaluate.evaluate_test(model, name, test_loader, device, threshold, save_predictions=True,
                                          ckpt_path=ckpt_path)
            summary_rows.append(row)

    if config.DO_TEST:
        evaluate.write_summary(summary_rows)


if __name__ == "__main__":
    main()
