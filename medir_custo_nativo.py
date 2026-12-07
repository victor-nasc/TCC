import argparse
import csv
import os
import time

import numpy as np
import torch
from thop import profile as thop_profile

from evaluate import _bayesian_conv2d_ops
from src import config
from src.models import all_model_names, build_model
from src.models.bayesian_backbone import BayesianConv2d

CONFIGS = ["deterministic", "mc_dropout", "bnn", "swag", "deep_ensemble", "ssn", "prob_unet"]


class _Nativo(torch.nn.Module):

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model.sample_probs(x)


@torch.no_grad()
def _gflops(modulo, x):
    macs, _ = thop_profile(modulo, inputs=(x,), custom_ops={BayesianConv2d: _bayesian_conv2d_ops}, verbose=False)
    return float(macs) / 1e9


@torch.no_grad()
def _ms(fn, x, device, reps=20, warmup=5):
    for _ in range(warmup):
        fn(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="monografia/resultados/custo_nativo.csv")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rows = []
    for nome in CONFIGS:
        config.load("configs/%s.yaml" % nome)
        device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
        nome_cls = all_model_names()[0]
        model = build_model(nome_cls).to(device)
        ckpt = os.path.join(config.CHECKPOINT_DIR, "%s_best.pt" % nome_cls)
        model.load_state_dict(torch.load(ckpt, map_location=device)["model_state"])
        model.eval()
        x = torch.zeros(1, len(config.INPUT_FEATURES), config.IMAGE_SIZE, config.IMAGE_SIZE, device=device)
        row = {"config": nome, "forward_gflops": _gflops(model, x), "forward_ms": _ms(model, x, device)}
        if hasattr(model, "sample_probs"):
            nat = _Nativo(model)
            row["nativo_gflops"] = _gflops(nat, x)
            row["nativo_ms"] = _ms(model.sample_probs, x, device)
            s = model.sample_probs(x)
            row["amostras"] = int(s.shape[0])
        else:
            row["nativo_gflops"], row["nativo_ms"], row["amostras"] = row["forward_gflops"], row["forward_ms"], 1
        print(row)
        rows.append(row)
        del model
        torch.cuda.empty_cache()
    with open(args.out, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
