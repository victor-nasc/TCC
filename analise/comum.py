import json
import os

import numpy as np

R = "/scratch/victornasc/results/samples/"
CACHE = "/scratch/victornasc/results/cache/7cb901169d08/"
OUT = "monografia/resultados/"
FIG = "tcc/modelo-latex/figuras/"

MODELOS = ["deterministic", "mc_dropout", "bnn", "swag", "ssn", "prob_unet"]
NOME = {"deterministic": "Deterministico", "mc_dropout": "MC Dropout", "bnn": "BNN", "swag": "SWAG",
        "ssn": "SSN", "prob_unet": "Prob. U-Net"}
COR = {"deterministic": "#555555", "mc_dropout": "#E69F00", "bnn": "#56B4E9", "swag": "#009E73",
       "ssn": "#0072B2", "prob_unet": "#CC79A7"}
ARQ = {"ssn": "deep_ensemble"}
GFLOPS = {"deterministic": (2.782, 0.0), "mc_dropout": (0.0, 2.782), "bnn": (0.0, 5.564), "swag": (0.0, 2.782),
          "ssn": (2.934, 0.0), "prob_unet": (3.90, 0.0353)}
SUF = "_bce"
EPS = 1e-6


def targets():
    return np.load(R + "targets.npy")[:, 0].astype(np.int8)


def meta(m):
    return json.load(open(R + "%s%s_meta.json" % (ARQ.get(m, m), SUF)))


def point(m):
    return np.load(R + "%s%s_point.npy" % (ARQ.get(m, m), SUF))[:, 0]


def samples(m):
    p = R + "%s%s_samples.npy" % (ARQ.get(m, m), SUF)
    return np.load(p, mmap_mode="r") if os.path.exists(p) else None


def entropia(p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def mapas(m, S=None, bloco=64):
    smp = samples(m)
    N = targets().shape[0]
    if smp is None:
        p = point(m)
        e = entropia(p)
        return {"p": p, "std": e, "ent": e, "alea": e, "mi": np.zeros_like(e)}
    S = smp.shape[0] if S is None else S
    out = {k: np.zeros((N, 64, 64), np.float32) for k in ("p", "std", "ent", "alea", "mi")}
    for i in range(0, N, bloco):
        x = smp[:S, i:i + bloco, 0].astype(np.float32)
        mean = x.mean(0)
        out["p"][i:i + bloco] = mean
        out["std"][i:i + bloco] = x.std(0, ddof=1) if S > 1 else 0.0
        h_mean = entropia(mean)
        h_exp = entropia(x).mean(0)
        out["ent"][i:i + bloco] = h_mean
        out["alea"][i:i + bloco] = h_exp
        out["mi"][i:i + bloco] = h_mean - h_exp
    return out


def mapas_cache(m):
    f = R + "cache_%s%s.npz" % (ARQ.get(m, m), SUF)
    if os.path.exists(f):
        d = np.load(f)
        return {k: d[k] for k in d}
    d = mapas(m)
    np.savez(f, **d)
    return d
