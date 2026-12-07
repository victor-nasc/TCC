import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from analise.e_analises import salva_fig
from src import config
from src.data.data import get_datasets
from src.models import all_model_names, build_model


@torch.no_grad()
def main(idx):
    config.load("configs/experimentos/ssn_bce.yaml")
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    _, _, test_ds = get_datasets()
    cls = all_model_names()[0]
    model = build_model(cls).to(device)
    model.load_state_dict(torch.load(os.path.join(config.CHECKPOINT_DIR, "%s_best.pt" % cls), map_location=device)["model_state"])
    model.eval()
    x, y = test_ds[idx]
    mean, log_diag, factor = model._params(x[None].to(device))
    torch.manual_seed(3)
    S = 3
    full = model._sample(mean, log_diag, factor, S)[:, 0, 0].cpu().numpy()
    std = (torch.exp(log_diag) + model.epsilon).sqrt()
    only_d = (mean + std * torch.randn(S, *mean.shape, device=device)[:, 0:1].squeeze(1))[:, 0].cpu().numpy() if False else None
    eps = torch.randn(S, *mean.shape[1:], device=device)
    only_d = (mean[0] + std[0] * eps).cpu().numpy()[:, 0]
    mu = mean[0, 0].cpu().numpy()
    sd_diag = std[0, 0].cpu().numpy()
    sd_rank = factor[0, :, 0].pow(2).sum(0).sqrt().cpu().numpy()
    print("desvio medio (logit): diagonal %.4f  baixo posto %.4f  | |mu| medio %.3f" % (sd_diag.mean(), sd_rank.mean(), np.abs(mu).mean()))
    print("razao de variancia baixo posto / total: %.3f" % (np.mean(sd_rank ** 2 / (sd_rank ** 2 + sd_diag ** 2))))
    sig = lambda z: 1 / (1 + np.exp(-z))
    dev_full, dev_d = full - mu, only_d - mu
    lim = max(np.abs(dev_full).max(), np.abs(dev_d).max())
    fig, ax = plt.subplots(2, 5, figsize=(7.4, 3.3), constrained_layout=True)
    ax[0, 0].imshow(sig(mu), cmap="magma", vmin=0, vmax=1)
    ax[0, 0].set_title("$\\sigma(\\mu_\\ell)$", fontsize=8)
    ax[1, 0].imshow(np.where(y[0].numpy() == -1, 2, y[0].numpy()), cmap=matplotlib.colors.ListedColormap(["#F2F2F2", "#D55E00", "#999999"]), vmin=0, vmax=2)
    ax[1, 0].set_title("rotulo", fontsize=8)
    for k in range(S):
        im = ax[0, k + 1].imshow(dev_full[k], cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax[1, k + 1].imshow(dev_d[k], cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax[0, k + 1].set_title("amostra %d" % (k + 1), fontsize=8)
    ax[0, 4].imshow(sd_rank, cmap="viridis")
    ax[0, 4].set_title("desvio do termo $P$", fontsize=8)
    ax[1, 4].imshow(sd_diag, cmap="viridis")
    ax[1, 4].set_title("desvio do termo $D$", fontsize=8)
    ax[0, 1].set_ylabel("$D$ e $PP^{\\top}$", fontsize=8)
    ax[1, 1].set_ylabel("so $D$", fontsize=8)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
    fig.colorbar(im, ax=ax[:, 3], location="right", fraction=0.12, pad=0.02, label="amostra $-\\mu_\\ell$ (logit)").ax.tick_params(labelsize=6)
    salva_fig(fig, "ssn-real")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
