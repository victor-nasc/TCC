import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Polygon

from analise import comum as C
from analise.e_analises import salva_fig

VERDE = "#00D000"
CANAIS = [(0, "viridis"), (8, "YlGn"), (2, "cividis")]


def _norm(a):
    a = a.astype(float)
    return (a - a.min()) / (np.ptp(a) + 1e-9)


def _borda(ax, lw=1.2):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(lw)
        s.set_color("black")


def _contorno(ax, mask, cor=VERDE, lw=1.1):
    from matplotlib.collections import LineCollection
    m = np.pad(mask.astype(bool), 1)
    segs = []
    for r, c in zip(*np.where(mask)):
        rr, cc = r + 1, c + 1
        if not m[rr - 1, cc]: segs.append([(c - .5, r - .5), (c + .5, r - .5)])
        if not m[rr + 1, cc]: segs.append([(c - .5, r + .5), (c + .5, r + .5)])
        if not m[rr, cc - 1]: segs.append([(c - .5, r - .5), (c - .5, r + .5)])
        if not m[rr, cc + 1]: segs.append([(c + .5, r - .5), (c + .5, r + .5)])
    ax.add_collection(LineCollection(segs, colors=cor, linewidths=lw, capstyle="round", zorder=5))


def visao_geral(i=473):
    y = C.targets()
    X = np.load(C.CACHE + "dataset_cache_v2_test.npz")["X"]
    m = C.mapas_cache("ssn")
    thr = C.meta("ssn")["threshold"]
    pred = (m["p"][i] > thr)
    std = m["std"][i]
    fogo = (y[i] == 1)
    vmax = float(np.ceil(std.max() * 20) / 20)

    fig = plt.figure(figsize=(7.6, 2.5))
    tile = 0.30
    h = tile * 7.6 / 2.5
    x0, y0, dx, dy = 0.015, 0.14, 0.018, 0.045
    n = len(CANAIS) + 1
    for k in range(n):
        ax = fig.add_axes([x0 + (n - 1 - k) * dx * -1 + (n - 1) * dx, y0 + (n - 1 - k) * dy, tile * 0.62, h * 0.62])
        if k == n - 1:
            ax.imshow(_norm(X[i, 0]), cmap="Greys", vmin=0, vmax=1.3)
            f = X[i, 11]
            ax.imshow(np.ma.masked_where(f < 0.5, f), cmap=ListedColormap([VERDE]), vmin=0, vmax=1)
        else:
            ch, cm = CANAIS[k]
            ax.imshow(_norm(X[i, ch]), cmap=cm)
        _borda(ax)
        ax.set_zorder(k)
    fig.text(x0 + 0.095, 0.03, r"Entrada: 12 canais do dia $t$", ha="center", fontsize=8.5)
    am = fig.add_axes([0.33, 0.22, 0.17, 0.62])
    am.set_xlim(0, 1)
    am.set_ylim(0, 1)
    am.axis("off")
    am.add_patch(Polygon([[0.0, 1.0], [1.0, 0.72], [1.0, 0.28], [0.0, 0.0]], closed=True, fc="#3A3A3A", ec="black", lw=1.2))
    am.text(0.52, 0.5, "Modelo", color="white", fontsize=11, fontweight="bold", ha="center", va="center")
    ap = fig.add_axes([0.575, 0.2, 0.185, 0.185 * 7.6 / 2.5])
    ap.imshow(pred, cmap=ListedColormap(["#000000", VERDE]), vmin=0, vmax=1)
    _borda(ap)
    ap.set_title("Previsao", fontsize=9.5, pad=4)
    au = fig.add_axes([0.78, 0.2, 0.185, 0.185 * 7.6 / 2.5])
    im = au.imshow(std, cmap="plasma", vmin=0, vmax=vmax)
    _contorno(au, fogo)
    _borda(au)
    au.set_title("Incerteza", fontsize=9.5, pad=4)
    au.plot([48, 58], [59, 59], color="white", lw=2)
    au.text(53, 56.5, "10 km", color="white", fontsize=6.5, ha="center", va="bottom")
    cax = fig.add_axes([0.968, 0.2, 0.012, 0.185 * 7.6 / 2.5])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=6)
    fig.text(0.72, 0.03, r"Dia $t+1$", ha="center", fontsize=8.5)
    salva_fig(fig, "visao-geral")


if __name__ == "__main__":
    visao_geral(int(sys.argv[1]) if len(sys.argv) > 1 else 473)
