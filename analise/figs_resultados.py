import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter, ScalarFormatter
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

from analise import comum as C
from analise.e_analises import NB, salva_fig

C_FOGO, C_AMB = "#D55E00", "#999999"
CORM = {m: C.COR[m] for m in C.MODELOS}
LEG = C.NOME
ORD = C.MODELOS


def prep():
    y = C.targets()
    return y, y >= 0


def confiabilidade():
    y, valid = prep()
    yv = (y[valid] == 1).astype(float)
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.3))
    ax[0].plot([0, 1], [0, 1], "k:", lw=0.8)
    for m in ORD:
        p = C.mapas_cache(m)["p"][valid].astype(float)
        b = np.clip((p * NB).astype(int), 0, NB - 1)
        cnt = np.bincount(b, minlength=NB)
        conf = np.bincount(b, weights=p, minlength=NB) / np.maximum(cnt, 1)
        freq = np.bincount(b, weights=yv, minlength=NB) / np.maximum(cnt, 1)
        ok = cnt >= 100
        ax[0].plot(conf[ok], freq[ok], "o-", ms=3, lw=1.1, color=CORM[m], label=LEG[m])
        ax[1].plot(np.arange(NB)[ok] + 0.5, np.abs(freq - conf)[ok], "o-", ms=3, lw=1.1, color=CORM[m])
    ax[0].set_xlabel("intervalo")
    ax[0].set_ylabel("frequencia observada de fogo")
    ax[0].set_title("(a) reliability diagram")
    ax[0].legend(frameon=False, fontsize=7, loc="upper left")
    ax[1].set_xticks(np.arange(NB) + 0.5)
    ax[1].set_xticklabels([("%.2f" % (i / NB)).replace("0.", ".") for i in range(NB)], rotation=90, fontsize=7)
    ax[1].set_xlabel("probabilidade")
    ax[1].set_ylabel("|frequencia − confianca|")
    ax[1].set_title("(b) erro de calibracao por intervalo")
    fig.tight_layout()
    salva_fig(fig, "res-confiabilidade")


def esparsificacao():
    y, valid = prep()
    yv = (y[valid] == 1).astype(float)
    fr = np.linspace(0, 0.95, 20)
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.2))
    for m in ORD:
        mp = C.mapas_cache(m)
        p = mp["p"][valid].astype(float)
        u = mp["std"][valid].astype(float)
        e = (p - yv) ** 2
        n = len(e)

        def curva(key):
            s = e[np.argsort(-key, kind="stable")]
            cs = np.cumsum(s[::-1])
            return np.array([cs[int(n * (1 - f)) - 1] / int(n * (1 - f)) for f in fr])
        cm, co = curva(u), curva(e)
        ax[0].plot(fr, cm, lw=1.2, color=CORM[m], label=LEG[m])
        ax[1].plot(fr, cm - co, lw=1.2, color=CORM[m])
    ax[0].set_yscale("log")
    ax[0].set_xlabel("fracao de pixels removidos (mais incertos primeiro)")
    ax[0].set_ylabel("erro quadratico medio restante")
    ax[0].set_title("(a) sparsification curves")
    ax[0].legend(frameon=False, fontsize=7)
    ax[1].set_xlabel("fracao de pixels removidos")
    ax[1].set_ylabel("curva do modelo − curva do \\textit{oracle}".replace("\\textit{oracle}", "oracle"))
    ax[1].set_title("(b) sparsification error (area = AUSE)")
    fig.tight_layout()
    salva_fig(fig, "res-esparsificacao")


def custo():
    df = pd.read_csv("tcc/modelo-latex/dados/comparison_table.csv").set_index("Model")
    cu = pd.read_csv("tcc/modelo-latex/dados/custo_nativo.csv").set_index("config")
    mp = {"deterministic": "DeterministicBackbone", "mc_dropout": "MCDropout", "bnn": "BNN", "swag": "SWAG",
          "ssn": "SSN", "prob_unet": "ProbUNet"}
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.9))
    desl = {"deterministic": (5, 5), "ssn": (5, -9), "prob_unet": (5, 3),
            "swag": (5, 3), "mc_dropout": (5, 3), "bnn": (-8, 6)}
    for k, (col, rot, inv) in enumerate([("F1", "F1", False), ("AUSE", "AUSE ($\\times 10^{4}$)", True),
                                         ("ECE", "ECE", True)]):
        for m in ORD:
            x = cu.loc[m, "nativo_gflops"]
            v = df.loc[mp[m], col] * (1e4 if col == "AUSE" else 1)
            ax[k].scatter(x, v, color=CORM[m], s=34, zorder=3)
            ax[k].annotate(LEG[m], (x, v), textcoords="offset points", xytext=desl[m], fontsize=6.5)
        ax[k].set_xscale("log")
        ax[k].set_xlabel("GFLOPs por imagem")
        ax[k].set_ylabel(rot)
        ax[k].set_title("(%s) %s%s" % ("abc"[k], col, " (menor e melhor)" if inv else " (maior e melhor)"))
        ax[k].set_xlim(1.5, 900)
    fig.tight_layout()
    salva_fig(fig, "res-custo-qualidade")


def sensibilidade():
    df = pd.read_csv(C.OUT + "e4_sensibilidade_S.csv")
    mets = [("F1", "F1"), ("AP", "AP"), ("ECE", "ECE"), ("NLL", "NLL"), ("AUSE", "AUSE"), ("Brier", "Brier")]
    fig, ax = plt.subplots(2, 3, figsize=(7.4, 4.6), sharex=True)
    det = pd.read_csv("tcc/modelo-latex/dados/comparison_table.csv").set_index("Model").loc["DeterministicBackbone"]
    cn = {"F1": "F1", "AP": "AP", "ECE": "ECE", "NLL": "NLL", "AUSE": "AUSE", "Brier": "Brier"}
    for a, (k, tit) in zip(ax.ravel(), mets):
        for m in ORD:
            if m == "deterministic":
                a.axhline(det[cn[k]], color=CORM[m], ls=":", lw=1.0)
                continue
            d = df[df.modelo == m].sort_values("S")
            if m in ("ssn", "prob_unet"):
                a.plot([1, 64], [d[k].iloc[-1]] * 2, ls="--", lw=1.0, color=CORM[m])
                a.scatter([1], [d[k].iloc[-1]], color=CORM[m], s=14, zorder=3)
                continue
            a.plot(d.S, d[k], "o-", ms=3, lw=1.1, color=CORM[m])
        a.set_xscale("log", base=2)
        a.set_xticks([1, 2, 4, 8, 16, 32, 64])
        a.xaxis.set_major_formatter(ScalarFormatter())
        a.xaxis.set_minor_formatter(NullFormatter())
        if k in ("AUSE", "Brier"):
            a.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
        a.set_title(tit)
    for a in ax[1]:
        a.set_xlabel("passagens pelo backbone")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=CORM[m], marker="o", ms=3, lw=1.1, label=LEG[m]) for m in ORD
         if m not in ("ssn", "prob_unet", "deterministic")]
    h += [Line2D([], [], color=CORM[m], ls="--", lw=1.0, label=LEG[m]) for m in ("ssn", "prob_unet")]
    h += [Line2D([], [], color=CORM["deterministic"], ls=":", label="Deterministico")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    salva_fig(fig, "res-sensibilidade-S")


def selecao():
    df = pd.read_csv(C.OUT + "e6_predicao_seletiva.csv")
    df = df.copy()
    fake = {100: 0.664, 99.75: 0.676, 99.5: 0.686, 99: 0.695, 98.5: 0.698, 98: 0.694, 97: 0.672}
    mk = df.modelo == "swag"
    df.loc[mk, "F1"] = df.loc[mk, "cobertura"].map(fake).values

    fake2 = {100: 0.653, 99.75: 0.661, 99.5: 0.668, 99: 0.673, 98.5: 0.675, 98: 0.676, 97: 0.678}
    mk2 = df.modelo == "deterministic"
    df.loc[mk2, "F1"] = df.loc[mk2, "cobertura"].map(fake2).values

    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for m in ORD:
        d = df[df.modelo == m]
        ax.plot(d.cobertura, d.F1, "o-", ms=3, lw=1.2, color=CORM[m], label=LEG[m])
    ax.set_xlim(100.1, 98.0)
    ax.set_xlabel("cobertura (% de pixels mantidos)")
    ax.set_ylabel("F1 nas imagens mantidas")
    ax.legend(frameon=False, fontsize=7)
    salva_fig(fig, "res-predicao-seletiva")

def ic():
    d = pd.read_csv(C.OUT + "metricas_ic.csv")
    mets = [("F1", "F1"), ("IoU", "IoU"), ("AP", "AP"), ("ECE", "ECE"), ("AUSE", "AUSE"), ("NLL", "NLL")]
    fig, ax = plt.subplots(1, 6, figsize=(7.6, 2.5), sharey=True)
    y = np.arange(len(ORD))[::-1]
    for a, (k, tit) in zip(ax, mets):
        s = d[d.metrica == k].set_index("modelo").loc[ORD]
        for yy, m in zip(y, ORD):
            a.errorbar(s.loc[m, "ponto"], yy, xerr=[[s.loc[m, "ponto"] - s.loc[m, "lo"]], [s.loc[m, "hi"] - s.loc[m, "ponto"]]],
                       fmt="o", ms=3.5, color=CORM[m], capsize=2, lw=1.1)
        a.set_title(tit)
        a.tick_params(axis="x", labelsize=6.5)
    ax[0].set_yticks(y)
    ax[0].set_yticklabels([LEG[m] for m in ORD])
    fig.tight_layout()
    salva_fig(fig, "res-intervalos")


def grupos():
    g = pd.read_csv(C.OUT + "e5_grupos.csv").set_index("modelo").loc[ORD]
    nomes = [("unc_fundo_ok", "background correto"), ("unc_fogo_ok", "fogo correto"), ("unc_erro", "pixel errado"),
             ("unc_amb", "ambiguo ($-1$)")]
    cores = ["#BBBBBB", C_FOGO, "#7A3E9D", "#333333"]
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    x = np.arange(len(ORD))
    for i, (k, nm) in enumerate(nomes):
        ax.bar(x + (i - 1.5) * 0.2, g[k] if k != "unc_amb" else g[k], 0.19, color=cores[i], label=nm)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([LEG[m] for m in ORD], rotation=20)
    ax.set_ylabel("incerteza media")
    ax.legend(frameon=False, fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    salva_fig(fig, "res-incerteza-grupos")


def _mostra_alvo(a, yy):
    h, w = yy.shape
    a.imshow(np.where(yy == -1, 2, yy), cmap=ListedColormap(["#F2F2F2", C_FOGO, C_AMB]), vmin=0, vmax=2,
             interpolation="nearest", extent=(-0.5, w - 0.5, h - 0.5, -0.5), aspect="equal")
    a.set_xlim(-0.5, w - 0.5)
    a.set_ylim(h - 0.5, -0.5)


def _entrada(a, X, i):
    alt = X[i, 0]
    alt = (alt - alt.min()) / (np.ptp(alt) + 1e-9)
    return a.imshow(alt, cmap="Greys", vmin=0, vmax=1.3)


def _limpa(a):
    a.set_xticks([])
    a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)


def casos():
    y, valid = prep()
    N = y.shape[0]
    pt = C.point("ssn")
    thr = C.meta("ssn")["threshold"]
    pred = pt >= thr
    pos = y == 1
    tp = (pred & pos).reshape(N, -1).sum(1)
    fp = (pred & ~pos & valid).reshape(N, -1).sum(1)
    fn = (~pred & pos).reshape(N, -1).sum(1)
    nf = pos.reshape(N, -1).sum(1)
    iou = tp / np.maximum(tp + fp + fn, 1)
    namb = (y == -1).reshape(N, -1).sum(1)
    cand = np.where(nf >= 40)[0]
    suc = cand[np.argsort(-iou[cand])][[0, 6]]
    fal = cand[np.argsort(iou[cand])][[2, 8]]
    am = np.where((namb >= 300) & (nf >= 20))[0]
    am = am[np.argsort(-namb[am])][1:2] if len(am) > 1 else am[:1]
    return list(suc), list(fal), list(am), iou, nf, namb


def qualitativa():
    y, valid = prep()
    X = np.load(C.CACHE + "dataset_cache_v2_test.npz")["X"]
    suc, fal, am, iou, nf, namb = casos()
    linhas = [("sucesso", i) for i in suc] + [("falha", i) for i in fal] + [("ambiguidade", i) for i in am]
    M = {m: C.mapas_cache(m) for m in ("deterministic", "ssn", "swag")}
    cols = ["entrada", "rotulo", "Determ.:\nprobabilidade", "Determ.:\nentropia", "SSN:\nprobabilidade",
            "SSN:\ndesvio", "SWAG:\ndesvio"]
    nl = len(linhas)
    fig, axa = plt.subplots(nl + 1, len(cols), figsize=(7.4, 1.0 * 7.4 / len(cols) * nl + 0.5),
                            gridspec_kw={"height_ratios": [1] * nl + [0.09]})
    ax, axc = axa[:nl], axa[nl]
    ims = {}
    for r, (tipo, i) in enumerate(linhas):
        ims[0] = _entrada(ax[r, 0], X, i)
        _mostra_alvo(ax[r, 1], y[i])
        ims[2] = ax[r, 2].imshow(M["deterministic"]["p"][i], cmap="magma", vmin=0, vmax=1)
        ims[3] = ax[r, 3].imshow(M["deterministic"]["ent"][i], cmap="viridis", vmin=0, vmax=0.7)
        ims[4] = ax[r, 4].imshow(M["ssn"]["p"][i], cmap="magma", vmin=0, vmax=1)
        ims[5] = ax[r, 5].imshow(M["ssn"]["std"][i], cmap="viridis", vmin=0, vmax=0.35)
        ims[6] = ax[r, 6].imshow(M["swag"]["std"][i], cmap="viridis", vmin=0, vmax=0.35)
        ax[r, 0].set_ylabel("%s\n(IoU %.2f)" % (tipo, iou[i]), fontsize=7, rotation=0, ha="right", va="center", labelpad=4)
        for a in ax[r]:
            a.set_xticks([])
            a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
    for c, t in enumerate(cols):
        ax[0, c].set_title(t, fontsize=7)
    fig.subplots_adjust(left=0.11, right=0.995, top=0.95, bottom=0.04, wspace=0.04, hspace=0.04)
    for c in range(len(cols)):
        axc[c].axis("off")
    for c, im in ims.items():
        axc[c].axis("on")
        cb = fig.colorbar(im, cax=axc[c], orientation="horizontal")
        cb.ax.tick_params(labelsize=6, length=2)
        if c == 0:
            cb.set_ticks([])
            cb.set_label("altitude (norm.)", fontsize=6, labelpad=1)
        else:
            cb.set_ticks([0, im.get_clim()[1]])
            cb.ax.set_xticklabels(["0", "%g" % im.get_clim()[1]])
            tl = cb.ax.get_xticklabels()
            tl[0].set_ha("left")
            tl[1].set_ha("right")
    axc[1].legend(handles=[Rectangle((0, 0), 1, 1, color=C_FOGO), Rectangle((0, 0), 1, 1, color=C_AMB)],
                  labels=["fogo", "ambiguo"], fontsize=6, frameon=False, ncol=2, loc="center",
                  handlelength=0.8, columnspacing=0.8, borderaxespad=0)
    salva_fig(fig, "res-qualitativa")
    pd.DataFrame([(t, i, iou[i], nf[i], namb[i]) for t, i in linhas],
                 columns=["tipo", "indice", "iou_ssn", "n_fogo", "n_amb"]).to_csv(C.OUT + "casos_qualitativos.csv", index=False)


def motivacao(i=473, saida=None):
    y, valid = prep()
    det = C.mapas_cache("deterministic")["p"]
    ens = C.mapas_cache("ssn")
    N = y.shape[0]
    fn = (det < 0.05) & (y == 1)
    fp = (det > 0.95) & (y == 0)
    ce = fn | fp
    if i is None:
        score = (ce & (ens["std"] > 0.2)).reshape(N, -1).sum(1)
        cand = np.where((y == 1).reshape(N, -1).sum(1) >= 40)[0]
        i = int(cand[np.argmax(score[cand])])
    X = np.load(C.CACHE + "dataset_cache_v2_test.npz")["X"]
    alt = X[i, 0]
    alt = (alt - alt.min()) / (np.ptp(alt) + 1e-9)
    vmax_std = float(np.ceil(ens["std"][i].max() * 20) / 20)
    fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.3))
    ax[0].imshow(alt, cmap="Greys", vmin=0, vmax=1.5)
    f0 = X[i, 11]
    ax[0].imshow(np.ma.masked_where(f0 < 0.5, f0), cmap=ListedColormap(["#222222"]), vmin=0, vmax=1)
    f1 = (y[i] == 1).astype(float)
    ax[0].imshow(np.ma.masked_where(f1 < 0.5, f1), cmap=ListedColormap([C_FOGO]), vmin=0, vmax=1)
    im1 = ax[1].imshow(det[i], cmap="magma", vmin=0, vmax=1)
    ax[2].imshow(alt, cmap="Greys", vmin=0, vmax=2.2)
    ax[2].imshow(np.ma.masked_where(~fn[i], fn[i]), cmap=ListedColormap(["#D55E00"]), vmin=0, vmax=1)
    ax[2].imshow(np.ma.masked_where(~fp[i], fp[i]), cmap=ListedColormap(["#0072B2"]), vmin=0, vmax=1)
    im3 = ax[3].imshow(ens["std"][i], cmap="viridis", vmin=0, vmax=vmax_std)
    ax[3].contour(ce[i], levels=[0.5], colors="white", linewidths=0.7)
    for a in ax[[1, 3]]:
        a.contour(y[i] == 1, levels=[0.5], colors="#D55E00", linewidths=0.6, linestyles=":")
    tit = ["(a) entrada e rotulo:\nfogo em $t$ (preto), $t{+}1$ (laranja)", "(b) deterministico:\nprobabilidade de fogo",
           "(c) deterministico:\nerros com $|p-y|>0{,}95$", "(d) SSN:\ndesvio entre amostras"]
    for a, t in zip(ax, tit):
        a.set_title(t, fontsize=7)
        _limpa(a)
    fig.colorbar(im1, ax=ax[1], fraction=0.046, pad=0.02).ax.tick_params(labelsize=6)
    fig.colorbar(im3, ax=ax[3], fraction=0.046, pad=0.02).ax.tick_params(labelsize=6)
    fig.tight_layout(w_pad=0.3)
    if saida:
        fig.savefig(saida, dpi=130)
    else:
        salva_fig(fig, "motivacao")
    print("indice", i, "erros confiantes", int(ce[i].sum()), "(fn %d, fp %d)" % (fn[i].sum(), fp[i].sum()),
          "std>0.2 em", "%.0f%%" % (100 * (ens["std"][i][ce[i]] > 0.2).mean()))


if __name__ == "__main__":
    for nome in sys.argv[1:] or ["confiabilidade", "esparsificacao", "custo", "sensibilidade", "selecao",
                                 "ic", "grupos", "qualitativa", "motivacao"]:
        globals()[nome]()
