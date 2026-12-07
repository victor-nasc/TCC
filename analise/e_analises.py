import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from analise import comum as C

TAB = "tcc/modelo-latex/conteudo/tabelas/"
NB = 15
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42})


def fmt(v, casas=3):
    t = "%.*f" % (casas, v)
    if t.startswith("-") and float(t) == 0:
        t = t[1:]
    return t.replace("-", "$-$").replace(".", "{,}")


def salva_fig(fig, nome):
    fig.savefig(C.FIG + nome + ".pdf")
    plt.close(fig)
    print("ok", nome, flush=True)


def prep():
    y = C.targets()
    return y, y >= 0


def e3():
    y, valid = prep()
    linhas = []
    for m in C.MODELOS:
        mp = C.mapas_cache(m)
        grupos = {"valid": valid, "fogo": y == 1, "fundo": y == 0, "amb": y == -1}
        r = {"modelo": m}
        for g, mk in grupos.items():
            for k in ("ent", "alea", "mi", "std"):
                r["%s_%s" % (k, g)] = float(mp[k][mk].mean())
        linhas.append(r)
    df = pd.DataFrame(linhas)
    df.to_csv(C.OUT + "e3_decomposicao.csv", index=False)
    t = []
    t.append("% Gerado por analise/e_analises.py; nao editar a mao.")
    t.append("\\begin{table}[htb]\n  \\centering")
    t.append("  \\caption{Decomposicao da incerteza preditiva (Equacao~\\ref{eq:decomposicao}), media sobre os "
             "pixels validos do conjunto de teste. Para o deterministico, so ha a entropia da saida unica, "
             "que e toda tratada como aleatoria.}")
    t.append("  \\label{tab:decomposicao}\n  \\small")
    t.append("  \\begin{tabular}{@{}lrrrr@{}}\n    \\toprule")
    t.append("    Metodo & Total ($\\times 10^{3}$) & Aleatoria ($\\times 10^{3}$) & "
             "Epistemica ($\\times 10^{3}$) & Epistemica / total \\\\\n    \\midrule")
    for _, r in df.iterrows():
        raz = r.mi_valid / r.ent_valid if r.ent_valid > 0 else 0
        t.append("    %s & %s & %s & %s & %s\\%% \\\\" % (
            {"deterministic": "Deterministico", "mc_dropout": "MC Dropout", "bnn": "BNN", "swag": "SWAG",
             "ssn": "SSN", "prob_unet": "Prob. U-Net"}[r.modelo],
            fmt(1e3 * r.ent_valid, 2), fmt(1e3 * r.alea_valid, 2), fmt(1e3 * r.mi_valid, 2),
            fmt(100 * raz, 1)))
    t.append("    \\bottomrule\n  \\end{tabular}\n\\end{table}")
    open(TAB + "tab_decomposicao.tex", "w").write("\n".join(t) + "\n")
    print(df.round(5).to_string())


def ece_macro(p, y):
    b = np.clip((p * NB).astype(np.int64), 0, NB - 1)
    cnt = np.bincount(b, minlength=NB).astype(float)
    sy = np.bincount(b, weights=y, minlength=NB)
    sp = np.bincount(b, weights=p, minlength=NB)
    ok = cnt > 0
    return float(np.mean(np.abs(sy[ok] / cnt[ok] - sp[ok] / cnt[ok])))


def ause(p, y, u):
    e = (p - y) ** 2
    n = len(e)
    fr = np.linspace(0, 0.95, 20)
    ks = [int(n * (1 - f)) for f in fr]

    def curva(key):
        s = e[np.argsort(-key, kind="stable")]
        cs = np.cumsum(s[::-1])
        return np.array([cs[k - 1] / k if k > 0 else 0.0 for k in ks])
    return float(np.mean(np.abs(curva(u) - curva(e))))


SLIST = [1, 2, 4, 5, 8, 16, 32, 64]


def e4():
    y, valid = prep()
    yv = (y[valid] == 1).astype(np.float64)
    N = y.shape[0]
    linhas = []
    for m in C.MODELOS:
        smp = C.samples(m)
        if smp is None:
            continue
        thr = C.meta(m)["threshold"]
        Smax = smp.shape[0]
        lista = [s for s in SLIST if s <= Smax]
        P = {s: np.zeros((N, 64, 64), np.float32) for s in lista}
        U = {s: np.zeros((N, 64, 64), np.float32) for s in lista}
        for i in range(0, N, 64):
            x = np.asarray(smp[:, i:i + 64, 0], dtype=np.float32)
            for s in lista:
                P[s][i:i + 64] = x[:s].mean(0)
                U[s][i:i + 64] = x[:s].std(0, ddof=1) if s > 1 else 0
        for s in lista:
            p = P[s][valid].astype(np.float64)
            pred = p >= thr
            tp, fp, fn = (pred & (yv == 1)).sum(), (pred & (yv == 0)).sum(), (~pred & (yv == 1)).sum()
            r = dict(modelo=m, S=s, F1=2 * tp / (2 * tp + fp + fn), IoU=tp / (tp + fp + fn),
                     AP=average_precision_score(yv, p), ECE=ece_macro(p, yv),
                     Brier=float(np.mean((p - yv) ** 2)),
                     NLL=float(np.mean(-(yv * np.log(np.clip(p, 1e-6, 1)) + (1 - yv) * np.log(np.clip(1 - p, 1e-6, 1))))),
                     AUSE=ause(p, yv, U[s][valid].astype(np.float64)) if s > 1 else np.nan)
            linhas.append(r)
        print("ok", m, flush=True)
    df = pd.DataFrame(linhas)
    df.to_csv(C.OUT + "e4_sensibilidade_S.csv", index=False)
    print(df.round(4).to_string())


def e5():
    y, valid = prep()
    amb = (y == -1).reshape(-1)
    N = y.shape[0]
    X = np.load(C.CACHE + "dataset_cache_v2_test.npz")["X"]
    n_amb = (y == -1).reshape(N, -1).sum(1)
    n_fogo = (y == 1).reshape(N, -1).sum(1)
    ctx = dict(frac_imgs_com_amb=float((n_amb > 0).mean()),
               frac_amb_em_10pct_imgs=float(np.sort(n_amb)[-int(N * .1):].sum() / n_amb.sum()),
               frac_amb_em_imgs_sem_fogo=float(n_amb[n_fogo == 0].sum() / n_amb.sum()),
               frac_pix_amb=float(amb.mean()))
    from scipy.ndimage import distance_transform_edt
    pf = X[:, 11] == 1
    dist = np.stack([distance_transform_edt(~pf[i]) if pf[i].any() else np.full((64, 64), 64.0)
                     for i in range(N)]).astype(np.float32)
    ctx["dist_media_amb"] = float(dist[y == -1].mean())
    ctx["dist_media_fundo"] = float(dist[y == 0].mean())
    ctx["dist_media_fogo"] = float(dist[y == 1].mean())
    json.dump(ctx, open(C.OUT + "e5_contexto.json", "w"), indent=1)
    print(ctx)

    linhas = []
    for m in C.MODELOS:
        mp = C.mapas_cache(m)
        thr = C.meta(m)["threshold"]
        p = mp["p"]
        correto = ((p >= thr) == (y == 1)).reshape(-1)
        scores = {"desvio": mp["std"], "entropia": mp["ent"], "info. mutua": mp["mi"], "aleatoria": mp["alea"],
                  "probabilidade": mp["p"], "distancia ao fogo": -dist}
        if m == "deterministic":
            scores = {"entropia": mp["ent"], "probabilidade": mp["p"], "distancia ao fogo": -dist}
        for nome, sc in scores.items():
            s = sc.reshape(-1).astype(np.float64)
            r = dict(modelo=m, score=nome)
            keep = amb | correto
            r["auroc_filtro"] = roc_auc_score(amb[keep], s[keep])
            keep2 = amb | valid.reshape(-1)
            r["auroc_sem_filtro"] = roc_auc_score(amb[keep2], s[keep2])
            keep3 = amb | (correto & (y == 0).reshape(-1))
            r["auroc_so_fundo"] = roc_auc_score(amb[keep3], s[keep3])
            linhas.append(r)
        print("ok", m, flush=True)
    grupos = []
    for m in C.MODELOS:
        mp = C.mapas_cache(m)
        thr = C.meta(m)["threshold"]
        p = mp["p"]
        correto = (p >= thr) == (y == 1)
        g = dict(modelo=m,
                 unc_amb=float(mp["std"][y == -1].mean()), unc_fundo_ok=float(mp["std"][correto & (y == 0)].mean()),
                 unc_fogo_ok=float(mp["std"][correto & (y == 1)].mean()),
                 unc_erro=float(mp["std"][(~correto) & valid].mean()),
                 ent_amb=float(mp["ent"][y == -1].mean()), ent_fundo_ok=float(mp["ent"][correto & (y == 0)].mean()),
                 ent_fogo_ok=float(mp["ent"][correto & (y == 1)].mean()),
                 ent_erro=float(mp["ent"][(~correto) & valid].mean()),
                 p_amb_baixa=float((p[y == -1] < 0.01).mean()), p_fundo_baixa=float((p[y == 0] < 0.01).mean()))
        grupos.append(g)
    pd.DataFrame(linhas).to_csv(C.OUT + "e5_auroc_scores.csv", index=False)
    pd.DataFrame(grupos).to_csv(C.OUT + "e5_grupos.csv", index=False)
    print(pd.DataFrame(linhas).round(3).to_string())
    print(pd.DataFrame(grupos).round(4).to_string())


COBS = [100, 99.75, 99.5, 99, 98.5, 98, 97]


def e6():
    y, valid = prep()
    pos = (y == 1)[valid]
    linhas = []
    for m in C.MODELOS:
        mp = C.mapas_cache(m)
        pt = C.point(m)[valid]
        thr = C.meta(m)["threshold"]
        pred = pt >= thr
        u = mp["std"][valid].astype(np.float64)
        o = np.argsort(u, kind="stable")
        tp = np.cumsum((pred & pos)[o])
        fp = np.cumsum((pred & ~pos)[o])
        fn = np.cumsum((~pred & pos)[o])
        n = len(o)
        err_tot, fogo_tot = fp[-1] + fn[-1], pos.sum()
        for c in COBS:
            k = int(round(n * c / 100))
            f1 = 2 * tp[k - 1] / (2 * tp[k - 1] + fp[k - 1] + fn[k - 1])
            linhas.append(dict(modelo=m, cobertura=c, F1=f1,
                               erros_rejeitados=1 - (fp[k - 1] + fn[k - 1]) / err_tot,
                               fogo_rejeitado=1 - (tp[k - 1] + fn[k - 1]) / fogo_tot))
    df = pd.DataFrame(linhas)
    df.to_csv(C.OUT + "e6_predicao_seletiva.csv", index=False)
    for c in ("F1", "erros_rejeitados", "fogo_rejeitado"):
        print(c)
        print(df.pivot(index="cobertura", columns="modelo", values=c).round(3).to_string())


if __name__ == "__main__":
    alvo = sys.argv[1:] or ["e3", "e4", "e5", "e6"]
    for a in alvo:
        print("=====", a, flush=True)
        globals()[a]()


NOMETEX = {"deterministic": "Deterministico", "mc_dropout": "MC Dropout", "bnn": "BNN", "swag": "SWAG",
           "ssn": "SSN", "prob_unet": "Prob. U-Net"}


def tabelas_ic():
    d = pd.read_csv(C.OUT + "metricas_ic.csv")
    cols = [("F1", 1, 3), ("IoU", 1, 3), ("AP", 1, 3), ("ECE", 1, 3), ("Brier", 1e3, 2), ("NLL", 1e2, 2),
            ("AUSE", 1e4, 2)]
    cab = ["F1", "IoU", "AP", "ECE", "Brier ($\\times 10^{3}$)", "NLL ($\\times 10^{2}$)", "AUSE ($\\times 10^{4}$)"]
    t = ["% Gerado por analise/e_analises.py; nao editar a mao.", "\\begin{table}[htb]\n  \\centering",
         "  \\caption{Metricas com intervalo de confianca de 95\\% por \\emph{bootstrap} sobre as imagens do teste "
         "(1\\,000 replicas). O ponto e calculado sobre as amostras salvas na reexecucao independente (ver texto).}",
         "  \\label{tab:ic}\n  \\scriptsize\n  \\setlength{\\tabcolsep}{3pt}",
         "  \\begin{tabular}{@{}l" + "c" * len(cols) + "@{}}\n    \\toprule",
         "    Metodo & " + " & ".join(cab) + " \\\\\n    \\midrule"]
    for m in C.MODELOS:
        cel = []
        for k, esc, cs in cols:
            r = d[(d.modelo == m) & (d.metrica == k)].iloc[0]
            cel.append("%s {\\tiny[%s; %s]}" % (fmt(r.ponto * esc, cs), fmt(r.lo * esc, cs), fmt(r.hi * esc, cs)))
        t.append("    %s & %s \\\\" % (NOMETEX[m], " & ".join(cel)))
    t.append("    \\bottomrule\n  \\end{tabular}\n\\end{table}")
    open(TAB + "tab_ic.tex", "w").write("\n".join(t) + "\n")

    dd = pd.read_csv(C.OUT + "diferencas_pareadas.csv")
    pares = [("ssn", "deterministic"), ("swag", "deterministic"),
             ("mc_dropout", "deterministic"), ("bnn", "deterministic"), ("prob_unet", "deterministic"),
             ("ssn", "swag"), ("ssn", "mc_dropout"), ("ssn", "bnn")]
    cols2 = [("F1", 1, 3), ("AP", 1, 3), ("ECE", 1, 3), ("NLL", 1e2, 2), ("AUSE", 1e4, 2)]
    cab2 = ["$\\Delta$F1", "$\\Delta$AP", "$\\Delta$ECE", "$\\Delta$NLL ($\\times 10^{2}$)", "$\\Delta$AUSE ($\\times 10^{4}$)"]
    t = ["% Gerado por analise/e_analises.py; nao editar a mao.", "\\begin{table}[htb]\n  \\centering",
         "  \\caption{Diferencas pareadas (primeiro metodo menos segundo) com intervalo de 95\\% por \\emph{bootstrap}. "
         "Valores em negrito: intervalo que nao contem zero.}",
         "  \\label{tab:diferencas}\n  \\scriptsize\n  \\setlength{\\tabcolsep}{3pt}",
         "  \\begin{tabular}{@{}l" + "c" * len(cols2) + "@{}}\n    \\toprule",
         "    Comparacao & " + " & ".join(cab2) + " \\\\\n    \\midrule"]
    for a, b in pares:
        cel = []
        for k, esc, cs in cols2:
            r = dd[(dd.a == a) & (dd.b == b) & (dd.metrica == k)].iloc[0]
            txt = "%s {\\tiny[%s; %s]}" % (fmt(r["dif"] * esc, cs), fmt(r.lo * esc, cs), fmt(r.hi * esc, cs))
            cel.append("\\textbf{%s}" % txt if r.significativa else txt)
        t.append("    %s $-$ %s & %s \\\\" % (NOMETEX[a], NOMETEX[b], " & ".join(cel)))
    t.append("    \\bottomrule\n  \\end{tabular}\n\\end{table}")
    open(TAB + "tab_diferencas.tex", "w").write("\n".join(t) + "\n")
    print("ok tabelas_ic")


def tabelas_extra():
    s = pd.read_csv(C.OUT + "e6_predicao_seletiva.csv")
    cobs = [100, 99.5, 99, 98]
    t = ["% Gerado por analise/e_analises.py; nao editar a mao.", "\\begin{table}[htb]\n  \\centering",
         "  \\caption{\\emph{Selective prediction} por pixel: F1 nos pixels mantidos apos rejeitar os mais incertos. "
         "A ultima coluna e a fracao dos erros (falsos positivos e negativos) entre os pixels rejeitados quando se "
         "mantem 99\\%.}",
         "  \\label{tab:seletiva}\n  \\small",
         "  \\begin{tabular}{@{}lrrrrr@{}}\n    \\toprule",
         "    Metodo & 100\\% & 99,5\\% & 99\\% & 98\\% & erros rejeitados (99\\%) \\\\\n    \\midrule"]
    for m in C.MODELOS:
        x = s[s.modelo == m].set_index("cobertura")
        t.append("    %s & %s & %s \\\\" % (NOMETEX[m], " & ".join(fmt(x.loc[c, "F1"]) for c in cobs),
                                         fmt(100 * x.loc[99, "erros_rejeitados"], 0) + "\\%"))
    t.append("    \\bottomrule\n  \\end{tabular}\n\\end{table}")
    open(TAB + "tab_seletiva.tex", "w").write("\n".join(t) + "\n")
    a = pd.read_csv(C.OUT + "e5_auroc_scores.csv")
    esc = ["desvio", "entropia", "info. mutua", "aleatoria", "probabilidade"]
    t = ["% Gerado por analise/e_analises.py; nao editar a mao.", "\\begin{table}[htb]\n  \\centering",
         "  \\caption{AUROC na tarefa de pixels ambiguos (protocolo de \\citet{rey:25}) para escores alternativos de "
         "incerteza. ``Probabilidade'' usa a propria $\\hat{p}$ como escore. 0,5 e o acaso.}",
         "  \\label{tab:auroc-scores}\n  \\small",
         "  \\begin{tabular}{@{}l" + "r" * len(esc) + "@{}}\n    \\toprule",
         "    Metodo & Desvio & Entropia & Inf. mutua & Aleatoria & Probabilidade \\\\\n    \\midrule"]
    for m in C.MODELOS:
        x = a[a.modelo == m].set_index("score")
        cel = [fmt(x.loc[k, "auroc_filtro"]) if k in x.index else "---" for k in esc]
        t.append("    %s & %s \\\\" % (NOMETEX[m], " & ".join(cel)))
    t.append("    \\bottomrule\n  \\end{tabular}\n\\end{table}")
    open(TAB + "tab_auroc_scores.tex", "w").write("\n".join(t) + "\n")
    print("ok tabelas_extra")
