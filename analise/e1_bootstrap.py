import sys

import numpy as np
import pandas as pd

from analise import comum as C

NB = 15
NF = 8192
NFC = 2048
FR = np.linspace(0, 0.95, 20)
METRICAS = ["F1", "IoU", "Precisao", "Revocacao", "AP", "AUROC", "ECE", "ACE", "Brier", "NLL", "AUSE",
            "E-AURC", "AUROC inc.", "AUPR inc."]


def quantis(v, nb):
    e = np.unique(np.quantile(v, np.linspace(0, 1, nb + 1)[1:-1]))
    return e


def hist(img, v, edges, N, weights=None):
    b = np.searchsorted(edges, v, side="right")
    nb = len(edges) + 1
    return np.bincount(img.astype(np.int64) * nb + b, weights=weights, minlength=N * nb).reshape(N, nb).astype(np.float32)


def auc_ap(P, Nn):
    P, Nn = P[:, ::-1].astype(np.float64), Nn[:, ::-1].astype(np.float64)
    tp, fp = np.cumsum(P, 1), np.cumsum(Nn, 1)
    Pt, Nt = tp[:, -1:], fp[:, -1:]
    tpr, fpr = tp / Pt, fp / Nt
    z = np.zeros((tp.shape[0], 1))
    tpr0, fpr0 = np.concatenate([z, tpr], 1), np.concatenate([z, fpr], 1)
    auc = np.sum(np.diff(fpr0, axis=1) * (tpr0[:, 1:] + tpr0[:, :-1]) / 2, 1)
    prec = tp / np.maximum(tp + fp, 1e-12)
    ap = np.sum(np.diff(tpr0, axis=1) * prec, 1)
    return auc, ap


def curvas_esp(Hc, He, W):
    wc, we = (W @ Hc).astype(np.float64), (W @ He).astype(np.float64)
    cc, ce = np.cumsum(wc, 1), np.cumsum(we, 1)
    out = np.zeros((W.shape[0], len(FR)))
    for b in range(W.shape[0]):
        M = cc[b, -1] * (1 - FR)
        out[b] = np.interp(M, np.concatenate([[0], cc[b]]), np.concatenate([[0], ce[b]])) / M
    return out


def prepara(m, N, y, valid):
    mp = C.mapas_cache(m)
    pt = C.point(m)
    thr = C.meta(m)["threshold"]
    img = np.repeat(np.arange(N, dtype=np.int32), 64 * 64).reshape(N, 64, 64)
    pos = y == 1
    d = {}
    pred = pt >= thr
    d["tp"] = (pred & pos & valid).reshape(N, -1).sum(1).astype(np.float64)
    d["fp"] = (pred & ~pos & valid).reshape(N, -1).sum(1).astype(np.float64)
    d["fn"] = (~pred & pos & valid).reshape(N, -1).sum(1).astype(np.float64)
    iv, yv = img[valid], pos[valid].astype(np.float64)
    pv = pt[valid].astype(np.float64)
    e = quantis(pv, NF)
    d["pt_pos"], d["pt_neg"] = hist(iv[yv == 1], pv[yv == 1], e, N), hist(iv[yv == 0], pv[yv == 0], e, N)
    p = mp["p"][valid].astype(np.float64)
    b = np.clip((p * NB).astype(np.int64), 0, NB - 1)
    comb = iv.astype(np.int64) * NB + b
    d["cnt"] = np.bincount(comb, minlength=N * NB).reshape(N, NB).astype(np.float64)
    d["sy"] = np.bincount(comb, weights=yv, minlength=N * NB).reshape(N, NB)
    d["sp"] = np.bincount(comb, weights=p, minlength=N * NB).reshape(N, NB)
    pcl = np.clip(p, 1e-6, 1 - 1e-6)
    d["br"] = np.bincount(iv, weights=(p - yv) ** 2, minlength=N)
    d["nl"] = np.bincount(iv, weights=-(yv * np.log(pcl) + (1 - yv) * np.log(1 - pcl)), minlength=N)
    d["nv"] = np.bincount(iv, minlength=N).astype(np.float64)
    for c in (0, 1):
        mk = yv == c
        ec = quantis(p[mk], NFC)
        d["ace_cnt%d" % c] = hist(iv[mk], p[mk], ec, N)
        d["ace_sp%d" % c] = hist(iv[mk], p[mk], ec, N, weights=p[mk])
    u = mp["std"][valid].astype(np.float64)
    er = (p - yv) ** 2
    eu, eo = quantis(u, NF), quantis(er, NF)
    d["u_cnt"], d["u_err"] = hist(iv, u, eu, N), hist(iv, u, eu, N, weights=er)
    d["o_cnt"], d["o_err"] = hist(iv, er, eo, N), hist(iv, er, eo, N, weights=er)
    d["err_img"] = ((mp["p"] - np.clip(y, 0, None)) ** 2).reshape(N, -1).mean(1)
    d["unc_img"] = mp["std"].reshape(N, -1).mean(1)
    is_unc = (y == -1)
    correct = (mp["p"] >= thr) == pos
    keep = is_unc | correct
    ua = mp["std"][keep].astype(np.float64)
    ya = is_unc[keep]
    ia = img[keep]
    ea = quantis(ua, NF)
    d["a_pos"], d["a_neg"] = hist(ia[ya], ua[ya], ea, N), hist(ia[~ya], ua[~ya], ea, N)
    return d


def calcula(d, W):
    r = {}
    TP, FP, FN = W @ d["tp"], W @ d["fp"], W @ d["fn"]
    r["F1"], r["IoU"] = 2 * TP / (2 * TP + FP + FN), TP / (TP + FP + FN)
    r["Precisao"], r["Revocacao"] = TP / (TP + FP), TP / (TP + FN)
    r["AUROC"], r["AP"] = auc_ap(W @ d["pt_pos"], W @ d["pt_neg"])
    wc, wsy, wsp = W @ d["cnt"], W @ d["sy"], W @ d["sp"]
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = np.abs(wsy / wc - wsp / wc)
    r["ECE"] = np.nanmean(np.where(wc > 0, gap, np.nan), 1)
    r["Brier"], r["NLL"] = (W @ d["br"]) / (W @ d["nv"]), (W @ d["nl"]) / (W @ d["nv"])
    ace = np.zeros((W.shape[0], 2))
    for c in (0, 1):
        wc_, wp_ = (W @ d["ace_cnt%d" % c]).astype(np.float64), (W @ d["ace_sp%d" % c]).astype(np.float64)
        mid = np.cumsum(wc_, 1) - wc_ / 2
        bn = np.minimum((mid / wc_.sum(1, keepdims=True) * NB).astype(int), NB - 1)
        g = np.zeros((W.shape[0], NB))
        n_ = np.zeros((W.shape[0], NB))
        for k in range(NB):
            mk = bn == k
            n_[:, k] = (wc_ * mk).sum(1)
            g[:, k] = (wp_ * mk).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            gaps = np.abs(c - g / n_)
        ace[:, c] = np.nanmean(np.where(n_ > 0, gaps, np.nan), 1)
    r["ACE"] = ace.mean(1)
    r["AUSE"] = np.mean(np.abs(curvas_esp(d["u_cnt"], d["u_err"], W) - curvas_esp(d["o_cnt"], d["o_err"], W)), 1)
    r["AUROC inc."], r["AUPR inc."] = auc_ap(W @ d["a_pos"], W @ d["a_neg"])
    ea = np.zeros(W.shape[0])
    for b in range(W.shape[0]):
        idx = np.repeat(np.arange(len(d["err_img"])), W[b].astype(np.int64))
        er_, un_ = d["err_img"][idx], d["unc_img"][idx]
        n = len(idx)
        risk = np.cumsum(er_[np.argsort(un_, kind="stable")]) / (np.arange(n) + 1)
        orc = np.cumsum(np.sort(er_)) / (np.arange(n) + 1)
        ea[b] = risk.mean() - orc.mean()
    r["E-AURC"] = ea
    return r


def main():
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    y = C.targets()
    N = y.shape[0]
    valid = y >= 0
    rng = np.random.default_rng(12345)
    W = rng.multinomial(N, np.full(N, 1.0 / N), size=B).astype(np.float64)
    ref = pd.read_csv("tcc/modelo-latex/dados/comparison_table.csv").set_index("Model")
    nome_csv = {"deterministic": "DeterministicBackbone", "mc_dropout": "MCDropout", "bnn": "BNN", "swag": "SWAG",
                "ssn": "SSN", "prob_unet": "ProbUNet"}
    col = {"F1": "F1", "IoU": "IOU", "Precisao": "Precision", "Revocacao": "Recall", "AP": "AP", "AUROC": "AUROC",
           "ECE": "ECE", "ACE": "ACE", "Brier": "Brier", "NLL": "NLL", "AUSE": "AUSE", "E-AURC": "E AURC",
           "AUROC inc.": "Uncertainty AUROC", "AUPR inc.": "Uncertainty AUPR"}
    ponto, reps = {}, {}
    for m in C.MODELOS:
        d = prepara(m, N, y, valid)
        ponto[m] = {k: float(v[0]) for k, v in calcula(d, np.ones((1, N))).items()}
        reps[m] = calcula(d, W)
        del d
        print("ok", m, flush=True)
    np.savez_compressed(C.OUT + "bootstrap_replicas.npz", **{"%s|%s" % (m, k): v for m, r in reps.items() for k, v in r.items()})
    linhas = []
    for m in C.MODELOS:
        for k in METRICAS:
            lo, hi = np.percentile(reps[m][k], [2.5, 97.5])
            linhas.append(dict(modelo=m, metrica=k, ponto=ponto[m][k], lo=lo, hi=hi, ep=reps[m][k].std(),
                               csv=float(ref.loc[nome_csv[m], col[k]])))
    df = pd.DataFrame(linhas)
    df.to_csv(C.OUT + "metricas_ic.csv", index=False)
    df["erro_rel"] = (df.ponto - df.csv).abs() / df.csv.abs()
    print("maior diferenca relativa ponto(histograma) x csv, por metrica:")
    print(df.groupby("metrica").erro_rel.max().round(4).to_string())
    pares = [(m, "deterministic") for m in C.MODELOS if m != "deterministic"]
    pares += [("ssn", "swag"), ("ssn", "mc_dropout"), ("ssn", "bnn"), ("ssn", "prob_unet"),
              ("mc_dropout", "bnn")]
    dif = []
    for a, b in pares:
        for k in METRICAS:
            dd = reps[a][k] - reps[b][k]
            lo, hi = np.percentile(dd, [2.5, 97.5])
            p = 2 * min((dd <= 0).mean(), (dd >= 0).mean())
            dif.append(dict(a=a, b=b, metrica=k, dif=ponto[a][k] - ponto[b][k], lo=lo, hi=hi,
                            p_bootstrap=min(p, 1.0), significativa=bool(lo > 0 or hi < 0)))
    pd.DataFrame(dif).to_csv(C.OUT + "diferencas_pareadas.csv", index=False)
    print("B =", B)


if __name__ == "__main__":
    main()
