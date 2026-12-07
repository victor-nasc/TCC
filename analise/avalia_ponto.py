import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from analise import comum as C
from analise.e_analises import ece_macro
from evaluate import optimize_threshold
from src import config
from src.data.data import get_datasets
from src.models import all_model_names, build_model


@torch.no_grad()
def main(cfg, nome):
    config.load(cfg)
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    _, val_ds, test_ds = get_datasets()
    kw = dict(batch_size=config.BATCH_SIZE, shuffle=False, num_workers=4)
    val_loader, test_loader = DataLoader(val_ds, **kw), DataLoader(test_ds, **kw)
    cls = all_model_names()[0]
    model = build_model(cls).to(device)
    model.load_state_dict(torch.load(os.path.join(config.CHECKPOINT_DIR, "%s_best.pt" % cls), map_location=device)["model_state"])
    model.eval()
    thr, f1v = optimize_threshold(model, val_loader, device)
    pts = []
    for x, _ in test_loader:
        pts.append(torch.sigmoid(model(x.to(device))).cpu().numpy())
    pt = np.concatenate(pts)
    np.save(C.R + "%s_point.npy" % nome, pt)
    json.dump({"config": nome, "threshold": thr, "val_f1": f1v, "n_test": len(pt), "S": None}, open(C.R + "%s_meta.json" % nome, "w"))
    y = C.targets()
    valid = y >= 0
    p = pt[:, 0][valid].astype(np.float64)
    yv = (y[valid] == 1).astype(np.float64)
    pred = p >= thr
    tp, fp, fn = (pred & (yv == 1)).sum(), (pred & (yv == 0)).sum(), (~pred & (yv == 1)).sum()
    r = dict(nome=nome, threshold=float(thr), F1=float(2 * tp / (2 * tp + fp + fn)), IoU=float(tp / (tp + fp + fn)),
             AP=float(average_precision_score(yv, p)), ECE=ece_macro(p, yv), Brier=float(np.mean((p - yv) ** 2)),
             NLL=float(np.mean(-(yv * np.log(np.clip(p, 1e-6, 1)) + (1 - yv) * np.log(np.clip(1 - p, 1e-6, 1))))),
             media_prob=float(p.mean()), frac_prob_acima_005=float((p > 0.05).mean()), frac_fogo=float(yv.mean()))
    json.dump(r, open(C.OUT + "%s_metricas.json" % nome, "w"), indent=1)
    print(r)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
