import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluate import optimize_threshold
from src import config
from src.data.data import get_datasets
from src.models import all_model_names, build_model

CONFIGS = ["deterministic", "mc_dropout", "bnn", "swag", "deep_ensemble", "ssn", "prob_unet"]
SEED_AMOSTRAGEM = 0


@torch.no_grad()
def processa(nome):
    caminho = "configs/%s.yaml" % nome
    if not os.path.exists(caminho):
        caminho = "configs/experimentos/%s.yaml" % nome
    config.load(caminho)
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    _, val_ds, test_ds = get_datasets()
    kw = dict(batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS)
    val_loader, test_loader = DataLoader(val_ds, **kw), DataLoader(test_ds, **kw)

    cls = all_model_names()[0]
    model = build_model(cls).to(device)
    model.load_state_dict(torch.load(os.path.join(config.CHECKPOINT_DIR, "%s_best.pt" % cls),
                                     map_location=device)["model_state"])
    model.eval()

    out = os.path.join(config.OUTPUT_PATH, "samples")
    os.makedirs(out, exist_ok=True)
    limiar, f1_val = optimize_threshold(model, val_loader, device)

    n = len(test_ds)
    pontual = np.zeros((n, 1, 64, 64), dtype=np.float32)
    alvos = np.zeros((n, 1, 64, 64), dtype=np.int8)
    amostras = None
    torch.manual_seed(SEED_AMOSTRAGEM)
    i = 0
    for images, masks in test_loader:
        b = images.shape[0]
        images = images.to(device)
        pontual[i:i + b] = torch.sigmoid(model(images)).cpu().numpy()
        alvos[i:i + b] = masks.numpy().astype(np.int8)
        if hasattr(model, "sample_probs"):
            s = model.sample_probs(images).cpu().numpy().astype(np.float32)
            if amostras is None:
                amostras = np.lib.format.open_memmap(os.path.join(out, "%s_samples.npy" % nome), mode="w+",
                                                     dtype=np.float32, shape=(s.shape[0], n, 1, 64, 64))
            amostras[:, i:i + b] = s
        i += b
    if amostras is not None:
        amostras.flush()
    np.save(os.path.join(out, "%s_point.npy" % nome), pontual)
    np.save(os.path.join(out, "targets.npy"), alvos)
    meta = {"config": nome, "threshold": limiar, "val_f1": f1_val, "n_test": n,
            "S": None if amostras is None else int(amostras.shape[0]), "seed_amostragem": SEED_AMOSTRAGEM}
    json.dump(meta, open(os.path.join(out, "%s_meta.json" % nome), "w"), indent=2)
    print("ok", meta, flush=True)


if __name__ == "__main__":
    for nome in (sys.argv[1:] or CONFIGS):
        processa(nome)
        torch.cuda.empty_cache()
