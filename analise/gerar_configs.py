import copy
import os

import yaml

BASE = "configs"
OUT = "configs/experimentos"


def carrega(nome):
    return yaml.safe_load(open(os.path.join(BASE, nome + ".yaml"), encoding="utf8"))


def salva(nome, cfg):
    with open(os.path.join(OUT, nome + ".yaml"), "w", encoding="utf8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    print(nome)


def main():
    os.makedirs(OUT, exist_ok=True)
    ordem = []
    c = copy.deepcopy(carrega("deterministic"))
    c["training"].update(pos_weight=1.0, bce_weight=1.0, dice_weight=0.0)
    salva("deterministic_bce", c); ordem.append("deterministic_bce")
    def sementes(m):
        for s in (1, 2):
            c = copy.deepcopy(carrega(m))
            c["run"]["seed"] = s
            c["data"]["split_seed"] = 42
            salva("%s_s%d" % (m, s), c); ordem.append("%s_s%d" % (m, s))
    sementes("deterministic")
    for m in ("deterministic", "mc_dropout"):
        for nome, skip, att in (("concat_noattn", "concat", False), ("concat_attn", "concat", True),
                                ("adaptive_noattn", "adaptive", False)):
            c = copy.deepcopy(carrega(m))
            c["model"]["skip_mode"] = skip
            c["model"]["attention"] = att
            salva("%s_abl_%s" % (m, nome), c); ordem.append("%s_abl_%s" % (m, nome))
    sementes("ssn")
    for m in ("deterministic", "ssn"):
        c = copy.deepcopy(carrega(m))
        c["data"]["split_mode"] = "official"
        salva("%s_official" % m, c); ordem.append("%s_official" % m)
    sementes("swag")
    sementes("deep_ensemble")
    c = copy.deepcopy(carrega("deep_ensemble"))
    c["data"]["split_mode"] = "official"
    salva("deep_ensemble_official", c); ordem.append("deep_ensemble_official")
    open(os.path.join(OUT, "ordem.txt"), "w").write("\n".join(ordem) + "\n")


if __name__ == "__main__":
    main()
