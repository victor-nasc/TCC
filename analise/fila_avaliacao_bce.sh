#!/bin/bash
cd "$(dirname "$0")/.."
PY=/home/victornasc/anaconda3/bin/python
for m in ${MODELOS:-deterministic mc_dropout bnn swag deep_ensemble ssn prob_unet}; do
  echo "[$(date '+%F %T')] evaluate ${m}_bce"
  $PY evaluate.py -c configs/experimentos/${m}_bce.yaml --no-tta --no-save-predictions > logs/eval_${m}_bce.log 2>&1
  echo "[$(date '+%F %T')] evaluate ${m}_bce exit $?"
done
