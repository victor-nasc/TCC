#!/bin/bash
cd "$(dirname "$0")/.."
PY=/home/victornasc/anaconda3/bin/python
for s in 1 2; do
  echo "[$(date '+%F %T')] train deterministic_bce_s$s"
  $PY train.py -c configs/experimentos/deterministic_bce_s$s.yaml > logs/exp_deterministic_bce_s$s.log 2>&1
  echo "[$(date '+%F %T')] train deterministic_bce_s$s exit $?"
done
