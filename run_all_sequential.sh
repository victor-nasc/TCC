#!/bin/bash
set -uo pipefail

cd "$(dirname "$0")"

CONFIGS=(bnn deep_ensemble deterministic mc_dropout prob_unet ssn swag)

mkdir -p logs

for name in "${CONFIGS[@]}"; do
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] starting $name"
    python train.py -c "configs/${name}.yaml" > "logs/${name}.log" 2>&1
    status=$?
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] finished $name (exit $status)"
done

echo "[$(date '+%Y-%m-%d %H:%M:%S')] all runs complete"
