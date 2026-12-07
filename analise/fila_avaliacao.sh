#!/bin/bash
cd "$(dirname "$0")/.."
PY=/home/victornasc/anaconda3/bin/python
R=/scratch/victornasc/results
for m in deterministic mc_dropout bnn swag deep_ensemble ssn prob_unet; do
  if [ ! -d $R/$m/predictions_v1_limiar_dropout ]; then cp -a $R/$m/predictions $R/$m/predictions_v1_limiar_dropout; fi
done
for m in deterministic mc_dropout bnn swag deep_ensemble ssn prob_unet; do
  echo "[$(date '+%F %T')] evaluate $m"
  $PY evaluate.py -c configs/$m.yaml > logs/eval_$m.log 2>&1
  echo "[$(date '+%F %T')] evaluate $m exit $?"
done
$PY compare_models.py > logs/compare.log 2>&1
echo "[$(date '+%F %T')] compare exit $?"
cp $R/comparison/comparison_table.csv tcc/modelo-latex/dados/comparison_table.csv
echo "[$(date '+%F %T')] fila_avaliacao concluida"
