#!/bin/bash
cd "$(dirname "$0")/.."
PY=/home/victornasc/anaconda3/bin/python
until [ "$(grep -c 'exit' logs/fila_bce_A.log)" -ge 3 ] && [ "$(grep -c 'exit' logs/fila_bce_B.log)" -ge 3 ]; do sleep 60; done
for m in mc_dropout swag bnn ssn prob_unet deep_ensemble; do
  $PY salvar_amostras.py ${m}_bce > logs/amostras_${m}_bce.log 2>&1
done
$PY -m analise.e_perda_modelos mc_dropout swag bnn ssn prob_unet deep_ensemble > logs/perda_modelos.log 2>&1
echo done
