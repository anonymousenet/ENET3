#!/usr/bin/env bash
set -euo pipefail

TEMPLATE="$(dirname "$0")/train_pred_enssemble_5x.pbs"
LOGDIR="logs"
mkdir -p "${LOGDIR}"

SEEDS=(43 44 45 46)

for S in "${SEEDS[@]}"; do
  JOB="sweepMODEL_m${S}"
  qsub -N "${JOB}" \
       -o "${LOGDIR}/${JOB}.out" \
       -v MODEL_SEED="${S}" \
       "${TEMPLATE}"
done

echo "Submitted 4 model seed sweep jobs."