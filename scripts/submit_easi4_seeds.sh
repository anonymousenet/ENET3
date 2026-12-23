#!/usr/bin/env bash
set -euo pipefail

TEMPLATE="$(dirname "$0")/train_easi4_seed.pbs"

LOGDIR="logs"
mkdir -p "${LOGDIR}"

SEEDS=(42 43 44 45 46)

for S in "${SEEDS[@]}"; do
  JOB="easi4_raw_m${S}"

  qsub \
    -N "${JOB}" \
    -o "${LOGDIR}/${JOB}.out" \
    -v MODEL_SEED="${S}" \
    "${TEMPLATE}"
done

echo "Submitted EASI4 model seeds 43, 44, 45 and 46."