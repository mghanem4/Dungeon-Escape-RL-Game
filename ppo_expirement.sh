#!/usr/bin/env bash
set -e

MAP="${MAP:-grid}"          # override with MAP=... ./run_sweeps.sh
BASE_NAME="${BASE_NAME:-expirement}"

run_train() {
  local name="$1"; shift
  echo "=== Training $name ==="
  python raider_ppo.py --train \
    -m "${MAP}" \
    -n "${name}" \
    -o \
    "$@"
}

echo "Running sweeps on map: ${MAP}, base name: ${BASE_NAME}"

########################################
# 1) learning_rate sweep
########################################
for LR in 5e-5 1e-4 3e-4; do
  RUN_NAME="${BASE_NAME}_lr_${LR}"
  run_train "${RUN_NAME}" --lr "${LR}"
done

# baseline (defaults only)
run_train "${BASE_NAME}_lr_default"


########################################
# 2) n_steps sweep
########################################
for N_STEPS in 512 2048 4096; do
  RUN_NAME="${BASE_NAME}_nsteps_${N_STEPS}"
  run_train "${RUN_NAME}" --n_steps "${N_STEPS}"
done

run_train "${BASE_NAME}_nsteps_default"


########################################
# 3) ent_coef sweep
########################################
for ENT in 0.0 0.01 0.02; do
  RUN_NAME="${BASE_NAME}_ent_${ENT}"
  run_train "${RUN_NAME}" --ent_coef "${ENT}"
done

run_train "${BASE_NAME}_ent_default"


########################################
# 4) gamma sweep
########################################
for GAM in 0.97 0.99 0.995; do
  RUN_NAME="${BASE_NAME}_gamma_${GAM}"
  run_train "${RUN_NAME}" --gamma "${GAM}"
done

run_train "${BASE_NAME}_gamma_default"


########################################
# 5) gae_lambda sweep
########################################
for LAM in 0.90 0.95 0.99; do
  RUN_NAME="${BASE_NAME}_gae_${LAM}"
  run_train "${RUN_NAME}" --gae_lambda "${LAM}"
done

run_train "${BASE_NAME}_gae_default"
