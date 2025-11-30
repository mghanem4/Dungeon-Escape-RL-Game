#!/usr/bin/env bash
set -e

MAP="${MAP:-grid_with_weapon}"
BASE_NAME="${BASE_NAME:-exp}"
MAX_JOBS="${MAX_JOBS:-3}"   # how many experiments in parallel

# Kill all child jobs on Ctrl+C / SIGTERM
trap 'echo "Caught interrupt, killing all jobs..."; kill 0' INT TERM

run_train() {
  local name="$1"; shift
  echo "=== Training $name ==="
  python raider_ppo.py --train \
    -m "${MAP}" \
    -n "${name}" \
    -o \
    "$@"
}

# simple job queue
queue() {
  run_train "$@" &
  # limit number of concurrent jobs
  while (( $(jobs -r | wc -l) >= MAX_JOBS )); do
    wait -n
  done
}

echo "Running parallel sweeps on map: ${MAP}, base name: ${BASE_NAME}"
echo "Max parallel jobs: ${MAX_JOBS}"

########################################
# 1) learning_rate sweep
########################################
for LR in 5e-5 3e-4 5e-4; do
  RUN_NAME="${BASE_NAME}_lr_${LR}"
  queue "${RUN_NAME}" --lr "${LR}"
done


########################################
# 2) n_steps sweep
########################################
for N_STEPS in 512 1024 2048; do
  RUN_NAME="${BASE_NAME}_nsteps_${N_STEPS}"
  queue "${RUN_NAME}" --n_steps "${N_STEPS}"
done

########################################
# 3) ent_coef sweep
########################################
for ENT in 0.0 0.01 0.03; do
  RUN_NAME="${BASE_NAME}_ent_${ENT}"
  queue "${RUN_NAME}" --ent_coef "${ENT}"
done

########################################
# 4) gamma sweep
########################################
for GAM in 0.97  0.995 0.999; do
  RUN_NAME="${BASE_NAME}_gamma_${GAM}"
  queue "${RUN_NAME}" --gamma "${GAM}"
done

########################################
# 5) gae_lambda sweep
########################################
for LAM in 0.90 0.97 0.99; do
  RUN_NAME="${BASE_NAME}_gae_${LAM}"
  queue "${RUN_NAME}" --gae_lambda "${LAM}"
done

# wait for all background jobs to finish
wait

echo "All sweeps done."
