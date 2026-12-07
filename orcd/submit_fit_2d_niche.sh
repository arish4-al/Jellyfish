#!/bin/bash
# Submit the 2D neuron-feedback fits (--sim2d --niche) on ORCD: one job per model x alpha_N start.
#
# Each model is one Nelder-Mead chain, which cannot be split, so the jobs for a model are independent
# starts (alpha_N started at each of ALPHA_STARTS; other parameters warm-started from the model's
# no-feedback 2D fit). Every job scores its result on the same 8 held-out seed blocks
# (loss_heldout_mean); orcd/pick_best_start.py keeps the best start per model.
#
# Usage (on ORCD, from the repo):
#   bash orcd/submit_fit_2d_niche.sh
#   MODELS="pooled_curv_delayk_k1" ALPHA_STARTS="1" bash orcd/submit_fit_2d_niche.sh   # one job
#   SMOKE=1 MODELS="pooled_curv_delayk_k1" ALPHA_STARTS="1" bash orcd/submit_fit_2d_niche.sh  # ~10 min test
#
# Resources (2026-12-06): the 32 replicates of each evaluation run on CPUS processes (--workers).
# Laptop: 4.5 s/eval on 1 core, 0.8 s on 8 (immediate, the slowest); fits use 740-2400 evals, so
# 8 cores should finish within ~1-2 h even on cores half as fast. Peak memory 0.34 GB per process.
#
# Data (2026-12-06): homeostasis1-4 pooled (HOMEO_POOL) with neuron movement/loss measured over the same
# animals (NEURON_PARAMS_DIR); outputs under outputs/birth_fan_adr/$OUT_NAME.
#
# Env knobs: HOMEO_POOL, NEURON_PARAMS_DIR, OUT_NAME, MODELS, ALPHA_STARTS, PARTITION (default mit_preemptable, requeued on preemption;
#   a requeued fit restarts from its warm start), MEM, CPUS, TIME, REPO_DIR, CONDA_ENV, SMOKE.

set -euo pipefail

REPO_DIR="${REPO_DIR:-$HOME/jellyfish}"
cd "$REPO_DIR"

PARTITION="${PARTITION:-mit_preemptable}"  # sbatch_defaults.sh then adds --requeue
# shellcheck disable=SC1091
source "$REPO_DIR/orcd/sbatch_defaults.sh"

ALL_MODELS="pooled_curv_immediate pooled_curv_immediate_k1 pooled_curv_immediate_ties pooled_curv_immediate_ties_k1 \
pooled_curv_delayk pooled_curv_delayk_k1 pooled_curv_delayk_ties pooled_curv_delayk_ties_k1"
MODELS="${MODELS:-$ALL_MODELS}"
ALPHA_STARTS="${ALPHA_STARTS:-0.3 1 3}"
MEM="${MEM:-8G}"
CPUS="${CPUS:-8}"
TIME="${TIME:-3:00:00}"
SMOKE="${SMOKE:-0}"
HOMEO_POOL="${HOMEO_POOL:-homeostasis1 homeostasis2 homeostasis3 homeostasis4}"
NEURON_PARAMS_DIR="${NEURON_PARAMS_DIR:-outputs/birth_fan_adr/neuron_params_h1234}"
OUT_NAME="${OUT_NAME:-fit_2d_niche_h1234}"
INIT_DIR=outputs/birth_fan_adr/fit_2d   # warm starts: no-feedback 2D fits (homeostasis1+2)
OUT_ROOT=outputs/birth_fan_adr/$OUT_NAME/starts
export NEURON_PARAMS_DIR
export REPO_DIR CONDA_ENV="${CONDA_ENV:-$HOME/conda_envs/ibl}"

flags_for() {  # model -> fitter flags (same grid as logs/run_fit_2d_grid.sh)
  case "$1" in
    pooled_curv_immediate)          echo "" ;;
    pooled_curv_immediate_k1)       echo "--split-k" ;;
    pooled_curv_immediate_ties)     echo "--tie-s1" ;;
    pooled_curv_immediate_ties_k1)  echo "--tie-s1 --split-k" ;;
    pooled_curv_delayk)             echo "--delay-k" ;;
    pooled_curv_delayk_k1)          echo "--delay-k --split-k" ;;
    pooled_curv_delayk_ties)        echo "--delay-k --tie-s1" ;;
    pooled_curv_delayk_ties_k1)     echo "--delay-k --tie-s1 --split-k" ;;
    *) echo "unknown model $1" >&2; return 1 ;;
  esac
}

mkdir -p logs/orcd
read -r -a MODEL_ARR <<< "$MODELS"
read -r -a A_ARR <<< "$ALPHA_STARTS"
echo "models=${#MODEL_ARR[@]} alpha starts=(${ALPHA_STARTS}) jobs=$(( ${#MODEL_ARR[@]} * ${#A_ARR[@]} ))  PARTITION=$PARTITION MEM=$MEM TIME=$TIME SMOKE=$SMOKE"
echo "commit $(git rev-parse --short HEAD)"

for M in "${MODEL_ARR[@]}"; do
  INIT="$INIT_DIR/${M}_2d/fit_best_params.csv"
  [[ -f "$INIT" ]] || { echo "missing warm start $INIT (copy outputs/birth_fan_adr/fit_2d/ from the laptop)" >&2; exit 1; }
  FLAGS=$(flags_for "$M")
  for A in "${A_ARR[@]}"; do
    FIT_ARGS="--pool --homeo-pool $HOMEO_POOL --neuron-params-dir $NEURON_PARAMS_DIR --sim2d --niche --workers $CPUS --alpha-start $A --init-from $INIT $FLAGS"
    OUT_DIR="$OUT_ROOT/${M}_niche_2d/a$A"
    if [[ "$SMOKE" == "1" ]]; then
      FIT_ARGS="$FIT_ARGS --maxiter 5"
      OUT_DIR="outputs/birth_fan_adr/$OUT_NAME/smoke/${M}_a$A"
    fi
    export FIT_ARGS OUT_DIR
    # shellcheck disable=SC2086
    JID=$(sbatch --parsable $SBATCH_EXTRA \
      --partition="$PARTITION" --open-mode=append --mem="$MEM" --cpus-per-task="$CPUS" --time="$TIME" \
      --job-name="jf2dn_${M#pooled_curv_}_a$A" \
      --export=ALL \
      orcd/run_fit_slurm.sh)
    echo "  $M alpha_N start $A -> $JID  ($OUT_DIR)"
  done
done

echo "Monitor: squeue -u \$USER   Logs: logs/orcd/"
echo "When done: python3 orcd/pick_best_start.py --root outputs/birth_fan_adr/$OUT_NAME"
