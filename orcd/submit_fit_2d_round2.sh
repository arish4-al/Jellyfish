#!/bin/bash
# Round 2 of the 2D fits on homeostasis1-4 (2026-12-06), after round 1 (submit_fit_2d_niche.sh) did not
# converge: alpha_N stayed at its start, and the 32-replicate objective is too noisy (~20 between nearby
# parameters). Both job sets use 128 fit replicates (--n-rep-fit 128) and 16 CPUs.
#
#   SET=nofb   no-feedback 2D refit on homeostasis1-4 (the fair baseline): 8 grid models, warm-started
#              from fit_2d (homeostasis1+2). -> outputs/birth_fan_adr/fit_2d_h1234_n128/starts/<model>_2d/a0
#   SET=niche  feedback refits of the 4 delayed models with alpha_N started at 10 and 30 (the alpha_N
#              profile kept falling to alpha_N 10-30); other parameters from round 1's best start.
#              -> outputs/birth_fan_adr/fit_2d_niche_h1234_n128/starts/<model>_niche_2d/a<start>
#
# Held-out scores use n_rep_fit replicates per block, so they compare within this round only; re-score
# all rounds with one protocol before comparing across rounds.
#
# Usage (on ORCD, from the repo):
#   bash orcd/submit_fit_2d_round2.sh                 # both sets (16 jobs)
#   SET=nofb bash orcd/submit_fit_2d_round2.sh        # baseline only
#   SMOKE=1 SET=niche MODELS="pooled_curv_delayk_k1" ALPHA_STARTS="10" bash orcd/submit_fit_2d_round2.sh
# Env knobs: SET (nofb|niche|both), MODELS, ALPHA_STARTS, PARTITION, MEM, CPUS, TIME, NREP, SMOKE.

set -euo pipefail

REPO_DIR="${REPO_DIR:-$HOME/jellyfish}"
cd "$REPO_DIR"

PARTITION="${PARTITION:-mit_preemptable}"  # sbatch_defaults.sh then adds --requeue
# shellcheck disable=SC1091
source "$REPO_DIR/orcd/sbatch_defaults.sh"

SET="${SET:-both}"
NREP="${NREP:-128}"
CPUS="${CPUS:-16}"
MEM="${MEM:-16G}"
TIME="${TIME:-4:00:00}"
SMOKE="${SMOKE:-0}"
ALPHA_STARTS="${ALPHA_STARTS:-10 30}"
HOMEO_POOL="homeostasis1 homeostasis2 homeostasis3 homeostasis4"
NEURON_PARAMS_DIR="outputs/birth_fan_adr/neuron_params_h1234"
export REPO_DIR NEURON_PARAMS_DIR CONDA_ENV="${CONDA_ENV:-$HOME/conda_envs/ibl}"

ALL_MODELS="pooled_curv_immediate pooled_curv_immediate_k1 pooled_curv_immediate_ties pooled_curv_immediate_ties_k1 \
pooled_curv_delayk pooled_curv_delayk_k1 pooled_curv_delayk_ties pooled_curv_delayk_ties_k1"
DELAYED_MODELS="pooled_curv_delayk pooled_curv_delayk_k1 pooled_curv_delayk_ties pooled_curv_delayk_ties_k1"

flags_for() {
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

submit() {  # name out_dir fit_args
  local NAME=$1 OUT=$2 ARGS=$3
  if [[ "$SMOKE" == "1" ]]; then ARGS="$ARGS --maxiter 5"; OUT="${OUT%/starts/*}/smoke/$(basename "$(dirname "$OUT")")_$(basename "$OUT")"; fi
  export FIT_ARGS="$ARGS" OUT_DIR="$OUT"
  # shellcheck disable=SC2086
  JID=$(sbatch --parsable $SBATCH_EXTRA \
    --partition="$PARTITION" --open-mode=append --mem="$MEM" --cpus-per-task="$CPUS" --time="$TIME" \
    --job-name="$NAME" --export=ALL orcd/run_fit_slurm.sh)
  echo "  $NAME -> $JID  ($OUT)"
}

COMMON="--pool --homeo-pool $HOMEO_POOL --neuron-params-dir $NEURON_PARAMS_DIR --sim2d --workers $CPUS --n-rep-fit $NREP"
mkdir -p logs/orcd
echo "SET=$SET NREP=$NREP PARTITION=$PARTITION CPUS=$CPUS MEM=$MEM TIME=$TIME SMOKE=$SMOKE  commit $(git rev-parse --short HEAD)"

if [[ "$SET" == "nofb" || "$SET" == "both" ]]; then
  read -r -a M_ARR <<< "${MODELS:-$ALL_MODELS}"
  for M in "${M_ARR[@]}"; do
    INIT="outputs/birth_fan_adr/fit_2d/${M}_2d/fit_best_params.csv"
    [[ -f "$INIT" ]] || { echo "missing warm start $INIT" >&2; exit 1; }
    submit "jf2d_nofb_${M#pooled_curv_}" "outputs/birth_fan_adr/fit_2d_h1234_n128/starts/${M}_2d/a0" \
      "$COMMON --init-from $INIT $(flags_for "$M")"
  done
fi

if [[ "$SET" == "niche" || "$SET" == "both" ]]; then
  read -r -a M_ARR <<< "${MODELS:-$DELAYED_MODELS}"
  read -r -a A_ARR <<< "$ALPHA_STARTS"
  for M in "${M_ARR[@]}"; do
    INIT="outputs/birth_fan_adr/fit_2d_niche_h1234/${M}_niche_2d/fit_best_params.csv"
    [[ -f "$INIT" ]] || { echo "missing round-1 best $INIT (copy fit_2d_niche_h1234/<model>_niche_2d/ from the laptop)" >&2; exit 1; }
    for A in "${A_ARR[@]}"; do
      submit "jf2dn2_${M#pooled_curv_}_a$A" "outputs/birth_fan_adr/fit_2d_niche_h1234_n128/starts/${M}_niche_2d/a$A" \
        "$COMMON --niche --alpha-start $A --init-from $INIT $(flags_for "$M")"
    done
  done
fi

echo "Monitor: squeue -u \$USER   Logs: logs/orcd/"
echo "When done: python3 orcd/pick_best_start.py --root outputs/birth_fan_adr/fit_2d_h1234_n128"
echo "           python3 orcd/pick_best_start.py --root outputs/birth_fan_adr/fit_2d_niche_h1234_n128"
