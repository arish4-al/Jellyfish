#!/bin/bash
#SBATCH --job-name=jf_fit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH -p mit_preemptable
#SBATCH --open-mode=append
#SBATCH --time=3:00:00
#SBATCH --mail-user=arily
#SBATCH --mail-type=FAIL
#SBATCH -o logs/orcd/%x_%j.out

# One birth-fan fit (fit_birth_fan_adr.py) on ORCD. With --sim2d, pass --workers <cpus> in FIT_ARGS:
# the replicates of each evaluation run in a process pool (numba itself stays single-threaded).
# Env: OUT_DIR (required), FIT_ARGS (fitter flags, required), REPO_DIR, CONDA_ENV.

set -euo pipefail

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1

REPO_DIR="${REPO_DIR:-$HOME/jellyfish}"
CONDA_ENV="${CONDA_ENV:-$HOME/conda_envs/ibl}"
: "${OUT_DIR:?set OUT_DIR}"
: "${FIT_ARGS:?set FIT_ARGS}"

if [[ -z "${DRY_LOCAL:-}" ]]; then
  module load miniforge
  conda activate "$CONDA_ENV"
fi
cd "$REPO_DIR"
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl_${SLURM_JOB_ID:-local}"
# Per-job numba cache: concurrent jobs compiling into the shared repo __pycache__ can collide.
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_${SLURM_JOB_ID:-local}"
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$OUT_DIR"

python3 -c "import numba, numpy, scipy, pandas, matplotlib; print('numba', numba.__version__, 'numpy', numpy.__version__)"
ND="${NEURON_PARAMS_DIR:-outputs/birth_fan_adr/neuron_params}"
for f in "$ND/neuron_params.csv" "$ND/neuron_loss_profile.csv"; do
  [[ -f "$f" ]] || { echo "missing input $f (copy $ND/ from the laptop)" >&2; exit 1; }
done
for a in homeostasis3 homeostasis4; do
  [[ -f "$a/final_nomouth_processed.csv" ]] || echo "note: $a/final_nomouth_processed.csv not found (needed only if pooled)" >&2
done

echo "host $(hostname)  job ${SLURM_JOB_ID:-local}  commit $(git rev-parse --short HEAD 2>/dev/null || echo none)"
echo "python3 fit_birth_fan_adr.py ${FIT_ARGS} --out-dir ${OUT_DIR}"
# shellcheck disable=SC2086
python3 fit_birth_fan_adr.py ${FIT_ARGS} --out-dir "${OUT_DIR}"
