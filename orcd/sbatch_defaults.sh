# Slurm submit defaults (same convention as prior-mech-analysis/scripts/sbatch_defaults.sh).
# Source after PARTITION is set:
#
#   source "$REPO_DIR/orcd/sbatch_defaults.sh"
#   sbatch --parsable $SBATCH_EXTRA --partition="$PARTITION" ...
#
# PARTITION=mit_preemptable or mit_preem with SBATCH_EXTRA unset defaults SBATCH_EXTRA=--requeue.
# Explicit SBATCH_EXTRA (including "") wins. A requeued fit restarts from its warm start (no resume).

if [[ -z "${SBATCH_EXTRA+x}" ]]; then
  case "${PARTITION:-}" in
    mit_preemptable|mit_preem) SBATCH_EXTRA="--requeue" ;;
    *) SBATCH_EXTRA="" ;;
  esac
fi
export SBATCH_EXTRA
