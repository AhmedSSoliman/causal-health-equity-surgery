#!/bin/bash
#SBATCH --job-name=sfm_idealist
#SBATCH --output=slurm_logs/sfm_idealist_%x_%A_%a.out
#SBATCH --error=slurm_logs/sfm_idealist_%x_%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --mem=16gb
#SBATCH --cpus-per-task=8

# IDEALIST in three stages, from the repository root:
#   B=$(sbatch --parsable --mem=128gb --time=2:00:00 scripts/run_idealist_split.sh --stage build)
#   A=$(sbatch --parsable --array=0-25 --dependency=afterok:$B scripts/run_idealist_split.sh --stage task --bootstrap 500)
#   sbatch --mem=8gb --cpus-per-task=1 --time=1:00:00 --dependency=afterok:$A scripts/run_idealist_split.sh --stage merge

set -euo pipefail
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$HOME/.cache/pip}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface}"
export IDEALIST_ROOT="${IDEALIST_ROOT:-/path/to/idealist/cleaned}"
export CAUSAL_SFM_CACHE="${CAUSAL_SFM_CACHE:-$PWD/.cache}"   # patient-level: keep private
PY="${PY:-python}"

mkdir -p slurm_logs "$CAUSAL_SFM_CACHE"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
"$PY" -u -m causal_sfm.run_idealist "$@"
