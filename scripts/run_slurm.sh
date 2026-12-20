#!/bin/bash
#SBATCH --job-name=causal_sfm
#SBATCH --output=slurm_logs/causal_sfm_%j.out
#SBATCH --error=slurm_logs/causal_sfm_%j.err
#SBATCH --time=12:00:00
#SBATCH --mem=128gb
#SBATCH --cpus-per-task=16

# Full pipeline on a Slurm cluster. Submit from the repository root after setting the
# data paths below, e.g.:  sbatch scripts/run_slurm.sh --cohort mimic --bootstrap 500

set -euo pipefail
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$HOME/.cache/pip}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface}"

# Edit these for your environment.
export IDEALIST_ROOT="${IDEALIST_ROOT:-/path/to/idealist/cleaned}"
export MIMIC_ROOT="${MIMIC_ROOT:-/path/to/mimiciv/3.1}"
export EICU_ROOT="${EICU_ROOT:-/path/to/eicu-crd/2.0}"
export CAUSAL_SFM_CACHE="${CAUSAL_SFM_CACHE:-$PWD/.cache}"   # patient-level: keep private
PY="${PY:-python}"

mkdir -p slurm_logs "$CAUSAL_SFM_CACHE"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
"$PY" -u -m causal_sfm.main "$@"
