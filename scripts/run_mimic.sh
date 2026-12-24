#!/bin/bash
#SBATCH --job-name=sfm_mimic
#SBATCH --output=slurm_logs/sfm_mimic_%j.out
#SBATCH --error=slurm_logs/sfm_mimic_%j.err
#SBATCH --time=08:00:00
#SBATCH --mem=16gb
#SBATCH --cpus-per-task=8

# MIMIC-IV only, from the repository root:  sbatch scripts/run_mimic.sh --bootstrap 500

set -euo pipefail
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$HOME/.cache/pip}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface}"
export MIMIC_ROOT="${MIMIC_ROOT:-/path/to/mimiciv/3.1}"
export CAUSAL_SFM_CACHE="${CAUSAL_SFM_CACHE:-$PWD/.cache}"   # patient-level: keep private
PY="${PY:-python}"

mkdir -p slurm_logs "$CAUSAL_SFM_CACHE"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
"$PY" -u -m causal_sfm.run_mimic "$@"
