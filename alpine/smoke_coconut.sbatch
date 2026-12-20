#!/bin/bash
# Timing smoke test (off-grid seed 990). Submit from the repository root:
#   sbatch -M alpine --export=NONE alpine/smoke_coconut.sbatch
#SBATCH --job-name=coconut-smoke
#SBATCH --partition=aa100
#SBATCH --qos=gpu-testing
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --time=01:00:00
#SBATCH --output=alpine/smoke_coconut_%j.log

set -euo pipefail
P=/projects/$USER
set +u
source /etc/profile
module purge
module load python/3.10.2
source "$P/envs/coconut/bin/activate"
set -u
export HF_HOME=$P/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TMPDIR=${SLURM_SCRATCH:-/tmp}

echo "job=$SLURM_JOB_ID node=$(hostname -s) commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
python -u alpine/smoke_coconut.py --seed 990 \
  --data "$P/coconut-src/coconut/data/prosqa_train.json" \
  --out "alpine/smoke_coconut_${SLURM_JOB_ID}.json"
