#!/bin/bash
# One round 11 run. Grid: `r11_run.sbatch ARM` as an array job (seed 1100 + array index). Dry run:
# `r11_run.sbatch ARM SEED --dry` (off-grid seeds 990-999; results in results_r11/dry). Submitted by
# src/grid_r11.py. Rerunning the same command after an infrastructure failure resumes from the last
# finished epoch (the record lists every resume).
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4

set -uo pipefail
ARM=$1
P=/projects/$USER
if [ "${3:-}" = "--dry" ]; then
  SEED=$2; ROOT=results_r11/dry; EXTRA=(--dry); MODELS=$P/r11/models_dry
else
  SEED=$((1100 + SLURM_ARRAY_TASK_ID)); ROOT=results_r11; EXTRA=(); MODELS=$P/r11/models
fi
set +u; source /etc/profile; module purge; module load python/3.10.2; source "$P/envs/coconut/bin/activate"; set -u
export HF_HOME=$P/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$SLURM_SUBMIT_DIR"
echo "=== arm=$ARM seed=$SEED root=$ROOT job=$SLURM_JOB_ID node=$(hostname -s) commit=$(git rev-parse --short HEAD) $(date -Is)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1
python -u src/r11_coconut.py train --arm "$ARM" --seed "$SEED" --root "$ROOT" \
  --data_dir "$P/r11/data" --model_dir "$P/r11/gpt2" --model_root "$MODELS" --micro_batch 32 "${EXTRA[@]}"
rc=$?
echo "=== exit $rc $(date -Is)"
exit $rc
