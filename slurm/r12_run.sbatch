#!/bin/bash
# One round 12 run. Grid: ARM LEVEL as an array job (seed 1200 + index). Pilot: ARM LEVEL SEED (a dry run;
# results in results_r12/pilot/LEVEL). Submitted by src/grid_r12.py; the same command resumes a run.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4

set -uo pipefail
ARM=$1; LEVEL=$2; P=/projects/$USER
if [ -n "${3:-}" ]; then
  SEED=$3; ROOT=results_r12/pilot/$LEVEL; EXTRA=(--dry); MODELS=$P/r12/models_pilot_$LEVEL
else
  SEED=$((1200 + SLURM_ARRAY_TASK_ID)); ROOT=results_r12; EXTRA=(); MODELS=$P/r12/models
fi
set +u; source /etc/profile; module purge; module load python/3.10.2; source "$P/envs/coconut/bin/activate"; set -u
export HF_HOME=$P/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$SLURM_SUBMIT_DIR"
echo "=== arm=$ARM level=$LEVEL seed=$SEED job=$SLURM_JOB_ID node=$(hostname -s) commit=$(git rev-parse --short HEAD) $(date -Is)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1
python -u src/r12.py --arm "$ARM" --level "$LEVEL" --seed "$SEED" --root "$ROOT" --model_dir "$P/r11/gpt2" \
  --model_root "$MODELS" --micro_batch 32 "${EXTRA[@]}" 2>&1 | sed -u "s#/home/$USER#\$HOME#g; s#$USER#\$USER#g"
rc=${PIPESTATUS[0]}
echo "=== exit $rc $(date -Is)"
exit $rc
