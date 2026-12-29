#!/bin/bash
# One round 14 run: ARM (F or O) as an array job (seed 1400 + index), or "smoke". Submitted by src/grid_r14.py; the same
# command resumes a run.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4

set -uo pipefail
P=/projects/$USER
if [ "$1" = smoke ]; then
  ARGS=(--smoke --root results_r14/smoke --model_root "$P/r14/smoke")
else
  ARGS=(--arm "$1" --seed $((1400 + SLURM_ARRAY_TASK_ID)) --root results_r14 --model_root "$P/r14/models")
fi
set +u; source /etc/profile; module purge; module load python/3.10.2; source "$P/envs/coconut/bin/activate"; set -u
export HF_HOME=$P/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$SLURM_SUBMIT_DIR"
echo "=== $1 index=${SLURM_ARRAY_TASK_ID:-none} job=$SLURM_JOB_ID node=$(hostname -s) commit=$(git rev-parse --short HEAD) $(date -Is)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1
python -u src/r14.py "${ARGS[@]}" --model_dir "$P/r11/gpt2" 2>&1 | sed -u "s#/home/$USER#\$HOME#g; s#$USER#\$USER#g"
rc=${PIPESTATUS[0]}
echo "=== exit $rc $(date -Is)"
exit $rc
