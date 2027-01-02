#!/bin/bash
# One round 15 run as an array job (seed 1400 + index), or "smoke". Submitted by src/grid_r15.py; the same command
# resumes a run.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4

set -uo pipefail
P=/projects/$USER
if [ "$1" = smoke ]; then
  ARGS=(--smoke --root results_r15/smoke --model_root "$P/r15/smoke")
else
  ARGS=(--seed $((1400 + SLURM_ARRAY_TASK_ID)) --root results_r15 --root14 results_r14 --models14 "$P/r14/models" --model_root "$P/r15/models")
fi
set +u; source /etc/profile; module purge; module load python/3.10.2; source "$P/envs/coconut/bin/activate"; set -u
export HF_HOME=$P/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$SLURM_SUBMIT_DIR"
echo "=== $1 index=${SLURM_ARRAY_TASK_ID:-none} job=$SLURM_JOB_ID node=$(hostname -s) commit=$(git rev-parse --short HEAD) $(date -Is)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1
python -u src/r15.py "${ARGS[@]}" --model_dir "$P/r11/gpt2" 2>&1 | sed -u "s#/home/$USER#\$HOME#g; s#$USER#\$USER#g"
rc=${PIPESTATUS[0]}
echo "=== exit $rc $(date -Is)"
exit $rc
