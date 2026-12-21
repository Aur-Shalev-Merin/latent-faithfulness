#!/bin/bash
# One round 11 run: arm $1, seed 1100 + array index. Submitted by src/grid_r11.py. Rerunning the same
# command after an infrastructure failure resumes from the last finished epoch (logged in the record).
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4

set -uo pipefail
ARM=$1
SEED=$((1100 + SLURM_ARRAY_TASK_ID))
P=/projects/$USER
set +u; source /etc/profile; module purge; module load python/3.10.2; source "$P/envs/coconut/bin/activate"; set -u
export HF_HOME=$P/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$SLURM_SUBMIT_DIR"
echo "=== arm=$ARM seed=$SEED job=$SLURM_JOB_ID node=$(hostname -s) commit=$(git rev-parse --short HEAD) $(date -Is)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1
python -u src/r11_coconut.py train --arm "$ARM" --seed "$SEED" --root results_r11 \
  --data_dir "$P/r11/data" --model_dir "$P/r11/gpt2" --model_root "$P/r11/models" --micro_batch 32
rc=$?
echo "=== exit $rc $(date -Is)"
exit $rc
