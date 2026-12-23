#!/bin/bash
# One round 13 run (seed 1100 + array index). Resubmitting the same command resumes from the last finished epoch.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4

set -uo pipefail
P=/projects/$USER; SEED=$((1100 + SLURM_ARRAY_TASK_ID))
set +u; source /etc/profile; module purge; module load python/3.10.2; source "$P/envs/coconut/bin/activate"; set -u
export HF_HOME=$P/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$SLURM_SUBMIT_DIR"
echo "=== round 13 seed=$SEED job=$SLURM_JOB_ID node=$(hostname -s) commit=$(git rev-parse --short HEAD) $(date -Is)"
python -u src/r13.py --seed "$SEED" --root results_r13 --data_dir "$P/r11/data" --model_dir "$P/r11/gpt2" \
  --model_root "$P/r13/models" 2>&1 | sed -u "s#/home/$USER#\$HOME#g; s#$USER#\$USER#g"
rc=${PIPESTATUS[0]}; echo "=== exit $rc $(date -Is)"; exit $rc
