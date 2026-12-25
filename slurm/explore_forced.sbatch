#!/bin/bash
# One recipe of EXPLORE_FORCED.md (array index 1-3). Resubmitting the same command resumes.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4

set -uo pipefail
P=/projects/$USER; N=$SLURM_ARRAY_TASK_ID
set +u; source /etc/profile; module purge; module load python/3.10.2; source "$P/envs/coconut/bin/activate"; set -u
export HF_HOME=$P/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$SLURM_SUBMIT_DIR"
echo "=== recipe=$N job=$SLURM_JOB_ID node=$(hostname -s) commit=$(git rev-parse --short HEAD) $(date -Is)"
python -u src/explore_forced.py --recipe "$N" --out "results_forced/recipe_$N.json" --model_dir "$P/r11/gpt2" \
  --ckpt "$P/forced/recipe_$N.ckpt.pt" 2>&1 | sed -u "s#/home/$USER#\$HOME#g; s#$USER#\$USER#g"
rc=${PIPESTATUS[0]}; echo "=== exit $rc $(date -Is)"; exit $rc
