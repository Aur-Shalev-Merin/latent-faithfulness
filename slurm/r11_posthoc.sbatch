#!/bin/bash
# Round 11, added analysis on the saved final models (src/posthoc_r11.py). No training; resumable.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4

set -uo pipefail
P=/projects/$USER
set +u; source /etc/profile; module purge; module load python/3.10.2; source "$P/envs/coconut/bin/activate"; set -u
export HF_HOME=$P/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$SLURM_SUBMIT_DIR"
echo "=== posthoc job=$SLURM_JOB_ID node=$(hostname -s) commit=$(git rev-parse --short HEAD) $(date -Is)"
python -u src/posthoc_r11.py run --data_dir "$P/r11/data" --model_dir "$P/r11/gpt2" --model_root "$P/r11/models" \
  && python -u src/posthoc_r11.py summarize --data_dir "$P/r11/data"
rc=$?
echo "=== exit $rc $(date -Is)"
exit $rc
