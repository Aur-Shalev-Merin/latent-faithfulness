#!/bin/bash
# Runs alpine/coconut_timing.py with the given arguments (several runs: separate them with ' ::: ').
# Partition, QoS, GPU and time come from the sbatch command line, for example:
#   sbatch -M alpine --export=NONE -p aa100 --qos=gpu-testing --gres=gpu:a100_3g.20gb:1 -t 00:30:00 \
#     -o alpine/logs/%x_%j.log -J name alpine/run_timing.sbatch --seed 990 --out alpine/logs/x.json
# For runs that must survive the time limit, add --signal=B:USR1@180 --requeue --open-mode=append
# and pass --ckpt to the script: on the signal it checkpoints and exits with code 99, and the job
# requeues itself and resumes from the checkpoint.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4

set -uo pipefail
P=/projects/$USER
set +u; source /etc/profile; module purge; module load python/3.10.2; source "$P/envs/coconut/bin/activate"; set -u
export HF_HOME=$P/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$SLURM_SUBMIT_DIR"
echo "=== job=$SLURM_JOB_ID restart=${SLURM_RESTART_COUNT:-0} node=$(hostname -s) commit=$(git rev-parse --short HEAD) $(date -Is)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1

DATA="alpine/data/prosqa_train.json"  # gitignored symlink to the Coconut repo's data
child=0
trap 'echo "=== USR1 received $(date -Is)"; [ $child -ne 0 ] && kill -USR1 $child' USR1

run() {
  python -u alpine/coconut_timing.py --data "$DATA" "$@" &
  child=$!
  wait $child; rc=$?
  while [ $rc -gt 128 ] && kill -0 $child 2>/dev/null; do wait $child; rc=$?; done  # wait again after the trap
  child=0
  if [ $rc -eq 99 ]; then
    echo "=== stopped for the time limit, requeueing $(date -Is)"
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
  fi
  [ $rc -eq 0 ] || { echo "=== run failed rc=$rc"; exit $rc; }
}

args=()
for a in "$@" ":::"; do
  if [ "$a" = ":::" ]; then run "${args[@]}"; args=(); else args+=("$a"); fi
done
echo "=== done $(date -Is)"
