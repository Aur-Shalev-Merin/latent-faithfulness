#!/bin/bash
# Hosts Claude Code Remote Control in tmux on an Alpine CPU node for up to 24 h (acpu's limit).
# Submit from the repository root:
#   sbatch -M alpine --export=NONE -o /projects/$USER/alpine-work/rc_%j.out alpine/remote_control.sbatch
#SBATCH --job-name=claude-rc
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --time=1-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2

source /etc/profile
cd "$SLURM_SUBMIT_DIR"
echo "job=$SLURM_JOB_ID node=$(hostname -s) start=$(date -Is)"
tmux new-session -d -s rc "$HOME/.local/bin/claude remote-control --name alpine-24h"
while tmux has-session -t rc 2>/dev/null; do sleep 60; done
echo "tmux session ended $(date -Is)"
