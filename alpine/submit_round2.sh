#!/bin/bash
# Round-2 off-grid timing jobs (seeds 990 and 991). Run from the repository root on a node with Slurm.
set -eo pipefail
source /etc/profile; module load slurm/alpine; set -u
S="sbatch --parsable -M alpine --export=NONE"
MIG="-p aa100 --qos=gpu-testing --gres=gpu:a100_3g.20gb:1"
FULL="-p aa100 --qos=gpu-normal --gres=gpu:a100-40gb:1"
C="--seed 990 --steps 50 --batch-size 128"
P=$($S $MIG -t 00:50:00 -J precision -o alpine/logs/%x_%j.log alpine/run_timing.sbatch \
  $C --micro-batch 8 --precision fp32 --swap-pairs 500 --out alpine/logs/precision_fp32.json ::: \
  $C --micro-batch 8 --precision bf16 --swap-pairs 500 --out alpine/logs/precision_bf16.json)
FA=(); for s in 0 1 2 3 4 5; do
  FA+=(--seed 990 --steps 20 --batch-size 128 --micro-batch 32 --precision bf16 --stage $s --out alpine/logs/full_stage$s.json :::)
done
F=$($S $FULL -t 01:00:00 -J full-a100 -o alpine/logs/%x_%j.log alpine/run_timing.sbatch \
  $C --micro-batch 32 --precision bf16 --swap-pairs 500 --out alpine/logs/full_stage6.json ::: "${FA[@]}" \
  $C --micro-batch 32 --precision bf16 --mode nothought --out alpine/logs/full_nothought.json ::: \
  $C --micro-batch 32 --precision bf16 --init random --out alpine/logs/full_random_init.json)
R="--seed 991 --steps 40 --batch-size 128 --micro-batch 8 --precision bf16 --warmup 2"
R1=$($S $MIG -t 00:06:00 --signal=B:USR1@180 --requeue --open-mode=append -J resume-test \
  -o alpine/logs/%x_%j.log alpine/run_timing.sbatch \
  $R --ckpt alpine/ckpt/resume_test.pt --ckpt-every 10 --out alpine/logs/resume_test.json)
R0=$($S $MIG -t 00:15:00 -J resume-ref -o alpine/logs/%x_%j.log alpine/run_timing.sbatch \
  $R --out alpine/logs/resume_reference.json)
echo "P=$P F=$F R1=$R1 R0=$R0"
