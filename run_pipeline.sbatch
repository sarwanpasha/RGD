#!/bin/bash -l
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p YOUR_GPU_PARTITION
#SBATCH -N 8
#SBATCH --ntasks-per-node=1
#SBATCH -t 04:00:00
# Real 8-stage pipeline training of a 12-layer transformer on enwik8, one stage per GPU node.
# usage: sbatch run_pipeline.sbatch SEED
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -1) MASTER_PORT=29517
D=${LF_DATA:-./data}/enwik8; O=${LF_OUT:-./results_pipe}; SEED=${1:-0}
mkdir -p $O
R="srun --ntasks-per-node=1 python pipe_train.py --data $D --out $O --seed $SEED"
# synchronous GPipe: M micro-batches of mb sequences per update (640,000 sequences in total)
for cfg in "8 4 20000" "4 8 20000" "4 4 40000"; do set -- $cfg
  $R --mode sync --opt adamw --M $1 --mb $2 --updates $3 --eval_every $(($3/20)) --tag sync_M${1}_mb${2}_s$SEED
done
# asynchronous schedule with the same wall-clock budget (1,920,000 sequences)
$R --mode async --opt fhyb --sec_scale 2.0 --mb 32 --updates 60000 --eval_every 2000 --tag async_fhyb2_mb32_s$SEED
$R --mode async --opt fhyb --sec_scale 2.0 --mb 16 --updates 120000 --eval_every 4000 --tag async_fhyb2_mb16_s$SEED
for o in wpred adamw pipemare; do
  $R --mode async --opt $o --mb 16 --updates 120000 --eval_every 4000 --tag async_${o}_mb16_s$SEED
done
$R --mode async --opt pipemare --mb 32 --updates 60000 --eval_every 2000 --tag async_pipemare_mb32_s$SEED
