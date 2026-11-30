#!/bin/bash
#SBATCH -J RGD_pipebench
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p YOUR_GPU_PARTITION
#SBATCH -N 4
#SBATCH --ntasks-per-node=1
#SBATCH -t 01:30:00
# Real multi-node pipeline throughput: synchronous GPipe (M = 4, 8, 16) vs asynchronous 1F1B (no flush).
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -1) MASTER_PORT=29517
OUT=results/pipe_bench.jsonl; mkdir -p results
for rep in 1 2 3; do
  for M in 4 8 16; do srun --ntasks-per-node=1 python pipe_bench.py --mode sync --M $M --steps 30 --out $OUT; done
  srun --ntasks-per-node=1 python pipe_bench.py --mode async --M 8 --steps 30 --out $OUT
done
