#!/bin/bash -l
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p YOUR_GPU_PARTITION
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 10:00:00
#SBATCH -o logs/%x_%j.out
# Runs one block of WORKERS_PER_NODE training processes that share one GPU.
# usage: sbatch -J RGD_0 run_slurm.sbatch JOBFILE BLOCK_ID WORKERS_PER_NODE TOTAL_WORKERS
# e.g.   for b in $(seq 0 23); do sbatch -J RGD_$b run_slurm.sbatch jobs_r2.txt $b 8 192; done
export LF_DATA=${LF_DATA:-./data} LF_OUT=${LF_OUT:-./results}
JF=$1; B=$2; W=$3; TOT=$4
for w in $(seq 0 $((W-1))); do
  python delayed_dl.py $JF $((B*W+w)) $TOT &
done
wait
