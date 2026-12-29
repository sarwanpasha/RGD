# RGD: Delay-Compensated Momentum via Gradient Forecasting

Code for training with **stale (delayed) gradients**, as they arise in asynchronous pipeline-parallel training,
asynchronous / federated data-parallel training, and other systems where a gradient computed at an old iterate is
applied to the current one. The delay is compensated by linearly **forecasting** the gradient forward in time before
it enters a momentum (heavy-ball or Adam-type) update:

    g_hat = g(x_{t-tau}) + gamma * tau * ( g(x_{t-tau}) - g(x_{t-tau-1}) )

The same-batch variant (`*_sb`) evaluates both gradients on one mini-batch, removing sampling noise from the finite
difference; in pipeline parallelism `tau` is set per stage, and under random asynchronous delays it is the delay
observed when the gradient arrives.

## Contents

| File | Purpose |
|---|---|
| `delayed_quadratic.py` | Exact spectral (companion-matrix) analysis of delayed heavy-ball / NAG with and without forecasting on quadratics (`e1`), and delayed full-batch runs on quadratics, MNIST least squares and logistic regression (`e2`). CPU only. |
| `delayed_dl.py` | Deep-learning experiments with simulated staleness: per-stage pipeline delays (`--delay_mode pipeline --stages S`) or random asynchronous delays (`--delay_mode random --mean_delay D`). Tasks: CIFAR-10 ResNet-18, byte-level transformer language models on enwik8, protein sequences and DNA (`--task lm --data`), and byte-level sequence classification (`--task cls --data protein_species|dna_promoter`). Optional per-stage gradient-fidelity probes (`--diag_every`). |
| `clinical_delayed.py`, `clinical_probe.py`, `clinical_fidelity.py` | Delayed full-batch training of a breast-cancer (Wisconsin Diagnostic) malignancy classifier with all baselines, and the gradient-fidelity / forecastability probes. CPU only (`scikit-learn`). |
| `prep_data.py`, `prep_bio.py` | Download CIFAR-10 / MNIST, and UniProtKB/Swiss-Prot protein sequences and human chr21 (hg38) DNA. enwik8 is available from http://mattmahoney.net/dc/enwik8.zip. |
| `prep_cls.py` | Builds two labelled biological sequence-classification sets: protein species of origin (UniProtKB/Swiss-Prot, 10 species) and promoter detection on human chr21 (RefSeq transcription start sites). Run after `prep_bio.py`. |
| `make_jobs_round1.py`, `make_jobs_round2.py`, `make_jobs_round3.py` | Generate the experiment grids (one command line per run). |
| `run_slurm.sbatch` | Template SLURM script that packs several runs onto one GPU node. |
| `analyze.py` | Summaries of all experiments. |

## Optimizers (`--opt`)

`sgdm`, `nag`, `adamw`, `adan` (baselines); `dcasgd` (delay-compensated ASGD); `wpred`, `wpred_adamw`
(linear weight prediction); `fhb`, `fadamw` (gradient forecasting with an EMA of gradient differences, `--dbeta`);
`fhb_sb`, `fadamw_sb` (same-batch gradient forecasting). `--gamma` scales the forecast horizon.

Delay-adaptive variants: `fhyb`, `fhyb_adamw` evaluate the gradient at linearly extrapolated weights and correct the residual displacement, known when the gradient arrives, with a diagonal secant curvature estimate; `--sec_scale` multiplies that estimate (2.0 in the later experiments). `fsec`, `fsec_adamw` use the secant correction without extrapolation. `pipemare`, `pipemare_adamw` and `nagpp`, `nagpp_adamw` are the PipeMare and Nesterov-type asynchronous pipeline baselines.

## Larger experiments

| File | Purpose |
|---|---|
| `prep_imagenet.py`, `make_jobs_imagenet.py` | ImageNet-1k ResNet-50 with simulated pipelines (`--task imagenet`). |
| `prep_wt103.py` | Tokenizes WikiText-103 with the GPT-2 byte-pair vocabulary; train with `--task lm --data wt103 --vocab 50257`. |
| `pipe_train.py`, `run_pipeline.sbatch` | Real pipeline-parallel training with one stage per GPU node: synchronous GPipe (`--mode sync`) and an asynchronous schedule with weight stashing (`--mode async`), with per-stage optimizers `adamw`, `wpred`, `fhyb`, `pipemare`. |
| `jobs_round12_*.txt` to `jobs_round15_*.txt` | Exact command lines (one run per line) for the longer-delay CIFAR-10 runs, 40-epoch and 16-stage ImageNet, the curvature-scale sweep, and WikiText-103. Run with `python delayed_dl.py JO`FILE WORKER NWORKERS`. |

## Quick start

```bash
pip install -r requirements.txt
python prep_data.py data && python prep_bio.py data && python prep_cls.py data
export LF_DATA=./data LF_OUT=./results
OMP_NUM_THREADS=1 SLURM_CPUS_PER_TASK=16 python delayed_quadratic.py e1      # exact spectral analysis
python make_jobs_round2.py                                                   # writes jobs_r2.txt
python delayed_dl.py jobs_r2.txt 0 1                                         # run every line (worker 0 of 1)
python analyze.py results
```
