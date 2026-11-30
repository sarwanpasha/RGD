# Round 4: async variants, PipeMare / Nesterov-AsyncPP baselines, horizon robustness, stronger biology, GPT-2-scale
import itertools
SEEDS = [0, 1, 2]; L = []
def fam(o): return "adan" if o == "adan" else ("adam" if "adam" in o else "sgd")
def extra(o): return ["--dbeta", "0.0"] if o in ("fhb", "fadamw") else []
def add(exp, base, opts, settings, lrs, wds, seeds=SEEDS, xtra=()):
    for (sname, sargs), o, seed in itertools.product(settings, opts, seeds):
        for lr in lrs[fam(o)]:
            L.append(" ".join(base + sargs + list(xtra) + ["--opt", o, "--lr", str(lr), "--wd", str(wds[fam(o)]), "--seed", str(seed), "--tag", f"{exp}_{sname}_{o}_lr{lr}_s{seed}"] + extra(o)))
CIF = ["--task", "cifar", "--epochs", "30", "--bs", "256", "--eval_every", "390"]
SLR = {"sgd": [0.05, 0.1, 0.2], "adam": [5e-4, 1e-3, 2e-3, 4e-3]}; SWD = {"sgd": 5e-4, "adam": 0.05}
# E17: random asynchronous delays -- FoMo-secant / FoMo-hybrid vs weight prediction (CIFAR-10)
add("E17", CIF + ["--delay_mode", "random"], ["fsec_adamw", "fhyb_adamw", "fhyb", "fsec"], [("D4", ["--mean_delay", "4"]), ("D8", ["--mean_delay", "8"])], SLR, SWD)
# E18: pipeline baselines PipeMare (T1) and Nesterov-AsyncPP (Ajanthan et al. 2025), plus FoMo-hybrid (CIFAR-10, S8 and S8x2)
add("E18", CIF + ["--delay_mode", "pipeline"], ["pipemare", "pipemare_adamw", "nagpp", "nagpp_adamw", "fhyb_adamw"],
    [("S8", ["--stages", "8"]), ("S8u2", ["--stages", "8", "--delay_unit", "2"])], {"sgd": [0.05, 0.1, 0.2, 0.4, 1.0, 2.0], "adam": SLR["adam"]}, SWD)
# E19: forecast-horizon robustness (gamma), CIFAR-10 S8 at the tuned learning rates
for o, lr, wd in [("fhb", 0.1, 5e-4), ("fadamw", 0.004, 0.05)]:
    for gam, seed in itertools.product([0.25, 0.5, 1.5, 2.0, 3.0], SEEDS):
        L.append(" ".join(CIF + ["--delay_mode", "pipeline", "--stages", "8", "--opt", o, "--lr", str(lr), "--wd", str(wd), "--gamma", str(gam), "--seed", str(seed), "--tag", f"E19_S8g{gam}_{o}_lr{lr}_s{seed}"] + extra(o)))
# E20: stronger biology -- larger encoders, 20k steps: protein species, promoters, EC class (new benchmark)
CLS = ["--task", "cls", "--steps", "20000", "--bs", "64", "--clip", "1.0", "--eval_every", "2000", "--d_model", "384", "--n_layers", "6", "--n_heads", "6", "--delay_mode", "pipeline"]
BLR = {"adam": [2.5e-4, 5e-4], "adan": [1e-3, 2e-3]}; BWD = {"adam": 0.05, "adan": 0.02}
for exp, data in [("E20P", "protein_species"), ("E20D", "dna_promoter"), ("E20E", "protein_ec")]:
    add(exp, CLS + ["--data", data], ["adamw", "wpred_adamw", "fadamw", "fadamw_sb", "adan", "pipemare_adamw", "nagpp_adamw"], [("S8", ["--stages", "8"])], BLR, BWD)
    add(exp, CLS + ["--data", data], ["adamw"], [("S1", ["--stages", "1"])], BLR, BWD)
    for o in ["adamw", "wpred_adamw", "fadamw"]:    # per-stage fidelity probes
        L.append(" ".join(CLS + ["--data", data, "--stages", "8", "--opt", o, "--lr", "0.00025", "--wd", "0.05", "--seed", "0", "--diag_every", "200", "--tag", f"{exp}diag_S8_{o}_lr0.00025_s0"] + extra(o)))
# E21: GPT-2-scale (124M parameters, 12 layers, d=768) byte-level LM on enwik8, 8-stage pipeline, 20k steps
GPT = ["--task", "lm", "--data", "enwik8", "--steps", "20000", "--bs", "32", "--ctx", "512", "--clip", "1.0", "--eval_every", "2000",
       "--d_model", "768", "--n_layers", "12", "--n_heads", "12", "--delay_mode", "pipeline", "--stages", "8"]
add("E21", GPT, ["adamw", "wpred_adamw", "fadamw", "fadamw_sb", "adan", "pipemare_adamw", "nagpp_adamw"], [("S8", [])], {"adam": [3e-4], "adan": [1e-3]}, {"adam": 0.1, "adan": 0.02}, seeds=[0, 1])
add("E21", GPT[:-4] + ["--delay_mode", "pipeline", "--stages", "1"], ["adamw"], [("S1", [])], {"adam": [3e-4]}, {"adam": 0.1}, seeds=[0, 1])
open("jobs_r4.txt", "w").write("\n".join(L) + "\n")
import collections; print(len(L), "jobs", collections.Counter(l.split("--tag ")[1].split("_")[0] for l in L))
# GPT-2-scale runs are memory heavy: separate job file, 2 workers per GPU
G = [l for l in L if "--tag E21_" in l]; R = [l for l in L if "--tag E21_" not in l]
open("jobs_r4.txt", "w").write("\n".join(R) + "\n"); open("jobs_r4g.txt", "w").write("\n".join(G) + "\n"); print(len(R), len(G))
