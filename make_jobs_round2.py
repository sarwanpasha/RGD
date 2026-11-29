# Round 2: wider learning-rate grids, 3 seeds, same-batch forecasting (*_sb)
import itertools
LR = {"sgd": [0.05, 0.1, 0.2, 0.4], "adam": [5e-4, 1e-3, 2e-3, 4e-3, 8e-3], "adan": [5e-3, 1e-2, 2e-2, 4e-2]}
WD = {"sgd": 5e-4, "adam": 0.05, "adan": 0.02}
def fam(o): return "adan" if o == "adan" else ("adam" if "adam" in o else "sgd")
def extra(o): return ["--dbeta", "0.0"] if o in ("fhb", "fadamw") else []
SEEDS = [0, 1, 2]
L = []
def add(exp, base, opts, settings, lrs=LR, wd=WD):
    for (sname, sargs), o, seed in itertools.product(settings, opts, SEEDS):
        f = fam(o)
        for lr in lrs[f]:
            tag = f"{exp}_{sname}_{o}_lr{lr}_s{seed}"
            L.append(" ".join(base + sargs + ["--opt", o, "--lr", str(lr), "--wd", str(wd[f]), "--seed", str(seed), "--tag", tag] + extra(o)))
cif = ["--task", "cifar", "--epochs", "30", "--bs", "256", "--eval_every", "1950"]
add("E6", cif + ["--delay_mode", "pipeline"],
    ["sgdm", "nag", "wpred", "fhb", "fhb_sb", "adamw", "wpred_adamw", "fadamw", "fadamw_sb", "adan"],
    [("S8", ["--stages", "8"]), ("S8u2", ["--stages", "8", "--delay_unit", "2"])])
lm = ["--task", "lm", "--steps", "6000", "--bs", "64", "--ctx", "256", "--clip", "1.0", "--eval_every", "1000", "--delay_mode", "pipeline"]
add("E7", lm, ["adamw", "wpred_adamw", "fadamw", "fadamw_sb", "adan"], [("S4", ["--stages", "4"]), ("S8", ["--stages", "8"])],
    lrs={"adam": [2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3], "adan": [1e-3, 2e-3, 4e-3, 8e-3]}, wd={"adam": 0.1, "adan": 0.02})
add("E8", cif + ["--delay_mode", "random"], ["sgdm", "wpred", "fhb_sb", "adamw", "wpred_adamw", "fadamw_sb"],
    [("D4", ["--mean_delay", "4"]), ("D8", ["--mean_delay", "8"])])
open("jobs_r2.txt", "w").write("\n".join(L) + "\n"); print(len(L), "jobs")
# ---- biological applications ----
LMB = ["--task", "lm", "--steps", "6000", "--bs", "64", "--ctx", "256", "--clip", "1.0", "--eval_every", "1000"]
ALR = {"adam": [2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3], "adan": [1e-3, 2e-3, 4e-3, 8e-3]}; AWD = {"adam": 0.1, "adan": 0.02}
add("E9", LMB + ["--data", "protein", "--delay_mode", "pipeline"], ["adamw", "wpred_adamw", "fadamw", "fadamw_sb", "adan"],
    [("S4", ["--stages", "4"]), ("S8", ["--stages", "8"])], lrs=ALR, wd=AWD)
add("E10", LMB + ["--data", "dna", "--delay_mode", "pipeline"], ["adamw", "wpred_adamw", "fadamw", "fadamw_sb", "adan"],
    [("S8", ["--stages", "8"])], lrs=ALR, wd=AWD)
add("E11", LMB + ["--data", "protein", "--delay_mode", "random"], ["adamw", "wpred_adamw", "fadamw_sb"],
    [("D4", ["--mean_delay", "4"]), ("D8", ["--mean_delay", "8"])], lrs=ALR, wd=AWD)
# ---- interpretability probes (gradient fidelity per pipeline stage), seed 0 ----
for o, lr in [("sgdm", 0.1), ("wpred", 0.1), ("fhb", 0.1), ("fhb_sb", 0.1)]:
    L.append(" ".join(cif + ["--delay_mode", "pipeline", "--stages", "8", "--opt", o, "--lr", str(lr), "--wd", "5e-4", "--seed", "0", "--diag_every", "100", "--tag", f"E12_S8_{o}_lr{lr}_s0"] + extra(o)))
for o, lr in [("adamw", 5e-4), ("wpred_adamw", 5e-4), ("fadamw", 1e-3), ("fadamw_sb", 1e-3)]:
    L.append(" ".join(LMB + ["--data", "protein", "--delay_mode", "pipeline", "--stages", "8", "--opt", o, "--lr", str(lr), "--wd", "0.1", "--seed", "0", "--diag_every", "100", "--tag", f"E12_P8_{o}_lr{lr}_s0"] + extra(o)))
open("jobs_r2.txt", "w").write("\n".join(L) + "\n"); print(len(L), "jobs total")
