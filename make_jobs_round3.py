# Round 3: longer protein LM and labelled biological classification under 8-stage pipeline staleness
import itertools
SEEDS = [0, 1, 2]; L = []
def extra(o): return ["--dbeta", "0.0"] if o in ("fhb", "fadamw") else []
def add(exp, base, opts, settings, lrs, wds, seeds=SEEDS):
    for (sname, sargs), o, seed in itertools.product(settings, opts, seeds):
        f = "adan" if o == "adan" else "adam"
        for lr in lrs[f]:
            L.append(" ".join(base + sargs + ["--opt", o, "--lr", str(lr), "--wd", str(wds[f]), "--seed", str(seed), "--tag", f"{exp}_{sname}_{o}_lr{lr}_s{seed}"] + extra(o)))
ADAMS = ["adamw", "wpred_adamw", "fadamw", "fadamw_sb", "adan"]
LMLONG = ["--task", "lm", "--data", "protein", "--steps", "30000", "--bs", "64", "--ctx", "256", "--clip", "1.0", "--eval_every", "5000",
          "--d_model", "512", "--n_layers", "8", "--n_heads", "8", "--delay_mode", "pipeline"]
add("E13", LMLONG, ADAMS, [("S8", ["--stages", "8"])], {"adam": [3e-4, 6e-4], "adan": [1e-3, 2e-3]}, {"adam": 0.1, "adan": 0.02})
CLS = ["--task", "cls", "--steps", "6000", "--bs", "64", "--clip", "1.0", "--eval_every", "1000", "--d_model", "256", "--n_layers", "6", "--n_heads", "4", "--delay_mode", "pipeline"]
CLR = {"adam": [2.5e-4, 5e-4, 1e-3, 2e-3], "adan": [1e-3, 2e-3, 4e-3, 8e-3]}; CWD = {"adam": 0.05, "adan": 0.02}
for exp, data in [("E14", "protein_species"), ("E15", "dna_promoter")]:
    add(exp, CLS + ["--data", data], ADAMS, [("S8", ["--stages", "8"])], CLR, CWD)
    add(exp, CLS + ["--data", data], ["adamw"], [("S1", ["--stages", "1"])], CLR, CWD)     # no-delay reference
# interpretability probes (per-stage gradient fidelity), seed 0
for exp, data in [("E16P", "protein_species"), ("E16D", "dna_promoter")]:
    for o, lr in [("adamw", 5e-4), ("wpred_adamw", 5e-4), ("fadamw", 5e-4), ("fadamw_sb", 5e-4)]:
        L.append(" ".join(CLS + ["--data", data, "--stages", "8", "--opt", o, "--lr", str(lr), "--wd", "0.05", "--seed", "0", "--diag_every", "100", "--tag", f"{exp}_S8_{o}_lr{lr}_s0"] + extra(o)))
open("jobs_r3.txt", "w").write("\n".join(L) + "\n"); print(len(L), "jobs")
