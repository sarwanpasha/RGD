# generates job files for E3 (cifar pipeline), E4 (enwik8 pipeline), E5 (cifar async random delays)
import itertools
SGD = ["sgdm", "nag", "dcasgd", "wpred", "fhb"]; ADAM = ["adamw", "fadamw", "wpred_adamw"]
LR = {"sgd": [0.025, 0.05, 0.1, 0.2], "adam": [5e-4, 1e-3, 2e-3, 4e-3], "adan": [2.5e-3, 5e-3, 1e-2, 2e-2]}
def fam(o): return "adan" if o == "adan" else ("adam" if "adam" in o else "sgd")
WD = {"sgd": 5e-4, "adam": 0.05, "adan": 0.02}
def variants(o):  # forecast variants: raw (dbeta=0) and smoothed (dbeta=0.9)
    return [("db0", ["--dbeta", "0.0"]), ("db9", ["--dbeta", "0.9"])] if o in ("fhb", "fadamw") else [("", [])]
def lines_for(exp, base, opts, settings, seed=0):
    out = []
    for (sname, sargs), o in itertools.product(settings, opts):
        f = fam(o)
        for vname, vargs in variants(o):
            for lr in LR[f]:
                tag = f"{exp}_{sname}_{o}{vname}_lr{lr}_s{seed}"
                out.append(" ".join(base + sargs + ["--opt", o, "--lr", str(lr), "--wd", str(WD[f]), "--seed", str(seed), "--tag", tag] + vargs))
    return out
L = []
cif = ["--task", "cifar", "--epochs", "30", "--bs", "256", "--eval_every", "1950"]
L += lines_for("E3", cif + ["--delay_mode", "pipeline"], ["sgdm", "nag", "adamw", "adan"], [("S1", ["--stages", "1"])])
L += lines_for("E3", cif + ["--delay_mode", "pipeline"], SGD + ADAM + ["adan"], [("S4", ["--stages", "4"]), ("S8", ["--stages", "8"])])
L += lines_for("E3", cif + ["--delay_mode", "pipeline"], ["sgdm", "wpred", "fhb", "adamw", "fadamw", "wpred_adamw"], [("S8u2", ["--stages", "8", "--delay_unit", "2"])])
lm = ["--task", "lm", "--steps", "6000", "--bs", "64", "--ctx", "256", "--clip", "1.0", "--eval_every", "1000", "--delay_mode", "pipeline"]
LM_LR = {"adam": [2.5e-4, 5e-4, 1e-3, 2e-3], "adan": [1e-3, 2e-3, 4e-3, 8e-3]}
for (sname, sargs), o in itertools.product([("S1", ["--stages", "1"]), ("S4", ["--stages", "4"]), ("S8", ["--stages", "8"])], ["adamw", "fadamw", "wpred_adamw", "adan"]):
    if sname == "S1" and o not in ("adamw", "adan"): continue
    f = fam(o)
    for vname, vargs in variants(o):
        for lr in LM_LR[f]:
            L.append(" ".join(lm + sargs + ["--opt", o, "--lr", str(lr), "--wd", "0.1" if f == "adam" else "0.02", "--seed", "0", "--tag", f"E4_{sname}_{o}{vname}_lr{lr}_s0"] + vargs))
L += lines_for("E5", cif + ["--delay_mode", "random"], ["sgdm", "dcasgd", "wpred", "fhb", "adamw", "fadamw", "wpred_adamw"],
               [("D4", ["--mean_delay", "4"]), ("D8", ["--mean_delay", "8"])])
# put slow LM jobs and cifar interleaved
open("jobs_dl.txt", "w").write("\n".join(L) + "\n"); print(len(L), "jobs")
