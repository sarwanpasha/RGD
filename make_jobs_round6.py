# Round 6: complete the CIFAR-10 comparison under random asynchronous delays (all baselines and FoMo variants)
# and run the secant-only variant (FoMo-S) in the pipeline settings.
import itertools
L = []
def extra(o): return ["--dbeta", "0.0"] if o in ("fhb", "fadamw") else []
def fam(o): return "adan" if o == "adan" else ("adam" if "adam" in o else "sgd")
CIF = ["--task", "cifar", "--epochs", "30", "--bs", "256", "--eval_every", "390"]
LR = {"sgd": [0.05, 0.1, 0.2, 0.4], "adam": [5e-4, 1e-3, 2e-3, 4e-3, 8e-3], "adan": [5e-3, 1e-2, 2e-2, 4e-2]}
WD = {"sgd": 5e-4, "adam": 0.05, "adan": 0.02}
NAGPP_SGD = [0.05, 0.1, 0.2, 0.4, 1.0, 2.0]   # the Nesterov-type update scales the step by (1 - beta)
def add(exp, sname, sargs, opts, seeds=(0, 1, 2)):
    for o, s in itertools.product(opts, seeds):
        lrs = NAGPP_SGD if o == "nagpp" else LR[fam(o)]
        for lr in lrs:
            L.append(" ".join(CIF + sargs + ["--opt", o, "--lr", str(lr), "--wd", str(WD[fam(o)]), "--seed", str(s),
                                             "--tag", f"{exp}_{sname}_{o}_lr{lr}_s{s}"] + extra(o)))
R = ["nag", "fhb", "adan", "fadamw", "nagpp", "nagpp_adamw", "pipemare", "pipemare_adamw"]
for D in (4, 8): add("E27", f"D{D}", ["--delay_mode", "random", "--mean_delay", str(D)], R)
add("E28", "S8", ["--delay_mode", "pipeline", "--stages", "8"], ["fsec_adamw"])
add("E28", "S8u2", ["--delay_mode", "pipeline", "--stages", "8", "--delay_unit", "2"], ["fsec_adamw"])
open("jobs_r6.txt", "w").write("\n".join(L) + "\n"); print(len(L))
