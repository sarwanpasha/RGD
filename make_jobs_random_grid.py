# Rounds 7-9: extend the learning-rate grid downward for every method under random asynchronous delays,
# because several optima lay at the smallest value of the original grids.
import itertools
def extra(o): return ["--dbeta", "0.0"] if o in ("fhb", "fadamw") else []
def fam(o): return "adan" if o == "adan" else ("adam" if "adam" in o else "sgd")
CIF = ["--task", "cifar", "--epochs", "30", "--bs", "256", "--eval_every", "390"]
WD = {"sgd": 5e-4, "adam": 0.05, "adan": 0.02}
OPTS = ["sgdm", "nag", "wpred", "pipemare", "nagpp", "fhb", "fhyb", "adamw", "adan", "wpred_adamw", "pipemare_adamw", "nagpp_adamw",
        "fadamw", "fadamw_sb", "fsec_adamw", "fhyb_adamw"]
def lines(exp, lr, cfg):
    out = []
    for (D, o), s in itertools.product(cfg, (0, 1, 2)):
        for x in lr[fam(o)]:
            out.append(" ".join(CIF + ["--delay_mode", "random", "--mean_delay", str(D), "--opt", o, "--lr", str(x), "--wd", str(WD[fam(o)]),
                                       "--seed", str(s), "--tag", f"{exp}_D{D}_{o}_lr{x}_s{s}"] + extra(o)))
    return out
ALL = [(D, o) for D in (4, 8) for o in OPTS]
r7 = lines("E29", {"sgd": [0.0125, 0.025], "adam": [1.25e-4, 2.5e-4], "adan": [1.25e-3, 2.5e-3]}, ALL)
r8 = lines("E30", {"sgd": [0.003125, 0.00625], "adam": [3.125e-5, 6.25e-5], "adan": [3.125e-4, 6.25e-4]}, ALL)
EDGE = [(8, o) for o in ("sgdm", "nag", "wpred", "pipemare", "fhb", "adan")] + [(4, "sgdm"), (4, "fhb")]
r9 = lines("E31", {"sgd": [0.00078125, 0.0015625], "adan": [7.8125e-5, 1.5625e-4]}, EDGE)
for name, L in (("jobs_r7.txt", r7), ("jobs_r8.txt", r8), ("jobs_r9.txt", r9)):
    open(name, "w").write("\n".join(L) + "\n"); print(name, len(L))
