# ImageNet-1k, ResNet-50 (25.6M parameters), 8-stage asynchronous pipeline (per-stage delays 7..0), 16 epochs at 128 px
import itertools
L = []; EP = 16; BS = 512; SPE = 1281167 // BS
BASE = ["--task", "imagenet", "--epochs", str(EP), "--bs", str(BS), "--eval_every", str(2 * SPE), "--res", "144", "--crop", "128", "--workers", "10"]
def extra(o): return ["--dbeta", "0.0"] if o in ("fhb", "fadamw") else []
def add(sname, sargs, opts, lrs, wd, seeds=(0,)):
    for o, lr, seed in itertools.product(opts, lrs, seeds):
        L.append(" ".join(BASE + sargs + ["--opt", o, "--lr", str(lr), "--wd", str(wd), "--seed", str(seed), "--tag", f"E22_{sname}_{o}_lr{lr}_s{seed}"] + extra(o)))
PIPE = ["--delay_mode", "pipeline", "--stages", "8"]
add("S8", PIPE, ["sgdm", "nag", "wpred", "fhb", "pipemare", "nagpp"], [0.2, 0.4], 5e-5)
add("S8", PIPE, ["adamw", "wpred_adamw", "fadamw"], [1e-3, 2e-3], 0.05)
add("S1", ["--delay_mode", "pipeline", "--stages", "1"], ["sgdm"], [0.2, 0.4], 5e-5)
open("jobs_imagenet.txt", "w").write("\n".join(L) + "\n"); print(len(L), "jobs")
