# Round 5: FoMo-H (delay-adaptive forecasting) at scale, extra seeds for ImageNet and the 124M language model,
# FoMo-H on the biological sequence tasks and the SGD form of FoMo-H in CIFAR-10 pipelines.
import itertools
def extra(o): return ["--dbeta", "0.0"] if o in ("fhb", "fadamw") else []
def line(base, o, lr, wd, seed, tag): return " ".join(base + ["--opt", o, "--lr", str(lr), "--wd", str(wd), "--seed", str(seed), "--tag", tag] + extra(o))
# ImageNet-1k, ResNet-50, 8-stage pipeline (same protocol as make_jobs_imagenet.py)
SPE = 1281167 // 512
IN = ["--task", "imagenet", "--epochs", "16", "--bs", "512", "--eval_every", str(2 * SPE), "--res", "144", "--crop", "128", "--workers", "10"]
P8 = ["--delay_mode", "pipeline", "--stages", "8"]; P1 = ["--delay_mode", "pipeline", "--stages", "1"]
J = []
for o, lr in itertools.product(["fhyb"], [0.2, 0.4]):
    for s in range(3): J.append(line(IN + P8, o, lr, 5e-5, s, f"E22_S8_{o}_lr{lr}_s{s}"))
for o, lr in itertools.product(["fhyb_adamw"], [0.001, 0.002]):
    for s in range(3): J.append(line(IN + P8, o, lr, 0.05, s, f"E22_S8_{o}_lr{lr}_s{s}"))
best = {"sgdm": 0.4, "nag": 0.4, "wpred": 0.4, "fhb": 0.4, "pipemare": 0.4, "nagpp": 0.4, "adamw": 0.002, "wpred_adamw": 0.002, "fadamw": 0.002}
for o, lr in best.items():
    for s in (1, 2): J.append(line(IN + P8, o, lr, 0.05 if "adam" in o else 5e-5, s, f"E22_S8_{o}_lr{lr}_s{s}"))
for s in (1, 2): J.append(line(IN + P1, "sgdm", 0.4, 5e-5, s, f"E22_S1_sgdm_lr0.4_s{s}"))
open("jobs_r5_imagenet.txt", "w").write("\n".join(J) + "\n")
# 124M byte-level transformer on enwik8, 8-stage pipeline
GPT = ["--task", "lm", "--data", "enwik8", "--steps", "20000", "--bs", "32", "--ctx", "512", "--clip", "1.0", "--eval_every", "2000",
       "--d_model", "768", "--n_layers", "12", "--n_heads", "12"]
G = [line(GPT + P8, "fhyb_adamw", 3e-4, 0.1, s, f"E21_S8_fhyb_adamw_lr0.0003_s{s}") for s in range(3)]
for o in ["adamw", "wpred_adamw", "fadamw", "fadamw_sb", "pipemare_adamw", "nagpp_adamw"]:
    G.append(line(GPT + P8, o, 3e-4, 0.1, 2, f"E21_S8_{o}_lr0.0003_s2"))
G.append(line(GPT + P8, "adan", 1e-3, 0.02, 2, "E21_S8_adan_lr0.001_s2")); G.append(line(GPT + P1, "adamw", 3e-4, 0.1, 2, "E21_S1_adamw_lr0.0003_s2"))
open("jobs_r5_lm.txt", "w").write("\n".join(G) + "\n")
# FoMo-H on the sequence-classification tasks (6-layer encoders) and the SGD form of FoMo-H on CIFAR-10 pipelines
CLS = ["--task", "cls", "--steps", "20000", "--bs", "64", "--clip", "1.0", "--eval_every", "2000", "--d_model", "384", "--n_layers", "6", "--n_heads", "6"]
CIF = ["--task", "cifar", "--epochs", "30", "--bs", "256", "--eval_every", "390"]
B = []
for (exp, data), lr, s in itertools.product([("E20P", "protein_species"), ("E20D", "dna_promoter"), ("E20E", "protein_ec")], [2.5e-4, 5e-4], range(3)):
    B.append(line(CLS + ["--data", data] + P8, "fhyb_adamw", lr, 0.05, s, f"{exp}_S8_fhyb_adamw_lr{lr}_s{s}"))
for (sn, sa), lr, s in itertools.product([("S8", ["--stages", "8"]), ("S8u2", ["--stages", "8", "--delay_unit", "2"])], [0.05, 0.1, 0.2], range(3)):
    B.append(line(CIF + ["--delay_mode", "pipeline"] + sa, "fhyb", lr, 5e-4, s, f"E18_{sn}_fhyb_lr{lr}_s{s}"))
open("jobs_r5_small.txt", "w").write("\n".join(B) + "\n")
print(len(J), len(G), len(B))
