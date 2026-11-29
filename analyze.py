# Summaries for E1-E5. usage: python analyze.py RESULTS_DIR
import json, glob, sys, os, collections, math
import numpy as np
R = sys.argv[1]

def e1():
    fn = f"{R}/e1_tuned.json"
    if not os.path.exists(fn): print("E1 missing"); return
    res = json.load(open(fn)); T = collections.defaultdict(dict)
    for r in res: T[(r["method"], r["tau"])][r["kappa"]] = r
    print(f"E1: {len(res)} tuned configs. iterations ~ 1/(1-rho) (tuned over eta,beta,alpha)")
    ks = sorted({r["kappa"] for r in res})
    for tau in sorted({r["tau"] for r in res}):
        print(f" tau={tau}")
        for m in ["gd", "hb", "nag", "fhb", "fnag"]:
            row = T.get((m, tau), {})
            its = [row[k]["iters"] if k in row else float("nan") for k in ks]
            v = [(math.log(k), math.log(i)) for k, i in zip(ks, its) if i == i]
            slope = np.polyfit(*zip(*v), 1)[0] if len(v) > 2 else float("nan")
            print(f"   {m:5s} slope(log it/log k)={slope:5.2f} | " + " ".join(f"{i:8.1f}" for i in its))
    print("   kappas:", " ".join(f"{k:8.0f}" for k in ks))

def e2():
    fns = glob.glob(f"{R}/e2_runs_*.json")
    if not fns: print("E2 missing"); return
    res = [r for fn in fns for r in json.load(open(fn)) if "curve" in r]
    best = {}
    for r in res:
        c = np.array(r["curve"], float)
        if c.size == 0 or not np.isfinite(c[-1]): continue
        key = (r["prob"], r["tau"], r["method"])
        # metric: final objective (lower better); tie -> area under curve
        score = (c[-1], np.mean(c))
        if key not in best or score < best[key][0]: best[key] = (score, r)
    fstar = {}
    for (p, t, m), (s, r) in best.items(): fstar[p] = min(fstar.get(p, 1e18), s[0])
    print(f"E2: {len(res)} runs. best-tuned final suboptimality f - f_best_overall (lower=better)")
    for p in sorted({k[0] for k in best}):
        print(" ", p)
        for t in sorted({k[1] for k in best if k[0] == p}):
            row = []
            for m in ["hb", "nag", "dcasgd", "wpred", "fhb"]:
                if (p, t, m) in best:
                    s, r = best[(p, t, m)]; row.append(f"{m}={s[0]-fstar[p]:.2e}(b{r['beta']},a{r['alpha']:.1f})")
            print(f"   tau={t}: " + "  ".join(row))

def dl(prefix, metric, higher=True):
    files = glob.glob(f"{R}/{prefix}_*.json")
    if not files: print(prefix, "none yet"); return
    rows = collections.defaultdict(list)
    for f in files:
        d = json.load(open(f)); a = d["args"]; tag = a["tag"]
        parts = tag.split("_"); setting = parts[1]; method = "_".join(parts[2:-2])
        log = d["log"]
        if d["err"]: val = "ERR"
        elif log and log[-1].get("diverged"): val = "DIV"
        elif log and metric in log[-1]: val = log[-1][metric]
        else: val = "RUNNING?"
        rows[(setting, method)].append((a["lr"], a["seed"], val))
    print(f"{prefix}: {len(files)} runs ({metric}); best lr per (setting, method), mean over seeds at that lr")
    for (s, m) in sorted(rows):
        by_lr = collections.defaultdict(list)
        for lr, sd, v in rows[(s, m)]:
            if isinstance(v, float): by_lr[lr].append(v)
        if by_lr:
            pick = (max if higher else min)(by_lr, key=lambda lr: np.mean(by_lr[lr]))
            vals = by_lr[pick]
            print(f"  {s:5s} {m:16s} best_lr={pick:<8g} {np.mean(vals):.4f} ± {np.std(vals):.4f} (n={len(vals)})  all: " +
                  " ".join(f"{lr:g}:{np.mean(v):.3f}" for lr, v in sorted(by_lr.items())) +
                  ("  [" + ",".join(str(v) for _, _, v in rows[(s, m)] if not isinstance(v, float)) + "]" if any(not isinstance(v, float) for _, _, v in rows[(s, m)]) else ""))
        else:
            print(f"  {s:5s} {m:16s} " + ",".join(str(v) for _, _, v in rows[(s, m)]))

if __name__ == "__main__":
    what = sys.argv[2] if len(sys.argv) > 2 else "all"
    if what in ("all", "e1"): e1()
    if what in ("all", "e2"): e2()
    if what in ("all", "dl"):
        dl("E3", "test_acc"); dl("E4", "val_bpc", higher=False); dl("E5", "test_acc")
