import json, numpy as np
from clinical_delayed import problem
P = problem("cancer"); g = P["g"]; names = P["names"]
out = json.load(open("probe.json"))
res = {}
for tau in [4, 8, 16]:
    cfg = out[f"fhb_{tau}"]["cfg"]; eta = cfg["eta_mult"] / P["L"]; b = cfg["beta"]; a = cfg["alpha"]
    x = P["x0"].copy(); hist = [x.copy() for _ in range(tau + 3)]; prev = x.copy()
    E = {"stale": [], "gamma1": [], "applied": []}; F = {"stale": [], "gamma1": []}
    for t in range(300):
        xs, xs1 = hist[-1 - tau], hist[-2 - tau]
        gs, gs1 = g(xs), g(xs1); gu = gs + a * (gs - gs1); g1 = gs + tau * (gs - gs1)
        if t > tau + 2:
            gt = g(x); n = np.linalg.norm(gt)
            E["stale"].append(np.linalg.norm(gs - gt) / n); E["gamma1"].append(np.linalg.norm(g1 - gt) / n); E["applied"].append(np.linalg.norm(gu - gt) / n)
            F["stale"].append(np.abs(gs - gt)); F["gamma1"].append(np.abs(g1 - gt))
        xn = x + b * (x - prev) - eta * gu; prev, x = x, xn; hist.append(x.copy()); hist.pop(0)
    es, e1 = np.mean(F["stale"], 0), np.mean(F["gamma1"], 0)
    res[tau] = dict(alpha=a, rel_stale=float(np.mean(E["stale"])), rel_gamma1=float(np.mean(E["gamma1"])), rel_applied=float(np.mean(E["applied"])),
                    feat_reduction_median=float(np.median(1 - e1 / es)), feat_reduction=dict(zip(names, (1 - e1 / es).round(3).tolist())), feat_stale=dict(zip(names, es.round(5).tolist())))
    print(f"tau={tau} alpha={a:.1f}  rel.err stale={res[tau]['rel_stale']:.3f}  forecast(gamma=1)={res[tau]['rel_gamma1']:.3f}  applied={res[tau]['rel_applied']:.3f}  median per-feature reduction={res[tau]['feat_reduction_median']:.2f}")
    order = np.argsort(-es)[:6]
    print("   most staleness-damaged:", ", ".join(f"{names[i]} ({es[i]:.4f} -> {e1[i]:.4f})" for i in order))
    least = np.argsort(1 - e1 / es)[:3]
    print("   least forecastable:", ", ".join(f"{names[i]} (red {1 - e1[i] / es[i]:.2f})" for i in least))
json.dump(res, open("probe2.json", "w"))
