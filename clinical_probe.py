import json, numpy as np
from clinical_delayed import problem, run
P = problem("cancer"); R = json.load(open("cancer_runs.json"))
def bestcfg(tau, m):
    b = None
    for r in R:
        if r["tau"] != tau or r["method"] != m: continue
        c = np.array(r["curve"], float)
        if not np.isfinite(c[-1]): continue
        s = (c[-1], c.mean())
        if b is None or s < b[0]: b = (s, r)
    return b[1]
out = {}
for tau in [4, 8, 16]:
    for m in ["hb", "wpred", "fhb"]:
        r = bestcfg(tau, m)
        _, rec = run(P, m, tau, r["eta_mult"] / P["L"], r["beta"], r["alpha"], 600, probe=True)
        out[f"{m}_{tau}"] = dict(cfg=r | {"curve": None}, rec=rec)
json.dump(out, open("probe.json", "w"))
names = P["names"]
for tau in [4, 8, 16]:
    print("== tau", tau)
    for m in ["hb", "wpred", "fhb"]:
        rec = out[f"{m}_{tau}"]["rec"][:60]   # first 300 iterations (transient where staleness matters)
        rel_used = np.mean([q["nerr_used"] / q["gnorm"] for q in rec]); rel_stale = np.mean([q["nerr_stale"] / q["gnorm"] for q in rec])
        cd = np.corrcoef([q["disp"] for q in rec], [q["nerr_stale"] for q in rec])[0, 1]
        ca = np.corrcoef([q["accel"] for q in rec], [q["nerr_used"] for q in rec])[0, 1]
        print(f"  {m:6s} rel.err applied={rel_used:.3f} stale={rel_stale:.3f} corr(disp,stale_err)={cd:.2f} corr(accel,applied_err)={ca:.2f} mean|D|/disp={np.mean([q['accel']/max(q['disp'],1e-12) for q in rec]):.3f}")
# per-feature staleness damage and repair (tau=8, fhb trajectory)
rec = out["fhb_8"]["rec"][:60]
es = np.mean([q["err_stale"] for q in rec], 0); eu = np.mean([q["err_used"] for q in rec], 0)
order = np.argsort(-es)
print("top staleness-damaged features (mean |stale-true| grad err), and error after forecast:")
for i in order[:8]: print(f"   {names[i]:28s} stale={es[i]:.4f} forecast={eu[i]:.4f} reduction={1-eu[i]/es[i]:.2f}")
print("median per-feature reduction", np.median(1 - eu / es))
