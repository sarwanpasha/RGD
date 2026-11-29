# RGD: delayed momentum + gradient forecasting -- quadratic theory (E1) and convex sims (E2)
import numpy as np, json, sys, os, time, itertools
from multiprocessing import Pool
OUT = os.environ.get("LF_OUT", "results")

# ---------------- E1: exact spectral analysis on scalar quadratics ----------------
# x_{t+1} = x_t + b(x_t - x_{t-1}) - eta * G_t,  G_t = lam * (linear comb of stale iterates)
# char poly (times z^{tau+1}):  z^{tau+3} - (1+b) z^{tau+2} + b z^{tau+1} + h * R(z),  h = eta*lam
def R_coeffs(method, b, a):
    # returns coefficients on (x_{t-tau}, x_{t-tau-1}, x_{t-tau-2}) -> powers z^2, z^1, z^0
    if method in ("gd", "hb"):  return (1.0, 0.0, 0.0)
    if method == "fhb":         return (1 + a, -a, 0.0)          # gradient forecast == linear weight extrapolation on quadratics
    if method == "nag":         return (1 + b, -b, 0.0)
    if method == "fnag":        return ((1 + a) * (1 + b), -(1 + a) * b - a * (1 + b), a * b)
    raise ValueError(method)

def spec_radius(method, tau, b, a, hs):
    """hs: array of h=eta*lambda values. returns spectral radius per h (vectorized companion eig)."""
    n = tau + 3
    c0, c1, c2 = R_coeffs(method, b, a)
    hs = np.asarray(hs, float)
    P = np.zeros((hs.size, n + 1))           # descending powers z^n ... z^0
    P[:, 0] = 1.0; P[:, 1] = -(1 + b); P[:, 2] += b
    P[:, n - 2] += hs * c0; P[:, n - 1] += hs * c1; P[:, n] += hs * c2
    C = np.zeros((hs.size, n, n))
    C[:, 0, :] = -P[:, 1:]
    idx = np.arange(n - 1); C[:, idx + 1, idx] = 1.0
    return np.abs(np.linalg.eigvals(C)).max(axis=1)

def worst_rate(method, tau, kappa, eta, b, a, nl=160):
    lam = np.concatenate([np.geomspace(1.0 / kappa, 1.0, nl), np.linspace(1.0 / kappa, 1.0, nl)])
    return spec_radius(method, tau, b, a, eta * lam).max()

def tune(args):
    method, tau, kappa = args
    t0 = time.time()
    if method == "gd": B = [0.0]
    else: B = list(1 - np.geomspace(1e-3, 1.0, 36)) + [0.0]
    A = [0.0] if method in ("gd", "hb", "nag") else list(np.linspace(0, 2.5 * max(tau, 1), 21))
    H = np.geomspace(1e-3, 50, 70)
    best = (2.0, None)
    for b in B:
        for a in A:
            for eta in H:
                r = worst_rate(method, tau, kappa, eta, b, a, nl=40)
                if r < best[0]: best = (r, (eta, b, a))
    # local refine (coordinate pattern search) with dense lambda grid
    eta, b, a = best[1]; r = worst_rate(method, tau, kappa, eta, b, a)
    steps = [0.3, 0.3, 0.5]
    for it in range(60):
        improved = False
        for k in range(3):
            for s in (+1, -1):
                p = [np.log(eta), np.log(max(1 - b, 1e-6)), a]
                p[k] += s * steps[k]
                e2, b2, a2 = np.exp(p[0]), 1 - np.exp(p[1]), p[2]
                if method == "gd" and k == 1: continue
                if A == [0.0] and k == 2: continue
                if not (0 <= b2 < 1 and a2 >= 0): continue
                r2 = worst_rate(method, tau, kappa, e2, b2, a2)
                if r2 < r: eta, b, a, r, improved = e2, b2, a2, r2, True
        if not improved: steps = [s / 2 for s in steps]
        if max(steps) < 1e-3: break
    iters = float(1.0 / max(1 - r, 1e-12))
    return dict(method=method, tau=tau, kappa=kappa, rho=float(r), iters=iters, eta=float(eta), beta=float(b),
                alpha=float(a), secs=time.time() - t0)

def stability_map(args):
    method, tau, b = args
    alphas = np.linspace(0, 3 * max(tau, 1), 61)
    hs = np.geomspace(1e-3, 100, 400)
    edge = []
    for a in alphas:
        r = spec_radius(method, tau, b, a, hs)
        bad = np.where(r >= 1 - 1e-9)[0]
        edge.append(float(hs[bad[0]]) if bad.size else float("inf"))
    return dict(method=method, tau=tau, beta=b, alphas=alphas.tolist(), h_edge=edge)

def run_e1(ncpu):
    os.makedirs(OUT, exist_ok=True)
    taus = [0, 1, 2, 3, 4, 6, 8, 12, 16]
    kappas = [float(k) for k in np.geomspace(10, 1e4, 10)]
    methods = ["gd", "hb", "nag", "fhb", "fnag"]
    jobs = [(m, t, k) for m in methods for t in taus for k in kappas]
    with Pool(ncpu) as p:
        res = []
        for i, r in enumerate(p.imap_unordered(tune, jobs)):
            res.append(r); print(json.dumps(r), flush=True)
            if i % 20 == 0: json.dump(res, open(f"{OUT}/e1_tuned.json", "w"))
    json.dump(res, open(f"{OUT}/e1_tuned.json", "w"))
    mjobs = [(m, t, b) for m in ["fhb", "fnag"] for t in [0, 1, 2, 4, 8] for b in [0.0, 0.5, 0.9, 0.99]]
    with Pool(ncpu) as p: maps = p.map(stability_map, mjobs)
    json.dump(maps, open(f"{OUT}/e1_maps.json", "w"))

# ---------------- E2: delayed iterations on real convex problems ----------------
def make_problem(name, seed=0):
    rng = np.random.default_rng(seed)
    if name.startswith("quad"):
        kappa = float(name.split("_")[1]); d = 500
        Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        ev = np.geomspace(1.0 / kappa, 1.0, d)
        A = (Q * ev) @ Q.T; xs = rng.standard_normal(d); bvec = A @ xs
        f = lambda x: 0.5 * x @ A @ x - bvec @ x
        g = lambda x: A @ x - bvec
        return dict(f=f, g=g, x0=np.zeros(d), L=1.0, fstar=f(xs))
    if name.startswith("logreg") or name.startswith("lsq"):
        D = np.load(os.environ.get("LF_DATA", "data") + "/mnist_small.npz")
        X, y = D["X"].astype(np.float64), D["y"]
        n, d = X.shape; reg = 1e-3 if name.endswith("hi") else 1e-4
        L_est = np.linalg.eigvalsh(X.T @ X / n).max()
        if name.startswith("lsq"):
            Y = np.eye(10)[y]
            def g(w):
                W = w.reshape(d, 10); return (X.T @ (X @ W - Y) / n + reg * W).ravel()
            def f(w):
                W = w.reshape(d, 10); return 0.5 * np.mean(np.sum((X @ W - Y) ** 2, 1)) + 0.5 * reg * np.sum(W * W)
            L = L_est + reg
        else:
            def f(w):
                Z = X @ w.reshape(d, 10); Z -= Z.max(1, keepdims=True)
                return np.mean(np.log(np.exp(Z).sum(1)) - Z[np.arange(n), y]) + 0.5 * reg * w @ w
            def g(w):
                W = w.reshape(d, 10); Z = X @ W; Z -= Z.max(1, keepdims=True)
                Pm = np.exp(Z); Pm /= Pm.sum(1, keepdims=True); Pm[np.arange(n), y] -= 1
                return (X.T @ Pm / n + reg * W).ravel()
            L = 0.5 * L_est + reg
        return dict(f=f, g=g, x0=np.zeros(d * 10), L=L, fstar=None)

def run_delayed(prob, method, tau, eta, b, a, T, dc_lam=0.0):
    g = prob["g"]; x = prob["x0"].copy(); hist = [x.copy()] * (tau + 3); prev = x.copy()
    gprev = None; vals = []; f = prob["f"]
    for t in range(T):
        xs, xs1 = hist[-1 - tau], hist[-2 - tau]
        if method == "wpred":            # gradient at linearly extrapolated stale weights
            gt = g(xs + a * (xs - xs1))
        elif method == "nag":
            xs2 = hist[-3 - tau]; gt = g(xs + b * (xs - xs1))
        else:
            gt = g(xs)
        if method == "fhb":
            gs1 = gprev if gprev is not None else gt
            gt_use = gt + a * (gt - gs1)
        elif method == "dcasgd":
            gt_use = gt + dc_lam * gt * gt * (x - xs)
        else:
            gt_use = gt
        gprev = gt
        xn = x + b * (x - prev) - eta * gt_use
        prev, x = x, xn; hist.append(x.copy()); hist.pop(0)
        if not np.all(np.isfinite(x)) or np.abs(x).max() > 1e8: return vals + [np.inf] * (T // 10 - len(vals))
        if t % 10 == 9: vals.append(float(f(x)))
    return vals

def e2_job(args):
    pname, method, tau, eta_m, b, a, dcl, T = args
    try:
        prob = make_problem(pname)
        with np.errstate(all="ignore"):
            vals = run_delayed(prob, method, tau, eta_m / prob["L"], b, a, T, dcl)
    except Exception as e:
        import traceback; return dict(prob=pname, method=method, tau=tau, err=traceback.format_exc())
    return dict(prob=pname, method=method, tau=tau, eta_mult=eta_m, beta=b, alpha=a, dc_lam=dcl, T=T, curve=vals)

def run_e2(ncpu, probs=None):
    os.makedirs(OUT, exist_ok=True)
    probs = probs or ["quad_100", "quad_1000", "lsq_mnist", "logreg_mnist"]
    tagp = "_".join(probs)
    taus = [0, 1, 2, 4, 8]
    jobs = []
    for p in probs:
        T = 3000 if p.startswith("quad") else 2000
        for tau in taus:
            for eta_m in np.geomspace(0.03, 10, 10):
                for b in [0.0, 0.5, 0.8, 0.9, 0.95, 0.98]:
                    jobs.append((p, "hb", tau, eta_m, b, 0.0, 0.0, T))
                    jobs.append((p, "nag", tau, eta_m, b, 0.0, 0.0, T))
                    for dcl in [0.3, 3.0]:
                        jobs.append((p, "dcasgd", tau, eta_m, b, 0.0, dcl, T))
                    for gam in [0.5, 1.0, 1.5]:
                        a = gam * max(tau, 1)
                        jobs.append((p, "fhb", tau, eta_m, b, a, 0.0, T))
                        jobs.append((p, "wpred", tau, eta_m, b, a, 0.0, T))
    print("E2 jobs", len(jobs), flush=True)
    res = []
    with Pool(ncpu) as pool:
        for i, r in enumerate(pool.imap_unordered(e2_job, jobs, chunksize=4)):
            res.append(r)
            if i % 500 == 0:
                print(i, flush=True); json.dump(res, open(f"{OUT}/e2_runs_{tagp}.json", "w"))
    json.dump(res, open(f"{OUT}/e2_runs_{tagp}.json", "w"))

if __name__ == "__main__":
    which = sys.argv[1]; ncpu = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    if which == "e1": run_e1(ncpu)
    if which == "e2": run_e2(ncpu, sys.argv[2:] or None)
    if which == "e1test":
        print(tune(("hb", 1, 100.0))); print(tune(("fhb", 1, 100.0)))
