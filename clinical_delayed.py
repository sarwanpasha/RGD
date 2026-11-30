# Delayed full-batch optimization on real biomedical data (Wisconsin breast cancer, sklearn) + interpretability probes
import numpy as np, json, sys
from multiprocessing import Pool
from sklearn.datasets import load_breast_cancer, load_digits
def problem(name):
    if name == "cancer":
        D = load_breast_cancer(); X = D.data; y = D.target.astype(float); names = list(D.feature_names)
        X = (X - X.mean(0)) / X.std(0); X = np.c_[X, np.ones(len(X))]; names.append("bias"); reg = 1e-3
        n, d = X.shape
        def f(w):
            z = X @ w; return np.mean(np.logaddexp(0, z) - y * z) + 0.5 * reg * w @ w
        def g(w):
            z = X @ w; p = 1 / (1 + np.exp(-z)); return X.T @ (p - y) / n + reg * w
        H = X.T @ X / (4 * n) + reg * np.eye(d); L = np.linalg.eigvalsh(H).max()
        return dict(f=f, g=g, x0=np.zeros(d), L=L, names=names)
def run(prob, method, tau, eta, b, a, T, dcl=0.0, probe=False):
    g = prob["g"]; f = prob["f"]; x = prob["x0"].copy(); hist = [x.copy() for _ in range(tau + 3)]; prev = x.copy(); gprev = None
    vals, rec = [], []
    for t in range(T):
        xs, xs1 = hist[-1 - tau], hist[-2 - tau]
        if method == "wpred": gt = g(xs + a * (xs - xs1))
        elif method == "nag": gt = g(xs + b * (xs - xs1))
        else: gt = g(xs)
        if method == "fhb": gu = gt + a * (gt - (g(xs1)))
        elif method == "dcasgd": gu = gt + dcl * gt * gt * (x - xs)
        else: gu = gt
        if probe and t % 5 == 0 and t > tau + 2:
            gtrue = g(x); stale = g(xs)
            vt = xs - xs1; D = (x - xs) - tau * vt
            rec.append(dict(t=t, err_used=np.abs(gu - gtrue).tolist(), err_stale=np.abs(stale - gtrue).tolist(),
                            nerr_used=float(np.linalg.norm(gu - gtrue)), nerr_stale=float(np.linalg.norm(stale - gtrue)),
                            disp=float(np.linalg.norm(x - xs)), accel=float(np.linalg.norm(D)), gnorm=float(np.linalg.norm(gtrue))))
        xn = x + b * (x - prev) - eta * gu; prev, x = x, xn; hist.append(x.copy()); hist.pop(0)
        if not np.all(np.isfinite(x)) or np.abs(x).max() > 1e8: return vals + [np.inf] * (T // 10 - len(vals)), rec
        if t % 10 == 9: vals.append(float(f(x)))
    return vals, rec
P = problem("cancer")
def job(args):
    m, tau, em, b, a, dcl = args
    c, _ = run(P, m, tau, em / P["L"], b, a, 3000, dcl); return dict(method=m, tau=tau, eta_mult=em, beta=b, alpha=a, dcl=dcl, curve=c)
if __name__ == "__main__":
    jobs = []
    for tau in [0, 2, 4, 8, 16]:
        for em in np.geomspace(0.01, 10, 13):
            for b in [0.0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99]:
                jobs += [("hb", tau, em, b, 0.0, 0.0), ("nag", tau, em, b, 0.0, 0.0)]
                jobs += [("dcasgd", tau, em, b, 0.0, d) for d in (0.3, 3.0)]
                for gam in (0.5, 1.0, 1.5, 2.0, 2.5):
                    a = gam * max(tau, 1); jobs += [("fhb", tau, em, b, a, 0.0), ("wpred", tau, em, b, a, 0.0)]
    print(len(jobs), flush=True)
    with Pool(2) as p: res = p.map(job, jobs, chunksize=20)
    json.dump(res, open("cancer_runs.json", "w")); print("done")
