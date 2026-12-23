"""practice only: can the forecast be made without two errors that cancel?  Own upper tail for the scale, one common shape from the bag, exponential extension beyond the bag"""
import sys, time
from exam1 import *
def split(T):
    K = len(T); off = ~np.eye(K, dtype=bool); return np.sort(T[off].reshape(K, K - 1), axis=1), np.diag(T).copy()
def bagged(z, Z, ext):
    """share of the bag at or above z; beyond the upper ext share an exponential with the bag's mean excess"""
    Z = np.sort(Z); n = len(Z); p = 1 - np.searchsorted(Z, z, side="left") / n
    if ext: u = Z[int(n * (1 - ext))]; b = (Z[Z > u] - u).mean(); f = (Z > u).mean(); p = np.where(z > u, f * np.exp(-(z - u) / b), p)
    return p
def est(T, Ms):
    X, r = split(T); K = len(T); o = {}; n = K - 1
    mu, sd = X.mean(1), X.std(1, ddof=1); Z = ((X - mu[:, None]) / sd[:, None]).ravel(); z = (r - mu) / sd
    o["pooled"] = bagged(z, Z, 0); o["pooled+ext"] = bagged(z, Z, .02)
    for q in (.5, .75, .9):
        j = int(n * q); u = X[:, j]; e = X[:, j + 1:] - u[:, None]; b = e.mean(1); m = e.shape[1]
        if m < 5: continue
        E = (e / b[:, None]).ravel(); f = m / n; ze = (r - u) / b; low = 1 - np.array([np.searchsorted(X[i], r[i], side="left") for i in range(K)]) / n
        for ext in (0, .05):
            p = np.where(ze > 0, f * bagged(ze, E, ext), low); o["own tail %.2f%s" % (q, "+ext" if ext else "")] = p
    return {k: np.array([((1 - p) ** (M - 1)).mean() for M in Ms]) for k, p in o.items()}
if __name__ == "__main__":
    t = time.time(); name = "smol135"; p = squad(name, "practice"); N = len(p["art"]); Ms = np.array([256, 1024]); g = np.random.default_rng(3); R = {}
    for li in range(5):
        B = bell(p, li); A = hear(B, "a", p["a"][:, li, -1])
        for kind in ("text", "question"):
            Y = hear(B, kind, p["b"][:, li, -1] if kind == "text" else p["q"][:, 0, li]); truth = crowd_curve(beaten_by(Y @ A.T, np.arange(N)), N, Ms)
            for K, reps in ((16, 100), (64, 100), (256, 25)):
                S = {}
                for _ in range(reps):
                    s = g.choice(N, K, replace=False)
                    for k_, v in est(Y[s] @ A[s].T, Ms).items(): S.setdefault(k_, []).append(v)
                for k_, v in S.items(): R.setdefault((K, k_), []).append((np.mean(v, 0) - truth, np.abs(np.array(v) - truth).mean(0)))
    for (K, k_), v in R.items(): b = np.array([x[0] for x in v]); e = np.array([x[1] for x in v]); print("K %3d %-20s bias at 256 %+.3f (%+.3f..%+.3f), at 1024 %+.3f (%+.3f..%+.3f) | error %.3f %.3f" % (K, k_, b[:, 0].mean(), b[:, 0].min(), b[:, 0].max(), b[:, 1].mean(), b[:, 1].min(), b[:, 1].max(), e[:, 0].mean(), e[:, 1].mean()))
    print(N, round(time.time() - t), "s")
