"""practice only: the second forecast.  Own level and own spread from the loudest c*sqrt(K) strangers of each question, common shape from the bag, exponential beyond the bag"""
import sys, time
from exam1 import *
from pilot15 import split, bagged
def second(T, Ms, c=2., ext=.05):
    X, r = split(T); K = len(T); n = K - 1; k = int(round(c * K ** .5)); u = X[:, n - k - 1]; e = X[:, n - k:] - u[:, None]; b = e.mean(1); z = (r - u) / b
    p = np.where(z > 0, k / n * bagged(z, (e / b[:, None]).ravel(), ext), (X >= r[:, None]).mean(1)); return np.array([((1 - p) ** (M - 1)).mean() for M in Ms])
if __name__ == "__main__":
    t = time.time(); name = "smol135"; p = squad(name, "practice"); N = len(p["art"]); Ms = np.array([256, 1024]); g = np.random.default_rng(4); R = {}
    for li in range(5):
        B = bell(p, li); A = hear(B, "a", p["a"][:, li, -1])
        for kind in ("text", "question"):
            Y = hear(B, kind, p["b"][:, li, -1] if kind == "text" else p["q"][:, 0, li]); truth = crowd_curve(beaten_by(Y @ A.T, np.arange(N)), N, Ms)
            for K, reps in ((16, 100), (32, 100), (64, 100), (128, 50), (256, 25), (512, 12)):
                S = {}
                for _ in range(reps):
                    s = g.choice(N, K, replace=False); T = Y[s] @ A[s].T
                    for c in (1.5, 2., 2.5):
                        for ext in (.05, .1): S.setdefault((c, ext), []).append(second(T, Ms, c, ext))
                    S.setdefault("pooled", []).append(pooled(T, Ms)[0])
                for k_, v in S.items(): R.setdefault((K, k_), []).append((np.mean(v, 0) - truth, np.abs(np.array(v) - truth).mean(0)))
    for (K, k_), v in R.items(): b = np.array([x[0] for x in v]); e = np.array([x[1] for x in v]); print("K %3d %-14s bias at 256 %+.3f (%+.3f..%+.3f), at 1024 %+.3f (%+.3f..%+.3f) | error %.3f %.3f" % (K, k_, b[:, 0].mean(), b[:, 0].min(), b[:, 0].max(), b[:, 1].mean(), b[:, 1].min(), b[:, 1].max(), e[:, 0].mean(), e[:, 1].mean()))
    print(N, round(time.time() - t), "s")
