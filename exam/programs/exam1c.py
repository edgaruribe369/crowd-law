"""Added after the marks: the regression method of Zheng, Achanta and Benjamini (JMLR 2018), "ClassExReg", on the same task as exam 1.   usage: exam1c.py MODEL [DRAWS]
Their recipe: 1 - accuracy(k) = sum of beta_l H_l(k), H_l(k) = (k-1) * integral of h_l(u) u^(k-2), h_l(u) = Phi((Phi^-1(u) - t_l)/h) plus a constant, beta >= 0 (so that D is a distribution function),
fitted to the average test accuracies for k = 2..K; the width h in {.1, ..., 1} is chosen by extrapolating from random halves to K; knots h/2 apart, the largest at Phi^-1(1 - 1/K^2)."""
import sys, time, json
from exam1 import *
from scipy.special import ndtri
from scipy.optimize import nnls
trap = getattr(np, "trapezoid", None) or np.trapz
K = 64; HS = np.round(np.arange(.1, 1.01, .1), 1)
def moments(ks, h, top):
    """H_l(k) by integration over s with u = 1 - exp(-s), fine near u = 1 where large k look"""
    s = np.concatenate([np.linspace(1e-6, 2, 1500), np.linspace(2.001, 30, 6000)]); u = -np.expm1(-s); du = np.exp(-s); q = -ndtri(du); t = np.arange(-top, top + h / 4, h / 2); B = np.vstack([ndtr((q[None] - t[:, None]) / h), np.ones(len(s))])
    return np.array([trap((k - 1) * B * np.exp((k - 2) * np.log(np.maximum(u, 1e-300))) * du, s, axis=1) for k in ks])
def main():
    name = sys.argv[1]; draws = int(sys.argv[2]) if len(sys.argv) > 2 else 50; t0 = time.time(); p = squad(name, "practice"); e = squad(name, "exam"); N = len(e["art"]); Ms = MS[MS < N]; g = np.random.default_rng(65); ka = np.arange(2, K + 1); kb = np.arange(2, K // 2 + 1); top = lambda k: ndtri(1 - 1 / k ** 2)
    full = {h: (moments(ka, h, top(K)), moments(Ms, h, top(K))) for h in HS}; half = {h: (moments(kb, h, top(K // 2)), moments([K], h, top(K // 2))) for h in HS}; out = []
    ex = json.load(open(WORK + "exam1_%s_exam.json" % name))["rows"]
    for li in range(5):
        B = bell(p, li); A = hear(B, "a", e["a"][:, li, -1])
        for kind in ("text", "question"):
            Y = hear(B, kind, e["b"][:, li, -1] if kind == "text" else e["q"][:, 0, li]); truth = np.array(next(r for r in ex if r["layer"] == models.layers(name)[li] and r["kind"] == kind)["truth"]); R, P, W = [], [], []
            for _ in range(draws):
                s = g.choice(N, K, replace=False); T = Y[s] @ A[s].T; y = 1 - crowd_curve(beaten_by(T, np.arange(K)), K, ka); err = {h: 0. for h in HS}
                for _ in range(10):
                    z = g.choice(K, K // 2, replace=False); yh = 1 - crowd_curve(beaten_by(T[np.ix_(z, z)], np.arange(K // 2)), K // 2, kb)
                    for h in HS: b, _r = nnls(half[h][0], yh); err[h] += (half[h][1] @ b - y[-1])[0] ** 2
                h = min(err, key=err.get); b, _r = nnls(full[h][0], y); R.append(np.clip(1 - full[h][1] @ b, 0, 1)); W.append(h); P.append(pooled(T, Ms)[0])
            R, P = np.array(R), np.array(P); j = list(Ms).index(1024); row = {"model": name, "layer": models.layers(name)[li], "kind": kind, "M": Ms.tolist(), "truth": truth.tolist(), "draws": draws, "width": float(np.median(W))}
            for n, X in (("regression (Zheng 2018)", R), ("pooled tail, same draws", P)): row[n] = {"mean": X.mean(0).tolist(), "mean abs error": np.abs(X - truth).mean(0).tolist()}
            out.append(row); print(row["layer"], kind, "truth %.3f | regression %.3f (%.3f) | pooled tail %.3f (%.3f) | width %.1f" % (truth[j], R.mean(0)[j], np.abs(R - truth).mean(0)[j], P.mean(0)[j], np.abs(P - truth).mean(0)[j], np.median(W)), round(time.time() - t0), "s", flush=True)
            json.dump(out, open(WORK + "exam1c_%s.json" % name, "w"), indent=1)
    j = 3; print("average error at 1024: regression %.4f, pooled tail %.4f" % (np.mean([r["regression (Zheng 2018)"]["mean abs error"][j] for r in out]), np.mean([r["pooled tail, same draws"]["mean abs error"][j] for r in out])))
if __name__ == "__main__": main()
