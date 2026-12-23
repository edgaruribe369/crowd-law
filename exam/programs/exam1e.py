"""EXAM 1, extra (no mark, added 19:00 after the marks were met): the number of contexts itself, and an error bar that anybody can calculate from their own 64 contexts.   usage: exam1e.py MODEL [practice]
M50, M90: number of contexts among which the right bell still wins in 50% or 90% of the cases, read off the forecast curve and off the true curve in the same way.
Error bar: spread of the 64 questions' own forecasts divided by the root of 64 ("rows"), and the jackknife over contexts ("leave one out")."""
import sys, time, json
from exam1 import *
from pilot16 import second, split, bagged
def each(T, Ms, c=1.5, ext=.1):
    """the second forecast, but for every question on its own: [question, M]"""
    X, r = split(T); K = len(T); n = K - 1; k = int(round(c * K ** .5)); u = X[:, n - k - 1]; e = X[:, n - k:] - u[:, None]; b = e.mean(1); z = (r - u) / b
    p = np.where(z > 0, k / n * bagged(z, (e / b[:, None]).ravel(), ext), (X >= r[:, None]).mean(1)); return np.exp(np.log1p(-np.minimum(p, 1 - 1e-12))[:, None] * (np.asarray(Ms, float) - 1)[None])
def cross(grid, P, level):
    """number of contexts where the falling curve P crosses the level, straight line in ln M between the grid points"""
    k = np.where(P < level)[0]
    if len(k) == 0: return float(grid[-1])
    k = k[0]
    if k == 0: return float(grid[0])
    f = (P[k - 1] - level) / (P[k - 1] - P[k]); return float(np.exp(np.log(grid[k - 1]) * (1 - f) + np.log(grid[k]) * f))
def main():
    name = sys.argv[1]; part = "practice" if "practice" in sys.argv else "exam"; t = time.time(); p = squad(name, "practice"); e = squad(name, part); N = len(e["art"]); g = np.random.default_rng(1900); out = []; grid = np.unique(np.round(2 ** np.arange(1, 17.01, .25)).astype(int)); K = 64; J = 40
    for li in range(5):
        B = bell(p, li); A = hear(B, "a", e["a"][:, li, -1])
        for kind in ("text", "question"):
            Y = hear(B, kind, e["b"][:, li, -1] if kind == "text" else e["q"][:, 0, li]); r = np.concatenate([beaten_by(Y[i:i + 1024] @ A.T, np.arange(i, min(N, i + 1024))) for i in range(0, N, 1024)]); true_grid = grid[grid <= N]; C = crowd_curve(r, N, true_grid); truth = crowd_curve(r, N, [1024])[0]
            row = {"model": name, "layer": models.layers(name)[li], "kind": kind, "pool": int(N)}; M5, M9, F, S1, S2 = [], [], [], [], []
            for d in range(200):
                s = g.choice(N, K, replace=False); T = Y[s] @ A[s].T; E = each(T, grid); P = E.mean(0); M5.append(cross(grid, P, .5)); M9.append(cross(grid, P, .9)); q = each(T, [1024])[:, 0]; F.append(q.mean()); S1.append(q.std(ddof=1) / K ** .5)
                if d < J: v = np.array([each(np.delete(np.delete(T, i, 0), i, 1), [1024]).mean() for i in range(K)]); S2.append(((K - 1) / K * ((v - v.mean()) ** 2).sum()) ** .5)
            F, S1, S2 = map(np.array, (F, S1, S2)); f = {}
            for lab, lev, X in (("half", .5, M5), ("ninety", .9, M9)):
                tr = cross(true_grid, C, lev); l = np.log(np.array(X) / tr); f[lab] = {"true": tr, "forecast, median": float(np.median(X)), "typical factor": float(np.exp(np.abs(l).mean())), "within a factor of 2": float((np.abs(l) <= np.log(2)).mean()), "true curve reaches it": bool(C[-1] < lev)}
            row.update(f); row["at 1024"] = {"truth": float(truth), "forecast": float(F.mean()), "error bar, rows": float(S1.mean()), "covered by 2 bars, rows": float((np.abs(F - truth) <= 2 * S1).mean()), "error bar, leave one out": float(S2.mean()), "covered by 2 bars, leave one out": float((np.abs(F[:J] - truth) <= 2 * S2).mean()), "real spread of the draws": float(F.std())}
            out.append(row); print(row["layer"], kind, {k: {a: (round(b, 2) if isinstance(b, float) else b) for a, b in row[k].items()} for k in ("half", "ninety", "at 1024")}, round(time.time() - t), "s", flush=True); json.dump(out, open(WORK + "exam1e_%s_%s.json" % (name, part), "w"), indent=1)
    for k in ("half", "ninety"): print(k, "mean typical factor", round(float(np.exp(np.mean([np.log(r[k]["typical factor"]) for r in out]))), 3), "within a factor of 2:", round(float(np.mean([r[k]["within a factor of 2"] for r in out])), 3))
    print("covered:", {w: round(float(np.mean([r["at 1024"]["covered by 2 bars, " + w] for r in out])), 3) for w in ("rows", "leave one out")})
if __name__ == "__main__": main()
