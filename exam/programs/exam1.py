"""EXAM 1: from K contexts, how good will the doorbells be when there are M?   usage: exam1.py MODEL [practice]
Doorbell: the mean state of one layer, every neuron put on the same scale; center, scale and (for the small ears) the choice of neurons come from the
practice articles only.   Truth: the exact average over all crowds of M contexts out of all exam paragraphs.
Forecast: "kernel per question", the recipe of Kay et al. 2008 for reading images out of brain scans, with the plain textbook width."""
import sys, time, json, os
from lib import *
from scipy.special import ndtr
from scipy.optimize import minimize
nm = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
MS = np.array([128, 256, 512, 1024, 2048, 4096])

def bell(p, li, k=10 ** 6, by="q"):
    """neurons, center and scale from the practice part p"""
    a = p["a"][:, li, -1]; y = p["q"][:, 0, li] if by == "q" else p["b"][:, li, -1]; b = p["b"][:, li, -1]; q = p["q"][:, 0, li]
    ca, cy = a.mean(0), y.mean(0); r = ((a - ca) * (y - cy)).mean(0) / np.sqrt(((a - ca) ** 2).mean(0) * ((y - cy) ** 2).mean(0)); pick = np.argsort(-r)[:k]
    sa = a.std(0)[pick]
    return dict(pick=pick, a=(a.mean(0)[pick], sa), text=(b.mean(0)[pick], b.std(0)[pick]), question=(q.mean(0)[pick], q.std(0)[pick]))
def hear(B, what, v): c, s = B[what]; return nm((v[:, B["pick"]] - c) / s)

def pooled(T, Ms):
    """the forecast: standardize every question's scores for the strangers, throw all K(K-1) of them into one bag, read off how rare it is to beat the right one"""
    K = len(T); off = ~np.eye(K, dtype=bool); X = T[off].reshape(K, K - 1); mu, sd = X.mean(1), X.std(1, ddof=1); z = (np.diag(T) - mu) / sd; Z = np.sort(((X - mu[:, None]) / sd[:, None]).ravel())
    p = 1 - np.searchsorted(Z, z, side="left") / len(Z); return np.array([((1 - p) ** (M - 1)).mean() for M in Ms]), z
def fit(f, x0, ms, P):
    best = min((minimize(lambda v: ((f(ms, *v) - P) ** 2).sum(), x, method="Nelder-Mead", options=dict(maxiter=600, fatol=1e-12, xatol=1e-6)) for x in x0), key=lambda o: o.fun); return best.x
logis = lambda M, lk, g_: 1 / (1 + np.exp(np.clip(g_ * (np.log(M) - lk), -50, 50)))
def forecasts(T, Ms):
    K = len(T); own = np.arange(K); r = beaten_by(T, own); ms = np.unique(np.round(2 ** np.arange(1, np.log2(K) + .01, .5)).astype(int)); P = crowd_curve(r, K, ms); half, full = crowd_curve(r, K, [K // 2, K]); out = {}
    out["pooled tail"], z = pooled(T, Ms)
    out["bell curve per question"] = np.array([(ndtr(z) ** (M - 1)).mean() for M in Ms])
    off = ~np.eye(K, dtype=bool); X = T[off].reshape(K, K - 1); h = 1.06 * X.std(1, ddof=1) * (K - 1) ** -.2; pk = ndtr((X - np.diag(T)[:, None]) / h[:, None]).mean(1); out["kernel per question (Kay 2008)"] = np.array([((1 - pk) ** (M - 1)).mean() for M in Ms])
    out["logistic in ln M"] = logis(Ms, *fit(logis, [(5, .8), (7, .5)], ms, P)); c = np.polyfit(np.log(ms), P, 1); out["straight line in ln M"] = np.clip(c[1] + c[0] * np.log(Ms), 0, 1)
    out["guaranteed floor"] = full * (full / half) ** ((Ms - K) / (K - K // 2)) if full > 0 else np.zeros(len(Ms))
    return out
def main():
    name = sys.argv[1]; part = "practice" if "practice" in sys.argv else "exam"; t = time.time(); p = squad(name, "practice"); e = squad(name, part); N = len(e["art"]); Ms = MS[MS < N]; g = np.random.default_rng(1222); res = []; small = []
    score = lambda Y, A: np.concatenate([beaten_by(Y[i:i + 1024] @ A.T, np.arange(i, min(N, i + 1024))) for i in range(0, N, 1024)]); fine = np.unique(np.round(2 ** np.arange(0, np.log2(N), .05)).astype(int)); j = list(Ms).index(1024) if 1024 in Ms else len(Ms) - 1
    for li in range(5):
        B = bell(p, li); A = hear(B, "a", e["a"][:, li, -1])
        for kind in ("text", "question"):
            Y = hear(B, kind, e["b"][:, li, -1] if kind == "text" else e["q"][:, 0, li]); r = score(Y, A); truth = crowd_curve(r, N, Ms); fc = crowd_curve(r, N, fine)
            row = {"model": name, "layer": models.layers(name)[li], "kind": kind, "pool": int(N), "M": Ms.tolist(), "truth": truth.tolist(), "fine_M": fine.tolist(), "fine": fc.round(5).tolist(), "half": int(fine[fc >= .5][-1]), "ninety": int(fine[fc >= .9][-1]), "K": {}}
            for K, reps in ((16, 200), (64, 200), (256, 50)):
                S = {}
                for _ in range(reps):
                    s = g.choice(N, K, replace=False)
                    for k_, v in forecasts(Y[s] @ A[s].T, Ms).items(): S.setdefault(k_, []).append(v)
                row["K"][str(K)] = {k_: {"mean": np.mean(v, 0).tolist(), "mean abs error": np.abs(np.array(v) - truth).mean(0).tolist(), "above the truth": (np.array(v) > truth).mean(0).tolist()} for k_, v in S.items()}
            res.append(row)
            print("layer %2d %-8s half at %5d, 90%% at %4d | truth at %d: %.3f |" % (row["layer"], kind, row["half"], row["ninety"], Ms[j], truth[j]), " ".join("%s %.3f (%.3f)" % (k_, v["mean"][j], v["mean abs error"][j]) for k_, v in row["K"]["64"].items()), "| %.0f s" % (time.time() - t), flush=True)
    # small ears and short listening, at the second layer of the list
    li = 1; g = np.random.default_rng(5); d = p["a"].shape[-1]
    for kind in ("text", "question"):
        for k in (16, 32, 64, 128, 256, d):
            B = bell(p, li, k); c = crowd_curve(score(hear(B, kind, e["b"][:, li, -1] if kind == "text" else e["q"][:, 0, li]), hear(B, "a", e["a"][:, li, -1])), N, Ms); rnd = []
            for _ in range(3 if k < d else 0):
                C = {**bell(p, li)}; order = C["pick"]; keep = g.choice(d, k, replace=False); C = {"pick": order[keep], **{w: (C[w][0][keep], C[w][1][keep]) for w in ("a", "text", "question")}}
                rnd.append(crowd_curve(score(hear(C, kind, e["b"][:, li, -1] if kind == "text" else e["q"][:, 0, li]), hear(C, "a", e["a"][:, li, -1])), N, Ms))
            small.append({"kind": kind, "neurons": k, "mapped": c.tolist(), "random": np.mean(rnd, 0).tolist() if rnd else c.tolist()}); print(kind, k, "neurons: mapped", c.round(3), "random", np.round(small[-1]["random"], 3))
    B = bell(p, li); A = hear(B, "a", e["a"][:, li, -1]); short = []
    for l, n in enumerate((4, 8, 16, 32, 63)):
        v = p["b"][:, li, l]; Y = nm(((e["b"][:, li, l] - v.mean(0)) / v.std(0))[:, B["pick"]]); c = crowd_curve(score(Y, A), N, Ms); short.append({"tokens": n, "curve": c.tolist()}); print("text, listening to", n, "tokens", c.round(3))
    json.dump({"rows": res, "small": small, "short": short, "layer_small": models.layers(name)[li], "width": d}, open(WORK + "exam1_%s_%s.json" % (name, part), "w"), indent=1); print("done", round(time.time() - t), "s")
if __name__ == "__main__": main()
