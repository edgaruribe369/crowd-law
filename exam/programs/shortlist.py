"""EXTRA (no mark): how many of the loudest bells should get a second hearing?  The right bell is among the K loudest of M contexts if fewer than K of the M-1 rivals
are louder, so with the chance p of one stranger   P_K(M) = E Pr[Bin(M-1, p) < K].   K = 1 is the crowd law's formula.  The p of the second forecast, from the first 32 patches.
   shortlist.py RUN"""
import sys, json, numpy as np
from scipy.stats import binom
from lib import WORK
from marks_b import strangers
from pilot15 import bagged
def chance(S, born, w, c=1.5, ext=.1):
    r, X = strangers(S, born, w); u, b, E, share = [], [], [], []
    for x in X: x = np.sort(x); n = len(x); k = int(round(c * (n + 1) ** .5)); lev = x[n - k - 1]; e = x[n - k:] - lev; u.append(lev); b.append(e.mean()); E.append(e / e.mean()); share.append(k / n)
    u, b, share = map(np.array, (u, b, share)); z = (r - u) / b; low = np.array([(x >= a).mean() for x, a in zip(X, r)]); return np.where(z > 0, share * bagged(z, np.concatenate(E), ext), low)
def shortlist(run, first32=32, Ks=(1, 2, 4, 8, 16)):
    D = json.load(open(WORK + "living_%s_plan.json" % run)); S = np.load(WORK + "living_%s_plan.npz" % run)["S"]; born, Q = np.array(D["born"]), D["Q"]; M = len(born); w = np.array([q["world"] for q in Q]); nam = np.array([q["named"] for q in Q]); first = {x: int(np.where(born == x)[0][0]) for x in set(born.tolist())}; f = np.array([first[x] for x in w]); out = {"run": run, "patches": M}
    for k in (1, 0):
        q = np.where((nam == k) & (f < first32))[0]; p = chance(S[q][:, :first32], born[:first32], w[q]); a = nam == k; own = np.where(born[None] == w[a][:, None], S[a], -9).max(1); louder = ((S[a] >= own[:, None]) & (born[None] != w[a][:, None])).sum(1); n = float(np.mean([(born != x).sum() for x in w[a]]))
        out[("without name", "with name")[k]] = {str(K): {"true": float((louder < K).mean()), "forecast": float(binom.cdf(K - 1, round(n), np.clip(p, 0, 1)).mean())} for K in Ks}
    return out
if __name__ == "__main__":
    o = shortlist(sys.argv[1]); json.dump(o, open(WORK + "shortlist_%s.json" % sys.argv[1], "w"), indent=1); print(o["patches"], "patches")
    for k in ("with name", "without name"): print(k, {K: "%.3f forecast %.3f" % (v["true"], v["forecast"]) for K, v in o[k].items()})
