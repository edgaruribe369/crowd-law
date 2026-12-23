"""marks C1 to C3: does a list of tools fail faster than a crowd can explain?   usage: marks_c.py NAME ...   (reads work/pick_NAME.txt)"""
import json, sys, numpy as np
from math import comb
from lib import WORK
S = [2, 3, 5, 9, 17, 33, 65]; N = 199
def phi(P, A, B, N=N):
    """Theorem 2: least possible accuracy among B if it is P among A, for a library of N"""
    pr = lambda r, M: comb(N - 1 - r, M - 1) / comb(N - 1, M - 1) if N - 1 - r >= M - 1 else 0.; x = [pr(r, A) for r in range(N)]; y = [pr(r, B) for r in range(N)]; return float(np.interp(P, x[::-1], y[::-1]))
def table(R):
    ok = {k: np.array([[r[k][str(m)] == r["tool"] for m in S] for r in R], float) for k in ("flat", "shown65")}; ok["tournament"] = np.array([r["tournament"] == r["tool"] for r in R], float); ok["group"] = np.array([r["group"] for r in R], float); ok["blank"] = np.array([r["blank65"]["9"] == r["tool"] if "blank65" in r else np.nan for r in R], float); return ok
def stats(ok, w=None):
    m = lambda x: np.average(x, axis=0, weights=w); f, s = m(ok["flat"]), m(ok["shown65"]); o = {"flat": f, "shown65": s, "tournament": m(ok["tournament"]), "group": m(ok["group"])}
    o["law flat"] = np.array([f[i + 1] - phi(f[i], S[i], S[i + 1]) for i in range(6)]); o["law shown65"] = np.array([s[i + 1] - phi(s[i], S[i], S[i + 1]) for i in range(6)]); o["reading"] = f - s; o["tournament minus flat"] = o["tournament"] - f[-1]
    o["blank"] = m(ok["blank"]); o["length alone"] = f[3] - o["blank"]; o["what the others say"] = o["blank"] - s[3]
    o["far law"] = np.array([f[-1] - phi(f[i], S[i], 65) for i in range(6)]); return o
def comebacks(x):
    """x [question, list length] right or wrong. Share of questions lost with a shorter list and won with a longer one that contains it; share of the lost questions that come back at the next length"""
    lost = np.maximum.accumulate(1 - x, axis=1)[:, :-1] > 0; back = (lost & (x[:, 1:] > 0)).any(1); step = [float(x[x[:, i] == 0, i + 1].mean()) if (x[:, i] == 0).any() else None for i in range(x.shape[1] - 1)]; return float(back.mean()), step
def curves(N=N): return np.array([[comb(N - 1 - r, M - 1) / comb(N - 1, M - 1) if N - 1 - r >= M - 1 else 0. for M in S] for r in range(N)])
CUR = curves()
def mixture(P):
    """the mixture of the curves P_r whose largest gap to the measured accuracies P is smallest"""
    from scipy.optimize import linprog
    k = len(S); A = np.block([[CUR.T, -np.ones((k, 1))], [-CUR.T, -np.ones((k, 1))]]); r = linprog(np.r_[np.zeros(N), 1.], A_ub=A, b_ub=np.r_[P, -np.asarray(P)], A_eq=[np.r_[np.ones(N), 0.]], b_eq=[1.], bounds=[(0, None)] * (N + 1), method="highs"); return float(r.x[-1]), np.maximum(r.x[:N], 0) / np.maximum(r.x[:N], 0).sum()
def any_crowd(P, n, reps=400, seed=3):
    """how often would a judge of single tools show a gap as large as the measured one?  nested lists: the first louder rival decides from which length on the request is lost"""
    gap, q = mixture(P); g = np.random.default_rng(seed); sim = []
    for _ in range(reps):
        r = g.choice(N, n, p=q); u = g.random(n); win = u[:, None] < CUR[r]                   # one number per request: lost with a short list means lost with every longer one
        sim.append(mixture(win.mean(0))[0])
    return gap, float((np.array(sim) >= gap - 1e-9).mean()), float(np.median(sim))
def run(name, reps=2000, say=True):
    R = [json.loads(l) for l in open(WORK + "pick_%s.txt" % name)]; ok = table(R); tools = np.array([r["tool"] for r in R]); u, idx = np.unique(tools, return_inverse=True); g = np.random.default_rng(1); base = stats(ok); boot = []
    for _ in range(reps): c = np.bincount(g.integers(0, len(u), len(u)), minlength=len(u)); boot.append(stats(ok, c[idx].astype(float)))
    se = {k: np.std([b[k] for b in boot], axis=0) for k in base}; lo = {k: np.quantile([b[k] for b in boot], .025, axis=0) for k in base}; hi = {k: np.quantile([b[k] for b in boot], .975, axis=0) for k in base}
    if say:
        print("==", name, len(R), "questions,", len(u), "tools; tokens of the list", {m: int(np.mean([r["tokens"][str(m)] for r in R])) for m in S})
        for k in base: print("  %-22s" % k, np.round(base[k], 3), "se", np.round(se[k], 3))
        z = base["law flat"] / np.maximum(se["law flat"], 1e-9); print("  C1: falls faster than a crowd can explain:", bool((z < -2).any()), "z", np.round(z, 1), "| C2 reading cost at 9 tools: %.3f (se %.3f)" % (base["reading"][3], se["reading"][3]), "| C3 tournament minus flat: %.3f (se %.3f)" % (base["tournament minus flat"], se["tournament minus flat"]))
    if say: print("  C7 nine tools may be picked: only these shown %.3f, with 56 empty entries %.3f, with 56 real ones %.3f; the length costs %.3f (se %.3f), what the others say %.3f (se %.3f)" % (base["flat"][3], base["blank"], base["shown65"][3], base["length alone"], se["length alone"], base["what the others say"], se["what the others say"]))
    base["comebacks"], base["comebacks step"] = comebacks(ok["flat"]); base["comebacks, same text"] = comebacks(ok["shown65"])[0]
    if say: print("  C4 comebacks: %.3f of the questions; of the lost ones at the next length:" % base["comebacks"], [None if x is None else round(x, 3) for x in base["comebacks step"]], "| with the same text always shown (must be 0): %.3f" % base["comebacks, same text"])
    base["any crowd"] = list(any_crowd(base["flat"], len(R)))
    if say: print("  C5 best mixture misses by %.3f; as large in %.3f of the simulated crowds (their median %.3f)" % tuple(base["any crowd"]))
    return base, se, lo, hi, len(R)
def way_out(name, reps=2000):
    """C6: how often does the assistant say "none" although the right tool is there?  bootstrap over tools"""
    import os
    f = WORK + "pick_%s.txt.none" % name
    if not os.path.exists(f): return None
    R = [json.loads(l) for l in open(f)]; L = ["2", "5", "17", "65"]; x = np.array([[r["none"][m] == "none" for m in L] for r in R], float); ok = np.array([[r["none"][m] == r["tool"] for m in L] for r in R], float); u, idx = np.unique([r["tool"] for r in R], return_inverse=True); g = np.random.default_rng(2)
    d = []
    for _ in range(reps): c = np.bincount(g.integers(0, len(u), len(u)), minlength=len(u))[idx].astype(float); m = np.average(x, axis=0, weights=c); d.append(m[-1] - m[0])
    o = {"n": len(R), "lengths": [int(m) for m in L], "says none": x.mean(0).tolist(), "right": ok.mean(0).tolist(), "growth from 2 to 65": float(x[:, -1].mean() - x[:, 0].mean()), "se": float(np.std(d))}
    print("  C6 says none:", np.round(o["says none"], 3), "growth %.3f (se %.3f):" % (o["growth from 2 to 65"], o["se"]), "silence grows" if o["growth from 2 to 65"] > 2 * o["se"] else "silence doesn't grow", "| right:", np.round(o["right"], 3)); return o
if __name__ == "__main__":
    import os
    HERE = os.path.dirname(os.path.abspath(__file__)); f = HERE + "/results/lists.json"; out = json.load(open(f)) if os.path.exists(f) else {}; plain = lambda v: v.tolist() if isinstance(v, np.ndarray) else (float(v) if isinstance(v, np.floating) else v)
    for n in sys.argv[1:]:
        b, se, lo, hi, k = run(n); out[n] = {"n": k, "stats": {a: plain(v) for a, v in b.items()}, "se": {a: plain(v) for a, v in se.items()}, "low": {a: plain(v) for a, v in lo.items()}, "high": {a: plain(v) for a, v in hi.items()}}; out[n]["none"] = way_out(n)
        if "test" not in n: json.dump(out, open(f, "w"), indent=1)
