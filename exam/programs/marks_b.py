"""part B, the living bank: what is kept, what was forecast from the first 32 patches, and the comparisons.   usage: marks_b.py RUN"""
import json, os, sys, numpy as np
from lib import WORK
def strangers(S, born, w):
    """per question: loudest right bell, scores of all bells of other worlds"""
    same = born[None] == w[:, None]; right = np.where(same, S, -9).max(1); return right, [S[i][~same[i]] for i in range(len(S))]
def forecast(S, born, w, sizes):
    """pooled tail from a small bank: S [questions, K]"""
    r, X = strangers(S, born, w); mu = np.array([x.mean() for x in X]); sd = np.array([x.std(ddof=1) for x in X]); Z = np.sort(np.concatenate([(x - m) / s for x, m, s in zip(X, mu, sd)])); p = 1 - np.searchsorted(Z, (r - mu) / sd, side="left") / len(Z)
    return {m: float(((1 - p) ** n).mean()) for m, n in sizes.items()}
def forecast2(S, born, w, sizes, c=1.5, ext=.1):
    """second forecast (marks A8) for rows with different numbers of strangers: own level and spread, common shape"""
    from pilot15 import bagged
    r, X = strangers(S, born, w); u, b, E, share = [], [], [], []
    for x in X: x = np.sort(x); n = len(x); k = int(round(c * (n + 1) ** .5)); lev = x[n - k - 1]; e = x[n - k:] - lev; u.append(lev); b.append(e.mean()); E.append(e / e.mean()); share.append(k / n)
    u, b, share = map(np.array, (u, b, share)); z = (r - u) / b; low = np.array([(x >= a).mean() for x, a in zip(X, r)]); p = np.where(z > 0, share * bagged(z, np.concatenate(E), ext), low)
    return {m: float(((1 - p) ** n).mean()) for m, n in sizes.items()}
def against(a, got, patch, t, qs, w):
    """the awake patch against the newest text it has read, put in front of the same question (None: not all of these answers are given yet)"""
    if not len(qs) or any("%d|%s" % (q, t) not in got for q in qs): return None
    x, y = np.array([a(q, patch[q]) for q in qs], float), np.array([a(q, t) for q in qs], float); g = np.array([(x - y)[w[qs] == i].mean() for i in sorted(set(w[qs].tolist()))])
    return {"questions": len(qs), "places": len(g), "patch": float(x.mean()), "text": float(y.mean()), "patch minus text": float((x - y).mean()), "standard error over places": float(g.std(ddof=1) / len(g) ** .5)}
def measure(run, K=32):
    D = json.load(open(WORK + "living_%s_plan.json" % run)); z = np.load(WORK + "living_%s_plan.npz" % run); got = json.load(open(WORK + "living_%s_answers.json" % run)); S, born, Q = z["S"], np.array(D["born"]), D["Q"]; M = len(born); K = min(K, M // 2)
    w = np.array([q["world"] for q in Q]); nam = np.array([q["named"] for q in Q]); first = {x: int(np.where(born == x)[0][0]) for x in set(born.tolist())}; f = np.array([first[x] for x in w]); sizes = [m for m in (8, 16, 32, 64, 128) if m < M] + [M]; out = {"run": run, "model": D["R"]["model"], "worlds": len(D["W"]), "texts": len(D["T"]), "events": D["events"], "patches": M, "threshold": D["threshold"], "K": K, "kinds": {}}
    a = lambda q, j: got["%d|%s" % (q, j)]
    for k in (0, 1):
        rows = {}; q32 = np.where((nam == k) & (f < K))[0]; other = lambda m, qs: float(np.mean([(born[:m] != w[q]).sum() for q in qs])); sz = {m: other(m, np.where((nam == k) & (f < m))[0]) for m in sizes}; pf = forecast2(S[q32][:, :K], born[:K], w[q32], sz); p1 = forecast(S[q32][:, :K], born[:K], w[q32], sz); ring = S[q32][:, :K].argmax(1); hit = born[ring] == w[q32]; v = np.array([a(q, j) for q, j in zip(q32, ring)]); av = v[hit].mean(); bv = v[~hit].mean() if (~hit).any() else 0.
        for m in sizes:
            qs = np.where((nam == k) & (f < m))[0]; ring = S[qs][:, :m].argmax(1); hit = born[ring] == w[qs]; v = np.array([a(q, j) for q, j in zip(qs, ring)]); old = f[qs] < 8
            rows[m] = {"questions": len(qs), "right bell": float(hit.mean()), "right bell forecast": pf[m], "right bell, first forecast": p1[m], "right answers": float(v.mean()), "right answers forecast": float(pf[m] * av + (1 - pf[m]) * bv), "right answers, first forecast": float(p1[m] * av + (1 - p1[m]) * bv), "worth of the right patch": float(v[hit].mean()), "worth of a wrong patch": float(v[~hit].mean()) if (~hit).any() else None, "the 8 oldest": float(v[old].mean())}
        al = np.where(nam == k)[0]; own = np.where(born[None] == w[:, None], S, -9).argmax(1); full = {"nothing awake": np.mean([a(q, -1) for q in al]), "right patch": np.mean([a(q, own[q]) for q in al]), **{n_: (np.mean([a(q, t_) for q in al]) if all("%d|%s" % (q, t_) in got for q in al) else None) for n_, t_ in (("right text in front", "text"), ("text that rings in front", "textM"))}}          # None: not all of these answers are given yet
        for t in ("one4", "one64", "one64r"):
            if "0|" + t in got:
                full[t] = np.mean([a(q, t) for q in al]); last = [x for x in range(len(D["T"]))]; seen = {}
                for i, x in enumerate(D["T"]): seen[x["world"]] = i                       # position of the last text about each world
                late = np.array([seen[w[q]] for q in al]); vv = np.array([a(q, t) for q in al]); n = len(D["T"]); full[t + ", worlds last read in the final tenth"] = float(vv[late >= .9 * n].mean()); full[t + ", worlds last read in the first half"] = float(vv[late < .5 * n].mean()) if (late < .5 * n).any() else None
        pair = {n_: against(a, got, p_, t_, al, w) for n_, p_, t_ in (("chosen by hand", own, "text"), ("chosen by the loudest bell", S.argmax(1), "textM"))}
        out["kinds"][("without name", "with name")[k]] = {"a": float(av), "b": float(bv), "sizes": rows, "all": {x: (None if y is None else float(y)) for x, y in full.items()}, "patch or text": pair}
    reads = np.bincount([x["patch"] for x in D["T"]], minlength=M); one = np.where(reads[own] == 1)[0]; out["patch or text, where the patch has read only this text"] = against(a, got, own, "text", one, w)
    foreign = [t for t in D["T"] if t["event"] == "wrong"]; out["foreign share of the readings"] = len(foreign) / len(D["T"]); return out
if __name__ == "__main__":
    o = measure(sys.argv[1]); json.dump(o, open(WORK + "living_%s_result.json" % sys.argv[1], "w"), indent=1); print({k: v for k, v in o.items() if k != "kinds"})
    for k, v in o["kinds"].items():
        print("==", k, "a %.3f b %.3f" % (v["a"], v["b"])); [print("  bank of %3d" % m, {x: (round(y, 3) if isinstance(y, float) else y) for x, y in r.items()}) for m, r in v["sizes"].items()]; print("  all:", {x: (round(y, 3) if y is not None else None) for x, y in v["all"].items()})
