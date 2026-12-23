"""The simplest rival of the second forecast (wish of a strict reader): ONE COUNT, continued by the square root.   usage: onecount.py MODEL
Of K contexts c are found, each question judged among these K only; p = (c + 1/2) / (K + 1), and the forecast for M is o / (1 + o) with o = p / (1 - p) * sqrt((K - 1) / (M - 1)).
The rule "four times as many rivals halve the odds" was found on these same curves, which favors it.  Same ten conditions and the same 200, 200 and 50 draws as in exam1d.py.   -> work/onecount_MODEL.json"""
import sys, time, json
from exam1 import *
from pilot16 import second
def one(c, K, M): p = (c + .5) / (K + 1); o = p / (1 - p) * np.sqrt((K - 1) / (np.asarray(M) - 1.)); return o / (1 + o)
def main():
    name = sys.argv[1]; t = time.time(); p = squad(name, "practice"); e = squad(name, "exam"); N = len(e["art"]); Ms = MS[MS < N]; g = np.random.default_rng(88); ex = json.load(open(WORK + "exam1_%s_exam.json" % name))["rows"]; old = json.load(open(WORK + "exam1d_%s.json" % name)); out = []
    for li in range(5):
        B = bell(p, li); A = hear(B, "a", e["a"][:, li, -1])
        for kind in ("text", "question"):
            Y = hear(B, kind, e["b"][:, li, -1] if kind == "text" else e["q"][:, 0, li]); L = models.layers(name)[li]; row = next(r for r in ex if r["layer"] == L and r["kind"] == kind); was = next(r for r in old if r["layer"] == L and r["kind"] == kind); truth = np.array(row["truth"]); r = {"model": name, "layer": L, "kind": kind, "M": Ms.tolist(), "truth": truth.tolist(), "K": {}}
            for K, reps in ((16, 200), (32, 200), (64, 200), (128, 100), (256, 50)):
                S = {"one count, square root": [], "second forecast": [], "mean of both": []}
                for _ in range(reps): s = g.choice(N, K, replace=False); T = Y[s] @ A[s].T; a = one(int((beaten_by(T, np.arange(K)) == 0).sum()), K, Ms); b = second(T, Ms, 1.5, .1); S["one count, square root"].append(a); S["second forecast"].append(b); S["mean of both"].append((a + b) / 2)
                r["K"][str(K)] = {k: {"mean": np.mean(v, 0).tolist(), "mean abs error": np.abs(np.array(v) - truth).mean(0).tolist()} for k, v in S.items()}
                r["K"][str(K)]["same draws as in exam1d.py"] = bool(np.allclose(r["K"][str(K)]["second forecast"]["mean"], was["K"][str(K)]["second forecast"]["mean"], atol=1e-9))
            out.append(r); print(L, kind, "truth", truth[Ms.tolist().index(1024)].round(3), {K: {w[:10]: round(v[w]["mean abs error"][Ms.tolist().index(1024)], 3) for w in v if w[:4] != "same"} for K, v in r["K"].items()}, all(v["same draws as in exam1d.py"] for v in r["K"].values()), round(time.time() - t), "s", flush=True)
    E = {str(M): {w: {K: float(np.mean([r["K"][K][w]["mean abs error"][Ms.tolist().index(M)] for r in out])) for K in out[0]["K"]} for w in ("one count, square root", "second forecast", "mean of both")} for M in (1024, 4096) if M in Ms}
    json.dump({"rows": out, "mean miss": E}, open(WORK + "onecount_%s.json" % name, "w"), indent=1); print(json.dumps(E, indent=1))
if __name__ == "__main__": main()
