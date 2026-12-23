"""EXAM 1, marks A8: the second forecast (own level and spread, common shape) against the first one, for 16 to 256 contexts.   usage: exam1d.py MODEL"""
import sys, time, json
from exam1 import *
from pilot16 import second
def main():
    name = sys.argv[1]; t = time.time(); p = squad(name, "practice"); e = squad(name, "exam"); N = len(e["art"]); Ms = MS[MS < N]; g = np.random.default_rng(88); ex = json.load(open(WORK + "exam1_%s_exam.json" % name))["rows"]; out = []; j = list(Ms).index(1024)
    for li in range(5):
        B = bell(p, li); A = hear(B, "a", e["a"][:, li, -1])
        for kind in ("text", "question"):
            Y = hear(B, kind, e["b"][:, li, -1] if kind == "text" else e["q"][:, 0, li]); row = next(r for r in ex if r["layer"] == models.layers(name)[li] and r["kind"] == kind); truth = np.array(row["truth"]); r = {"model": name, "layer": row["layer"], "kind": kind, "M": Ms.tolist(), "truth": truth.tolist(), "K": {}}
            for K, reps in ((16, 200), (32, 200), (64, 200), (128, 100), (256, 50)):
                S = {"second forecast": [], "first forecast": []}
                for _ in range(reps): s = g.choice(N, K, replace=False); T = Y[s] @ A[s].T; S["second forecast"].append(second(T, Ms, 1.5, .1)); S["first forecast"].append(pooled(T, Ms)[0])
                r["K"][str(K)] = {k: {"mean": np.mean(v, 0).tolist(), "mean abs error": np.abs(np.array(v) - truth).mean(0).tolist()} for k, v in S.items()}
            out.append(r); print(r["layer"], kind, "truth %.3f" % truth[j], {K: "%.3f (%.3f), first %.3f (%.3f)" % (v["second forecast"]["mean"][j], v["second forecast"]["mean abs error"][j], v["first forecast"]["mean"][j], v["first forecast"]["mean abs error"][j]) for K, v in r["K"].items()}, round(time.time() - t), "s", flush=True)
            json.dump(out, open(WORK + "exam1d_%s.json" % name, "w"), indent=1)
    E = {w: {K: float(np.mean([r["K"][K][w]["mean abs error"][j] for r in out])) for K in ("16", "32", "64", "128", "256")} for w in ("second forecast", "first forecast")}; near = sum(abs(r["K"]["64"]["second forecast"]["mean"][j] - r["truth"][j]) <= .06 for r in out)
    a, b = E["second forecast"], E["first forecast"]; print({w: {K: round(x, 4) for K, x in v.items()} for w, v in E.items()}); print("A8a", a["16"] > a["64"] > a["256"], "| A8b", a["64"] <= .07 and a["64"] <= b["64"] + .005 and a["256"] <= .04 and a["256"] < b["256"], "| A8c", near, "of", len(out))
if __name__ == "__main__": main()
