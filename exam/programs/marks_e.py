"""All numbers of the small bells, for the paper and the marks of part E.      marks_e.py RUN [K]      (fine.py RUN 5 open must have run, for the answers also fine_ask.py RUN)"""
import sys, os, json, numpy as np
from living import load, WORK
from fine import together
from bells_b import bells
def answers(run):
    """{(question, patch): right or not} from everything that was ever asked: the bank's own exam, the second look, and fine_ask"""
    G = {}; f = WORK + "second_%s.npz" % run
    if os.path.exists(f): o = np.load(f); G.update({(q, int(j)): int(o["ok"][q, k]) for q in np.flatnonzero(o["done"]) for k, j in enumerate(o["order"][q])})
    for f in ("living_%s_answers.json", "fine_%s_answers.json"):
        if os.path.exists(WORK + f % run): G.update({(int(a), int(b)): v for a, b, v in ((*k.split("|"), v) for k, v in json.load(open(WORK + f % run)).items()) if b.isdigit()})
    return G
def numbers(run, K=16):
    D, z = load(run); Q, S, born = D["Q"], z["S"], np.array(D["born"]); w = np.array([q["world"] for q in Q]); nam = np.array([q["named"] for q in Q]); M = S.shape[1]; row = np.arange(len(Q)); f = np.load(WORK + "fine_%s_5_open.npz" % run); F = together(f["best"].astype(np.float32), f["n"])
    order = np.argsort(-S, axis=1)[:, :K]; pick = np.take_along_axis(F, order, 1).argmax(1); big, small, every = order[:, 0], order[row, pick], F.argmax(1); G = answers(run); ok = np.array([[G.get((q, int(j)), np.nan) for j in (big[q], small[q])] for q in range(len(Q))], float); ok = None if np.isnan(ok).any() else ok
    per = lambda x, m: np.array([x[(w == p) & m].mean() for p in sorted(set(w.tolist()))]); d = lambda x, y, m: (lambda e: [float(e.mean()), float(e.std(ddof=1) / len(e) ** .5)])(per(x, m) - per(y, m)); hit = lambda j: (born[j] == w).astype(float)
    res = {"run": run, "candidates": K, "places": len(set(w.tolist())), "patches": M, "questions": len(Q), "small bells per patch": float(f["bells"]) / M, "words of a question": float(f["n"].mean()), "width": int(f["mu"].shape[0]), "kinds": {}}
    for a, nme in ((0, "without name"), (1, "with name")):
        m = nam == a; r = {"big bell alone": float(hit(big)[m].mean()), "small bells under the loudest": float(hit(small)[m].mean()), "all small bells, no big ones": float(hit(every)[m].mean()), "right one among the candidates": float((born[order] == w[:, None]).any(1)[m].mean()), "gain in right places, se over places": d(hit(small), hit(big), m)}
        if ok is not None: A, B = ok[:, 0], ok[:, 1]; r["answers, big bell alone"], r["answers, small bells"] = float(A[m].mean()), float(B[m].mean()); r["gain in right answers, se over places"] = d(B, A, m)
        r["by number of candidates"] = {str(k): float(hit(np.argsort(-S, axis=1)[row, np.take_along_axis(F, np.argsort(-S, axis=1)[:, :k], 1).argmax(1)])[m].mean()) for k in (1, 2, 4, 8, 16, 32) if k <= M}; res["kinds"][nme] = r
    b = bells(run, 32, F); res["forecast from the first 32 patches, all small bells"] = {k: {str(n): {x: v[n][x] for x in ("right bell", "forecast", "questions")} for n in v} for k, v in b["kinds"].items()}
    return res
if __name__ == "__main__":
    run = sys.argv[1]; r = numbers(run, int(sys.argv[2]) if len(sys.argv) > 2 else 16); json.dump(r, open(WORK + "fine_%s_numbers.json" % run, "w"), indent=1); print(json.dumps(r, indent=1))
