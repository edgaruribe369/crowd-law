"""All numbers of the second look, for the paper and the marks of part D.      marks_d.py RUN K HOW TEXTS      e.g.  marks_d.py exam 8 votes 4"""
import sys, json, os, numpy as np, io, contextlib
from second import *
import ceiling
def numbers(run, K, how, n=4):
    D, z = load(run); Q, S = D["Q"], z["S"]; o = np.load(WORK + "second_%s.npz" % run); assert o["done"].all(); order = o["order"]; born = np.array(D["born"]); w = np.array([q["world"] for q in Q]); nam = np.array([q["named"] for q in Q]); row = np.arange(len(Q))
    G = json.load(open(WORK + "living_%s_answers.json" % run)) if os.path.exists(WORK + "living_%s_answers.json" % run) else {}; F = WORK + "second_%s_front%d.json" % (run, n); F = json.load(open(F)) if os.path.exists(F) else {}
    own = np.where(born[None] == w[:, None], S, -9).argmax(1); hand = np.array([G.get("%d|%d" % (q, own[q]), np.nan) for q in range(len(Q))], float); near = np.array([G.get("%d|textM" % q, np.nan) for q in range(len(Q))], float); far = np.array([F.get(str(q), np.nan) for q in range(len(Q))], float)
    def way(k, h): c = choose(o["loss"], S, order, h, k); return (born[order[row, c]] == w).astype(float), o["ok"][row, c].astype(float)
    per = lambda x, m: np.array([x[(w == p) & m].mean() for p in sorted(set(w.tolist()))]); base = way(1, "bell"); new = way(K, how)
    with contextlib.redirect_stdout(io.StringIO()): R = D["R"]; top = ceiling.main(R["seed"], R["kinds"], R["per"], R["visits"])
    res = {"run": run, "candidates": K, "score": how, "places": len(set(w.tolist())), "patches": int(S.shape[1]), "questions": len(Q), "perfect listener among all, without name": top["perfect listener among all"], "kinds": {}}
    for a, nme in ((0, "without name"), (1, "with name")):
        m = nam == a; ln = lambda x: None if np.isnan(x[m]).any() else float(x[m].mean()); d = lambda x, y: (lambda e: [float(e.mean()), float(e.std(ddof=1) / len(e) ** .5)])(per(x, m) - per(y, m))
        res["kinds"][nme] = {"loudest bell": {"right place": ln(base[0]), "right answers": ln(base[1])}, "second look": {"right place": ln(new[0]), "right answers": ln(new[1])}, "looked twice": float((np.diff(-np.take_along_axis(S, order[:, :2], 1), axis=1)[:, 0] < .05)[m].mean()), "right one among the candidates": float((born[order[:, :K]] == w[:, None]).any(1)[m].mean()),
            "by number of candidates": {str(k): {"right place": ln(way(k, how)[0]), "right answers": ln(way(k, how)[1])} for k in (1, 2, 4, 8, 16) if k <= order.shape[1]}, "right patch by hand": ln(hand), "loudest text in front": ln(near), "%d loudest texts in front" % n: ln(far),
            "gain in right places, se over places": d(new[0], base[0]), "gain in right answers, se over places": d(new[1], base[1]), "gain over %d texts, se over places" % n: None if np.isnan(far).any() else d(new[1], far)}
    return res
if __name__ == "__main__":
    run = sys.argv[1]; r = numbers(run, int(sys.argv[2]), sys.argv[3], int(sys.argv[4])); json.dump(r, open(WORK + "second_%s_numbers.json" % run, "w"), indent=1); print(json.dumps(r, indent=1))
