"""EXAM 2b: does a small patch get better with every text it reads?  Each place gets one patch that is woken by hand.
Arm "new":  it reads the place's three texts, one after another, in the order in which they arrived in the living bank.
Arm "same": it reads the first text three times (each time the sentences in another order), so the number of steps is the same but nothing new is said.
After every reading all 16 questions about the place are asked (8 facts, with and without the name).
   learn.py RUN SECONDS     repeat until "nothing left to do"; UNDER_DEVICE=mps for the graphics chip"""
import living
from living import *
STATES = (("new", 1), ("new", 2), ("new", 3), ("same", 2), ("same", 3))
def go(run, seconds):
    t = time.time(); D, _ = load(run); R, T, Q = D["R"], D["T"], D["Q"]; fr = ear_split(R); W = len(D["W"]); mine = {w: [x for x in T if x["world"] == w] for w in range(W)}; d = WORK + "learn_%s/" % run; os.makedirs(d, exist_ok=True); G = SET["group"]
    f = lambda arm, v, g: d + "%s%d_%03d.pt" % ("new" if v == 1 else arm, v, g)
    for arm, v in STATES:
        for g in range(0, W, G):
            if os.path.exists(f(arm, v, g)): continue
            if time.time() - t > seconds: print("not finished, call again", round(time.time() - t), "s"); return
            ws = list(range(g, min(W, g + G)))
            if v == 1: one = [fr.fresh(1, SET["rank"], 5000 + w) for w in ws]; patch = [(torch.cat([o[l][0] for o in one]), torch.cat([o[l][1] for o in one])) for l in range(len(one[0]))]
            else: patch = [(a.float().to(fr.dev), b.float().to(fr.dev)) for a, b in torch.load(f(arm, v - 1, g))]
            patch, first, last = tune(fr, patch, [mine[w][v - 1 if arm == "new" else 0] for w in ws], SET["steps"], SET["lr"], seed=0 if arm == "new" else v)
            torch.save([(a.half().cpu().clone(), b.half().cpu().clone()) for a, b in patch], f(arm, v, g) + ".tmp"); os.replace(f(arm, v, g) + ".tmp", f(arm, v, g))
        print(arm, v, "read", round(time.time() - t), "s", flush=True)
    out = WORK + "learn_%s_answers.json" % run; got = json.load(open(out)) if os.path.exists(out) else {}; P = [fr.ids(q["ask"]) for q in Q]; A = [fr.ids(" " + q["answer"]) for q in Q]
    for arm, v in STATES:
        k = arm + str(v); have = got.setdefault(k, {})
        for g in range(0, W, G):
            qs = [i for i, q in enumerate(Q) if g <= q["world"] < g + G and str(i) not in have]
            if not qs: continue
            if time.time() - t > seconds: json.dump(got, open(out, "w")); print("not finished, call again", round(time.time() - t), "s"); return
            Z = torch.load(f(arm, v, g))
            for i in range(0, len(qs), 64):
                b = qs[i:i + 64]; at = torch.tensor([Q[q]["world"] - g for q in b])
                for q, r in zip(b, right(fr, [P[q] for q in b], [A[q] for q in b], [(x[at].float().to(fr.dev), y[at].float().to(fr.dev)) for x, y in Z])): have[str(q)] = int(r)
        json.dump(got, open(out, "w"))
    n = np.array([q["named"] for q in Q]); w = np.array([q["world"] for q in Q]); res = {"run": run, "places": W, "questions": len(Q), "steps per reading": SET["steps"]}
    X = {k: np.array([v[str(q)] for q in range(len(Q))], float) for k, v in got.items()}; per = lambda x, m: np.array([x[(w == p) & m].mean() for p in range(W)])
    for c, nme in ((0, "without name"), (1, "with name"), (2, "all")):
        m = np.ones(len(Q), bool) if c == 2 else n == c; res[nme] = {k: {"right": float(x[m].mean()), "se over places": float(per(x, m).std(ddof=1) / W ** .5)} for k, x in X.items()}
        for a, b in (("new2", "new1"), ("new3", "new2"), ("new3", "new1"), ("same3", "new1"), ("new3", "same3"), ("new2", "same2")): e = per(X[a], m) - per(X[b], m); res[nme][a + " minus " + b] = [float(e.mean()), float(e.std(ddof=1) / W ** .5)]
    json.dump(res, open(WORK + "learn_%s_result.json" % run, "w"), indent=1); print(json.dumps(res, indent=1)); print("nothing left to do", round(time.time() - t), "s")
if __name__ == "__main__": SET.update(EARS[RUNS[sys.argv[1]]["model"]]); go(sys.argv[1], float(sys.argv[2]))
