"""the frozen half of the living bank: who wakes up, by number of patches, and what the first 32 patches knew about it.   usage: bells_b.py RUN"""
import json, sys, numpy as np
from lib import WORK
from marks_b import forecast, forecast2
def bells(run, K=32, other_ear=None):
    D = json.load(open(WORK + "living_%s_plan.json" % run)); z = np.load(WORK + "living_%s_plan.npz" % run); S, born, Q = (z["S"] if other_ear is None else other_ear), np.array(D["born"]), D["Q"]; M = len(born); w = np.array([q["world"] for q in Q]); nam = np.array([q["named"] for q in Q]); first = {x: int(np.where(born == x)[0][0]) for x in set(born.tolist())}; f = np.array([first[x] for x in w]); sizes = [m for m in (8, 16, 32, 64, 128) if m < M] + [M]; out = {"events": D["events"], "patches": M, "texts": len(D["T"]), "threshold": D["threshold"], "kinds": {}}
    for k in (1, 0):
        q32 = np.where((nam == k) & (f < K))[0]; other = lambda m, qs: float(np.mean([(born[:m] != w[q]).sum() for q in qs])); sz = {m: other(m, np.where((nam == k) & (f < m))[0]) for m in sizes}; a = forecast2(S[q32][:, :K], born[:K], w[q32], sz); b = forecast(S[q32][:, :K], born[:K], w[q32], sz); o = {}
        for m in sizes: qs = np.where((nam == k) & (f < m))[0]; o[m] = {"right bell": float((born[S[qs][:, :m].argmax(1)] == w[qs]).mean()), "forecast": a[m], "first forecast": b[m], "questions": len(qs)}
        out["kinds"][("without name", "with name")[k]] = o
    return out
if __name__ == "__main__":
    o = bells(sys.argv[1]); json.dump(o, open(WORK + "living_%s_bells.json" % sys.argv[1], "w"), indent=1); print(o["events"], o["patches"])
    for k, v in o["kinds"].items():
        for m, r in v.items(): print(k, m, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items()})
