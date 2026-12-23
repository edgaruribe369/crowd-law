"""Mark F2 compares with bell curves and with the kernel method.  For keyword search both divide by zero when all 63 strangers of a question score the same, and then they give no number at all.
Here such a question gets the only sensible limit: won at every size if the right text scores higher, lost otherwise.  This rule was chosen AFTER the run (December 23, 2026); it helps the two rivals, because without it they have no result.
    f2_ties.py      reads the scores like systems.py, writes work/systems_f2.json"""
from systems import *
def rivals_(T, Ms):
    off = ~np.eye(len(T), dtype=bool); n = len(T); X = T[off].reshape(n, n - 1).astype(float); r = np.diag(T).astype(float); s = X.std(1, ddof=1); flat = X.max(1) == X.min(1); won = r > X.max(1); s1 = np.where(flat, 1., s)
    z = (r - X.mean(1)) / s1; a = ndtr(z); h = 1.06 * s1 * (n - 1) ** -.2; b = 1 - ndtr((X - r[:, None]) / h[:, None]).mean(1); a, b = (np.where(flat, won.astype(float), v) for v in (a, b))
    return {"bell curve per question": np.array([(a ** (M - 1)).mean() for M in Ms]), "kernel per question (Kay 2008)": np.array([(b ** (M - 1)).mean() for M in Ms])}, int(flat.sum())
if __name__ == "__main__":
    out = {}
    for k, S, own in scores("bm25"):
        if k == "tool": continue
        N = S.shape[1]; truth = crowd_curve(beaten_by(S, own), N, MS2); g = np.random.default_rng(1223); F = {}; flat = 0; same = []
        for i in range(DRAWS):
            s = g.choice(N, K, replace=False)
            if i >= 100: continue
            T = S[np.ix_(s, s)]; v, m = rivals_(T, MS2); flat += m; w = forecasts(T, MS2)
            for n, x in v.items():
                F.setdefault(n, []).append(x)
                if np.isfinite(w[n]).all(): same.append(float(abs(w[n] - x).max()))
        out[k] = {"questions without any difference between the strangers": flat / 6400, "draws in which the usual formula gives a number": len(same) // 2, "largest difference from the usual formula where that gives a number": max(same), "M": MS2.tolist(), **{n: {"mean": np.mean(v, 0).tolist(), "mean abs error": np.abs(np.array(v) - truth).mean(0).tolist()} for n, v in F.items()}}
        print(k, json.dumps(out[k])[:900])
    R = {n: json.load(open(WORK + "systems_%s.json" % n)) for n in NAMES}; j = MS2.tolist().index(1024)
    out["mean over the eight cases at 1,024"] = {n: float(np.mean([(out[k] if e == "bm25" else R[e][k]["forecasts"])[n]["mean abs error"][j] for e in NAMES for k in ("whole", "piece")])) for n in ("bell curve per question", "kernel per question (Kay 2008)")}
    out["mean over the eight cases at 1,024"]["second forecast"] = float(np.mean([R[e][k]["forecasts"]["second forecast"]["mean abs error"][j] for e in NAMES for k in ("whole", "piece")]))
    json.dump(out, open(WORK + "systems_f2.json", "w"), indent=1); print(out["mean over the eight cases at 1,024"])
    G = json.load(open(WORK + "systems_grade.json")); e = G["F2"][0]; m = out["mean over the eight cases at 1,024"]; G["F2 as systems.py printed it"] = [{k: (v if v == v else None) for k, v in e.items()}, G["F2"][1]]
    G["F2"] = [{**e, **m}, m["second forecast"] <= .06 and m["second forecast"] < min(m["bell curve per question"], m["kernel per question (Kay 2008)"]), "In 3 of 200 draws of keyword search all strangers of a question score the same. Bell curves and kernel then divide by zero. Such a question counts as won or lost outright, a rule chosen after the run (f2_ties.py)."]
    json.dump(G, open(HERE + "/results/systems_grade.json", "w"), indent=1)
