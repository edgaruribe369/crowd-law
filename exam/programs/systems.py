"""Part F: the law and the second forecast for search engines that people use.   systems.py ENGINE      ENGINE: bm25 | minilm | bge | e5 | pairs | show
Reads what embed.py has stored; bm25 needs no model.  Results: work/systems_ENGINE.json and work/systems_ENGINE.npz (the single draws, for the comparison of engines)."""
import sys, json, time, csv, random
from exam1 import *
from pilot15 import split, bagged
from rivals import words
import scipy.sparse as sp
MS2 = np.array([128, 256, 512, 1024, 2048, 4096]); K, DRAWS = 64, 200
def second(T, Ms, c=1.5, ext=.1):
    """the second forecast of part A8, letter for letter; a question whose loudest strangers all score the same adds nothing to the bag"""
    X, r = split(T); K_ = len(T); n = K_ - 1; k = int(round(c * K_ ** .5)); u = X[:, n - k - 1]; e = X[:, n - k:] - u[:, None]; b = e.mean(1); ok = b > 0; b = np.where(ok, b, 1.); z = np.where(ok, (r - u) / b, np.where(r > u, np.inf, 0.))
    p = np.where(z > 0, k / n * bagged(z, (e[ok] / b[ok, None]).ravel(), ext), (X >= r[:, None]).mean(1)); return np.array([((1 - p) ** (M - 1)).mean() for M in Ms])
def bm25(docs, qs, base, k1=1.2, b=.75):
    """word weights (idf) and mean length from the texts in base, so every document is judged on its own"""
    voc = {}; [voc.setdefault(w, len(voc)) for x in docs for w in x]; df = np.zeros(len(voc)); n = len(base)
    for x in base:
        for w in set(x):
            if w in voc: df[voc[w]] += 1
    idf = np.log(1 + (n - df + .5) / (df + .5)); al = np.mean([len(x) for x in base]); r = [(i, voc[w], c, len(x)) for i, x in enumerate(docs) for w, c in __import__("collections").Counter(x).items()]; i, j, c, l = (np.array(v) for v in zip(*r))
    D = sp.csr_matrix((idf[j] * c * (k1 + 1) / (c + k1 * (1 - b + b * l / al)), (i, j)), shape=(len(docs), len(voc))); q = [(a, voc[w]) for a, x in enumerate(qs) for w in set(x) if w in voc]; a, w = (np.array(v) for v in zip(*q)); Y = sp.csr_matrix((np.ones(len(a)), (a, w)), shape=(len(qs), len(voc))); return (Y @ D.T).toarray().astype(np.float32)
def stores():
    from embed import texts
    T, own = texts(); rows = json.load(open(glob.glob(WORK + "squad_93efa*.json")[0])); d = json.load(open(HERE + "/data/squad_train.json"))["data"]; P = [r for r in rows if r[0] % 4 == 0]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(models.path("smol135")); return {k: [words(x) for x in v] for k, v in T.items()}, own, {"whole": [words(d[r[0]]["paragraphs"][r[1]]["context"]) for r in P], "piece": [words(x) for x in tok.batch_decode([r[2] for r in P])]}
def vectors(engine, k):
    f = sorted(glob.glob(WORK + "embed_%s_%s_*.npz" % (engine, k))); z = [np.load(x) for x in f]; at = np.concatenate([x["at"] for x in z]); e = np.concatenate([x["e"] for x in z]); assert (np.sort(at) == np.arange(len(at))).all(); out = np.empty_like(e); out[at] = e; return out
def scores(engine):
    """yields store, S[question, text], own text of every question"""
    if engine == "bm25":
        T, own, base = stores()
        for k, q, b in (("whole", "question", "whole"), ("piece", "question", "piece"), ("tool", "request", "whole")): yield k, bm25(T[k], T[q], base[b]), np.arange(len(T[k])) if k != "tool" else np.array(own)
    else:
        own = np.array(json.load(open(WORK + "embed_own.json")))
        for k, q in (("whole", "question"), ("piece", "question"), ("tool", "request")): yield k, vectors(engine, q) @ vectors(engine, k).T, np.arange(len(vectors(engine, k))) if k != "tool" else own
def main(engine):
    t = time.time(); out = {"engine": engine, "K": K, "draws": DRAWS}; single = {}
    for k, S, own in scores(engine):
        N = S.shape[1]; r = beaten_by(S, own); g = np.random.default_rng(1223)
        if k == "tool": w = 1 / np.bincount(own)[own]; w /= w.sum(); Ms = np.array([64, 128, N]); truth = np.array([(w * crowd_each(r, N, M)).sum() for M in Ms])
        else: Ms = MS2; truth = crowd_curve(r, N, Ms); fine = np.unique(np.round(2 ** np.arange(0, np.log2(N), .05)).astype(int)); fc = crowd_curve(r, N, fine)
        F = {"second forecast": []}; count = []
        for i in range(DRAWS):
            s = g.choice(N, K, replace=False); q = s if k != "tool" else np.array([g.choice(np.where(own == c)[0]) for c in s]); T = S[np.ix_(q, s)]; F["second forecast"].append(second(T, Ms)); count.append(float((beaten_by(T, np.arange(K)) == 0).mean()))
            for name, v in forecasts(T, Ms).items() if i < 100 else (): F.setdefault(name, []).append(v)
        row = {"store": k, "texts": N, "questions": len(own), "M": Ms.tolist(), "truth": truth.tolist(), "right among all": float((r == 0).mean() if k != "tool" else (w * (r == 0)).sum()), "forecasts": {n: {"mean": np.mean(v, 0).tolist(), "mean abs error": np.abs(np.array(v) - truth).mean(0).tolist()} for n, v in F.items()}, "count among 64": float(np.mean(count))}
        if k != "tool": row.update(M90=int(fine[fc >= .9][-1]), M50=int(fine[fc >= .5][-1]), floor=[float(truth[0] ** ((M - 1) / 127)) for M in Ms], fine_M=fine.tolist(), fine=fc.round(5).tolist())
        out[k] = row; single[k] = np.array(F["second forecast"]); single[k + " count"] = np.array(count); print(engine, k, N, "| M", Ms.tolist(), "truth", truth.round(3), "forecast", np.mean(F["second forecast"], 0).round(3), "error", {n[:12]: v["mean abs error"][-3] if k != "tool" else v["mean abs error"][-1] for n, v in row["forecasts"].items()}, round(time.time() - t), "s", flush=True)
    json.dump(out, open(WORK + "systems_%s.json" % engine, "w"), indent=1); np.savez(WORK + "systems_%s.npz" % engine, **single)
NAMES = ("bm25", "minilm", "bge", "e5")
def grade():
    """marks F1 to F5, exactly as written"""
    R = {n: json.load(open(WORK + "systems_%s.json" % n)) for n in NAMES}; Z = {n: np.load(WORK + "systems_%s.npz" % n) for n in NAMES}; two = ("whole", "piece"); at = lambda n, k, M, what="second forecast", key="mean abs error": R[n][k]["forecasts"][what][key][R[n][k]["M"].index(M)]; true = lambda n, k, M: R[n][k]["truth"][R[n][k]["M"].index(M)]
    miss = {(n, k): at(n, k, 1024, key="mean") - true(n, k, 1024) for n in NAMES for k in two}; f1 = sum(abs(x) <= .06 for x in miss.values()); err = {w: float(np.mean([at(n, k, 1024, w) for n in NAMES for k in two])) for w in R["bm25"]["whole"]["forecasts"]}; far = float(np.mean([at(n, k, 4096) for n in NAMES for k in two])); tool = {n: R[n]["tool"]["forecasts"]["second forecast"]["mean"][-1] - R[n]["tool"]["truth"][-1] for n in NAMES}
    pairs = []
    for k in two:
        j = R["bm25"][k]["M"].index(4096)
        for i, a in enumerate(NAMES):
            for b in NAMES[i + 1:]:
                d = true(a, k, 4096) - true(b, k, 4096); u, v = (a, b) if d > 0 else (b, a); f = Z[u][k][:, j] - Z[v][k][:, j]; c = Z[u][k + " count"] - Z[v][k + " count"]; win = lambda x: float(((x > 1e-12) + .5 * (abs(x) <= 1e-12)).mean()); pairs.append({"store": k, "better": u, "worse": v, "difference at 4096": abs(d), "counts": abs(d) >= .03, "forecast names the better one": win(f), "count among 64 names the better one": win(c), "difference at 1024": true(u, k, 1024) - true(v, k, 1024), "difference at 128": true(u, k, 128) - true(v, k, 128)})
    big = [p for p in pairs if p["counts"]]; fm, cm = (float(np.mean([p[w] for p in big])) if big else None for w in ("forecast names the better one", "count among 64 names the better one"))
    five = np.array([16, 64, 256, 1024, 4096]); one = {}                                  # F6: four times as many rivals halve the odds
    for n in NAMES:
        for k in two:
            y = np.interp(five, R[n][k]["fine_M"], R[n][k]["fine"]); K = min(np.exp(np.linspace(0, 16, 16001)), key=lambda K: ((1 / (1 + np.sqrt((five - 1) / K)) - y) ** 2).sum()); on = lambda M: 1 / (1 + (1 / y[2] - 1) * np.sqrt((M - 1) / 255)); one["%s, %s" % (n, k)] = {"K": float(K), "largest deviation": float(abs(1 / (1 + np.sqrt((five - 1) / K)) - y).max()), "from 256 to 1024": float(on(1024) - y[3]), "from 256 to 4096": float(on(4096) - y[4]), "true at 16, 64, 256, 1024, 4096": y.tolist()}
    three = [(n, k) for n in NAMES[1:] for k in two]; f7 = {}                              # F7: one count continued by the square root, and the mean of both; keyword search is reported, but doesn't count
    for n in NAMES:
        for k in two:
            p = (64 * Z[n][k + " count"] + .5) / 65; f7[n, k] = {}
            for M in (1024, 4096):
                o = p / (1 - p) * np.sqrt(63 / (M - 1)); c = o / (1 + o); sec = Z[n][k][:, R[n][k]["M"].index(M)]; t = true(n, k, M); f7[n, k][M] = {"one count": float(abs(c - t).mean()), "second forecast": float(abs(sec - t).mean()), "mean of both": float(abs((c + sec) / 2 - t).mean())}
    seven = {M: {w: float(np.mean([f7[x][M][w] for x in three])) for w in ("one count", "second forecast", "mean of both")} for M in (1024, 4096)}
    F7 = [seven, all(seven[M]["second forecast"] < seven[M]["one count"] for M in seven), seven[1024]["mean of both"] < min(seven[1024]["one count"], seven[1024]["second forecast"]), {"%s, %s" % x: v for x, v in f7.items()}]
    f6 = [sum(v["largest deviation"] <= .05 for v in one.values()), sum(abs(v["from 256 to 1024"]) <= .04 and abs(v["from 256 to 4096"]) <= .07 for v in one.values())]
    out = {"F1": [f1, 8, f1 >= 7], "F2": [err, err["second forecast"] <= .06 and err["second forecast"] < min(err["kernel per question (Kay 2008)"], err["bell curve per question"])], "F3": [far, far <= .07], "F4": [tool, sum(abs(x) <= .06 for x in tool.values()) >= 3], "F5": [fm, cm, len(big), bool(big) and fm - cm >= .05], "F6": [f6, one, f6[0] >= 7, f6[1] >= 6], "F7": F7, "miss of the mean forecast at 1024": {"%s, %s" % x: v for x, v in miss.items()}, "pairs": pairs}
    json.dump(out, open(WORK + "systems_grade.json", "w"), indent=1); [print(k, v) for k, v in out.items() if k != "pairs"]; [print(p) for p in pairs]
if __name__ == "__main__":
    if sys.argv[1] == "grade": grade(); sys.exit()
    if "## Part F" not in open(HERE + "/marks.md").read(): sys.exit("the marks of part F are missing, nothing done")
    main(sys.argv[1])
