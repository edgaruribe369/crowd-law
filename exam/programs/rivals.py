"""Questions of a strict reader, answered from stored states and texts (no graphics chip, no training).   usage: rivals.py bank | squad | outer | bells | luck
bank   keyword search (BM25) as the doorbell of the living bank: one document per patch, namely the texts that this patch has read
squad  keyword search among the paragraphs of the first test: stored are the first 64 tokens, asked with the next 64 tokens or with a question
outer  the level of silence was set with questions about encyclopedia articles: which requests to an assistant (MetaTool) ring?  And with a level set on such requests?
bells  what does the choice of the bell bring?  One kind of bell only, no scaling, center and scale from the exam's own texts; the worth of a patch as the bank grows
luck   how far off would somebody be who knows the true chance of each of the 64 sampled questions?"""
import sys, re, math, json, os, time
from collections import Counter
from lib import *
OUT = HERE + "/results/rivals.json"
words = lambda s: re.findall(r"[a-z0-9]+", s.lower())
def keep(k, v): d = json.load(open(OUT)) if os.path.exists(OUT) else {}; d[k] = v; json.dump(d, open(OUT, "w"), indent=1); print(k, json.dumps(v, indent=1))
def bm25(docs, qs, k1=1.2, b=.75):
    """scores [question, document]; every different word of the question counts once"""
    from scipy import sparse
    voc = {}; [voc.setdefault(w, len(voc)) for x in docs for w in x]; n = len(docs); ln = np.array([len(x) for x in docs], float)
    r = [(i, voc[w], c) for i, x in enumerate(docs) for w, c in Counter(x).items()]; i, j, c = (np.array(v) for v in zip(*r)); df = np.bincount(j, minlength=len(voc)); idf = np.log(1 + (n - df + .5) / (df + .5))
    D = sparse.csr_matrix((idf[j] * c * (k1 + 1) / (c + k1 * (1 - b + b * ln[i] / ln.mean())), (i, j)), shape=(n, len(voc)))
    q = [(a, voc[w]) for a, x in enumerate(qs) for w in set(x) if w in voc]; a, w = (np.array(v) for v in zip(*q)); Y = sparse.csr_matrix((np.ones(len(a)), (a, w)), shape=(len(qs), len(voc))); return Y, D.T.tocsr()
def plan(run="exam"):
    D = json.load(open(WORK + "living_%s_plan.json" % run)); z = np.load(WORK + "living_%s_plan.npz" % run); Q = D["Q"]; return D, z, np.array([q["named"] for q in Q]) == 1, np.array([q["world"] for q in Q]), np.array(D["born"])
two = lambda hit, nam: {"with a name": float(hit[nam].mean()), "without": float(hit[~nam].mean())}
def bank(run="exam"):
    D, z, nam, w, born = plan(run); Q, T = D["Q"], D["T"]; docs = [words(" ".join(t["text"] for t in T if t["patch"] == p)) for p in range(len(born))]; qs = [words(q["ask"]) for q in Q]; out = {"run": run, "patches": len(born)}
    for k1, b in ((1.2, .75), (1.5, .75), (.9, .4), (2., .75)):
        Y, D_ = bm25(docs, qs, k1, b); s = (Y @ D_).toarray(); g = s.max(1); own = np.where(born[None] == w[:, None], s, -9).max(1); tie = (s >= g[:, None] - 1e-9).sum(1); hit = np.where(own >= g - 1e-9, 1 / tie, 0.); out["k1 %.1f, b %.2f" % (k1, b)] = two(hit, nam)
        if (k1, b) == (1.2, .75): j = s.argmax(1); np.save(WORK + "bm25_pick_%s.npy" % run, j); out["pick, first of ties"] = two((born[j] == w).astype(float), nam)
    Y, D_ = bm25([words(t["text"]) for t in T], qs); j1 = (Y @ D_).toarray().argmax(1); out["one document per text"] = two((np.array([t["world"] for t in T])[j1] == w).astype(float), nam)
    names = [words(x["name"]) for x in D["W"]]; has = lambda q, n: any(q[i:i + len(n)] == n for i in range(len(q) - len(n) + 1)); found = np.array([[has(q, n) for n in names] for q in qs]); look = ((found.sum(1) == 1) & found[np.arange(len(Q)), w]).astype(float); out["the name, looked up as a whole word, points to one place, the right one"] = two(look, nam); out["questions in which some name stands"] = two((found.any(1)).astype(float), nam)
    from marks_e import answers
    G = answers(run); j = s_pick = np.load(WORK + "bm25_pick_%s.npy" % run); a = np.array([G.get((q, int(p)), np.nan) for q, p in enumerate(j)], float); out["answers of the patches that keyword search wakes: still missing"] = int(np.isnan(a).sum())
    if not np.isnan(a).any(): out["right answers when keyword search wakes the patch"] = two(a, nam); own = np.where(born[None] == w[:, None], z["S"], -9).argmax(1); best = np.array([G[(q, int(p))] for q, p in enumerate(own)], float); out["right answers when a name is looked up and keyword search does the rest"] = two(np.where(look == 1, best, a), nam)
    out["bytes of a text, mean"] = float(np.mean([len(t["text"].encode()) for t in T])); keep("bank" if run == "exam" else "bank " + run, out)
def squad_():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(models.path("smol135")); rows = json.load(open(glob.glob(WORK + "squad_93efa*.json")[0])); out = {}
    for side in ("practice", "exam"):
        R = [r for r in rows if (r[0] % 4 == 0) == (side == "practice")]; N = len(R); docs = [words(x) for x in tok.batch_decode([r[2] for r in R])]; Ms = np.array([128, 1024] + ([4096] if N > 4096 else []) + [N]); fine = np.unique(np.round(2 ** np.arange(0, np.log2(N), .05)).astype(int)); out[side] = {"paragraphs": N, "M": Ms.tolist()}
        for kind, qs in (("text", [r[3] for r in R]), ("question", [r[4][0] for r in R])):
            Y, D_ = bm25(docs, [words(x) for x in tok.batch_decode(qs)]); r = []
            for i in range(0, N, 1024): S = (Y[i:i + 1024] @ D_).toarray(); r.append((S >= S[np.arange(len(S)), np.arange(i, i + len(S))][:, None]).sum(1) - 1)
            r = np.concatenate(r); f = crowd_curve(r, N, fine); out[side][kind] = {"right": crowd_curve(r, N, Ms).tolist(), "M90": int(fine[f >= .9][-1]), "M50": int(fine[f >= .5][-1])}
    keep("squad", out)
def outer_():
    from living import outer, the_map, nm
    D, z, nam, w, born = plan(); c, s, level = outer(D["R"]["model"]); m, _ = the_map(D["R"]["model"]); O = nm((z["askbell"] * m["open"][1] + m["open"][0] - c) / s)
    h = np.concatenate([np.load(f)["h"][:, 0] for f in sorted(glob.glob(WORK + "metatool_smol135_[0-9]*.npz"))]); ix = np.load(WORK + "metatool_smol135_index.npz", allow_pickle=True); k = ix["part"][ix["order"]] == "query"; n = ix["length"][ix["order"]][k]; lab = ix["lab"][ix["order"]][k]
    loud = np.concatenate([(nm((x - c) / s) @ O.T).max(1) for x in np.array_split(h[k], 8)]); own = nm((z["y"] * m["ask"][1] + m["ask"][0] - c) / s) @ O.T; r = own.max(1); right = born[own.argmax(1)] == w; e = squad("smol135", "exam")["q"]; enc = (nm((e.reshape(-1, *e.shape[2:])[:, 0] - c) / s) @ O.T).max(1) if e.ndim == 4 else (nm((e[:, 0] - c) / s) @ O.T).max(1)
    out = {"requests": int(k.sum()), "level": level, "ring": float((loud > level).mean()), "by length": {"%d-%d" % (a, b): [int(((n >= a) & (n <= b)).sum()), float((loud > level)[(n >= a) & (n <= b)].mean())] for a, b in ((1, 7), (8, 15), (16, 31), (32, 64), (1, 15))}, "places let in": two((r > level).astype(float), nam), "encyclopedia questions that ring": float((enc > level).mean())}
    tools = np.unique(lab); g = np.random.default_rng(6); half = np.isin(lab, g.permutation(tools)[:len(tools) // 2]); out["tools for the level"] = len(tools) // 2
    for share in (.01, .05): v = float(np.quantile(loud[half], 1 - share)); out["level that %d%% of the requests to half of the tools reach" % round(100 * share)] = {"level": v, "requests to the other half that ring": float((loud[~half] > v).mean()), "encyclopedia questions that ring": float((enc > v).mean()), "places let in": two((r > v).astype(float), nam), "let in and the right bell": two(((r > v) & right).astype(float), nam), "right bell on this scale": two(right.astype(float), nam)}
    _, inv = np.unique(lab, return_inverse=True); g = np.random.default_rng(7); R = {1: [], 5: []}                    # one half of the tools could be a lucky one: the same for 1,000 random halves
    for _ in range(1000):
        h2 = np.isin(inv, g.permutation(len(tools))[:len(tools) // 2])
        for q in R: v = np.quantile(loud[h2], 1 - q / 100); i = r > v; R[q].append(((loud[~h2] > v).mean(), i[nam].mean(), i[~nam].mean()))
    out["mean over 1,000 random halves"] = {"%d%%" % q: dict(zip(("requests to the other half that ring", "places let in, with a name", "places let in, without"), np.mean(v, 0).tolist())) for q, v in R.items()}; keep("outer", out)
def bells_():
    from living import the_map, nm
    D, z, nam, w, born = plan(); m, _ = the_map(D["R"]["model"]); T = D["T"]; tp = np.array([t["patch"] for t in T]); raw = lambda x, k: x * m[k][1] + m[k][0]; X, I, Y = raw(z["x"], "text"), raw(z["o"], "open"), raw(z["y"], "ask"); mean = lambda V: np.stack([V[tp == p].mean(0) for p in range(len(born))]); hit = lambda A, B: two((born[(nm(A) @ nm(B).T).argmax(1)] == w).astype(float), nam); sc = lambda V: (V - V.mean(0)) / V.std(0); h = lambda V, k: (V - m[k][0]) / m[k][1]
    out = {"as in the bank (opening against question, own scales)": two((born[z["S"].argmax(1)] == w).astype(float), nam), "same, recalculated": hit(h(Y, "ask"), mean(h(I, "open"))), "whole texts as bells": hit(h(Y, "ask"), mean(h(X, "text"))), "whole texts, one scale for texts and questions": hit(h(Y, "text"), mean(h(X, "text"))), "no scaling, openings": hit(Y, mean(I)), "no scaling, whole texts": hit(Y, mean(X)), "center and scale from the exam's own openings and questions": hit(sc(Y), mean(sc(I)))}
    G = json.load(open(WORK + "living_exam_answers.json")); S = z["S"]; worth = {}
    for M in (32, 64, 128, len(born)):
        j = np.where((born[None, :M] == w[:, None]), S[:, :M], -9).argmax(1); ok = np.isin(w, born[:M]); a = np.array([G.get("%d|%d" % (q, j[q]), np.nan) if ok[q] else np.nan for q in range(len(w))], float); worth[str(M)] = {"with a name": [int((ok & nam).sum()), float(np.nanmean(a[ok & nam]))], "without": [int((ok & ~nam).sum()), float(np.nanmean(a[ok & ~nam]))], "answers missing": int(np.isnan(a[ok]).sum())}
    out["worth of the right patch, questions about the places of the first patches"] = worth; won = {}
    for M in (32, 64, 128, len(born)):
        ok = np.isin(w, born[:M]); j = S[:, :M].argmax(1); hit = born[j] == w; v = np.array([G.get("%d|%d" % (q, j[q]), np.nan) for q in range(len(w))], float); won[str(M)] = {k: {"right bell": float(hit[c].mean()), "a, right answers when the right bell won": float(np.nanmean(v[c & hit])), "b, when a wrong one won": float(np.nanmean(v[c & ~hit])), "answers missing": int(np.isnan(v[c]).sum())} for k, c in (("with a name", ok & nam), ("without", ok & ~nam))}
    out["a and b of Theorem 3 as the bank grows"] = won; keep("bells", out)
def luck():
    from exam1 import bell, hear
    p, e = squad("smol135", "practice"), squad("smol135", "exam"); N = len(e["art"]); g = np.random.default_rng(3); out = []
    for li in range(5):
        B = bell(p, li); A = hear(B, "a", e["a"][:, li, -1])
        for kind in ("text", "question"):
            Y = hear(B, kind, e["b"][:, li, -1] if kind == "text" else e["q"][:, 0, li]); r = np.concatenate([beaten_by(y @ A.T, o) for y, o in zip(np.array_split(Y, 12), np.array_split(np.arange(N), 12))]); c = crowd_each(r, N, 1024); out.append(float(np.mean([abs(c[g.choice(N, 64, replace=False)].mean() - c.mean()) for _ in range(4000)])))
    keep("luck", {"mean miss at 1024 of somebody who knows the true chance of every sampled question, 64 questions": float(np.mean(out)), "smallest": min(out), "largest": max(out)})
if __name__ == "__main__": t = time.time(); f = {"bank": bank, "squad": squad_, "outer": outer_, "bells": bells_, "luck": luck}[sys.argv[1]]; f(*sys.argv[2:]); print(round(time.time() - t, 1), "s")
