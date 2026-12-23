"""EXAM 3c: small bells under the big bell.  The big bell of a patch is the mean of what the frozen neurons did while its texts were read.
Under it hang small bells, one for every word of these texts (the same neurons, not averaged).  A question first rings the big bells; only under the K loudest
the small ones are compared: every word of the question looks for its most similar word under each of these bells.  Words that match everywhere hardly count (see together()).
   fine.py RUN [LAYERS] [texts|open]        only the lower layers of the frozen model are needed"""
import sys, time, json
from bank import *
from living import RUNS, load, nm, WORK
import models, os
HERE = os.path.dirname(os.path.abspath(__file__))
def token_states(name, texts, layers, batch=32):
    """states of every token except the first, at the given layers"""
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(models.path(name)); m = AutoModel.from_pretrained(models.path(name), dtype=torch.float32, num_hidden_layers=max(layers) + 1).eval(); ids = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]; o = np.argsort([len(i) for i in ids]); out = [None] * len(ids)
    with torch.no_grad():
        for i in range(0, len(o), batch):
            b = o[i:i + batch]; T = max(len(ids[k]) for k in b); x = torch.zeros(len(b), T, dtype=torch.long)
            for j, k in enumerate(b): x[j, :len(ids[k])] = torch.tensor(ids[k])
            h = m(input_ids=x, output_hidden_states=True, use_cache=False).hidden_states
            for j, k in enumerate(b): out[k] = np.stack([h[l][j, 1:len(ids[k])].numpy() for l in layers])
    return out, ids
def small_bells(q, c, patch_of, M, chunk=2048):
    """q: list of [tokens, d] of the questions, c: list of [tokens, d] of the texts, both on one scale; result: for every word of a question and every patch the similarity of its most similar word"""
    o = np.argsort(patch_of, kind="stable"); C = nm(np.concatenate([c[k] for k in o])).astype(np.float32); own = np.concatenate([np.full(len(c[k]), patch_of[k]) for k in o]); start = np.flatnonzero(np.r_[True, np.diff(own) > 0]); assert len(start) == M
    A = nm(np.concatenate(q)).astype(np.float32); return np.concatenate([np.maximum.reduceat(A[i:i + chunk] @ C.T, start, axis=1) for i in range(0, len(A), chunk)]), np.array([len(x) for x in q])
def together(best, n, first=32):
    """the score of every patch for every question.  A word that finds a good match everywhere says nothing: a word counts by the square of what its match has over the mean match under the first 32 patches"""
    return np.add.reduceat(np.maximum(best - best[:, :first].mean(1, keepdims=True), 0) ** 2, np.r_[0, np.cumsum(n)[:-1]], axis=0) / n[:, None]
def plain(best, n):
    """the usual sum of the best matches, for comparison"""
    return np.add.reduceat(best, np.r_[0, np.cumsum(n)[:-1]], axis=0) / n[:, None]
def report(S, F, born, w, n, Ks=(1, 2, 4, 8, 16, 32)):
    order = np.argsort(-S, axis=1); row = np.arange(len(S)); res = {}
    for K in [k for k in Ks if k <= S.shape[1]] + [S.shape[1]]:
        c = order[:, :K]; j = c[row, np.take_along_axis(F, c, 1).argmax(1)]; h = born[j] == w; res[K] = (float(h[n == 0].mean()), float(h[n == 1].mean()))
    return res
if __name__ == "__main__":
    t = time.time(); run = sys.argv[1]; layers = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [5]; which = sys.argv[3] if len(sys.argv) > 3 else "open"
    if run == "exam" and "## Part E" not in open(HERE + "/marks.md").read(): sys.exit("the marks of part E are missing, nothing done")
    D, z = load(run); T, Q, S, born = D["T"], D["Q"], z["S"], np.array(D["born"]); w = np.array([q["world"] for q in Q]); n = np.array([q["named"] for q in Q]); M = S.shape[1]
    h, _ = token_states(RUNS[run]["model"], [x["open" if which == "open" else "text"] for x in T] + [q["ask"] for q in Q], layers); print("read", round(time.time() - t, 1), "s", flush=True)
    for i, l in enumerate(layers):
        c = [x[i] for x in h[:len(T)]]; q = [x[i] for x in h[len(T):]]; a = np.concatenate(c); mu, sd = a.mean(0), a.std(0) + 1e-6
        best, k = small_bells([(x - mu) / sd for x in q], [(x - mu) / sd for x in c], np.array([x["patch"] for x in T]), M); print("layer", l, which, "small bells per patch", round(len(a) / M, 1), round(time.time() - t, 1), "s", flush=True)
        np.savez(WORK + "fine_%s_%d_%s.npz" % (run, l, which), best=best.astype(np.float16), n=k, mu=mu, sd=sd, bells=len(a))
        for name, F in (("small bells", together(best, k)), ("plain sum", plain(best, k))): print("   %-12s" % name, {a_: "%.3f/%.3f" % v for a_, v in report(S, F, born, w, n).items()}, flush=True)
