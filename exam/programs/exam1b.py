"""EXAM 1b: skills and tools as contexts.  usage: exam1b.py MODEL
Bell of a class = mean state of 8 example requests; asked with up to 20 other requests of the class. The map (center, scale) comes from encyclopedia questions of the practice articles."""
from exam1 import *
from pilot16 import second
from marks_b import forecast2
def classes(name, what):
    f = sorted(glob.glob(WORK + "%s_%s_[0-9]*.npz" % (what, name))); h = np.concatenate([np.load(x)["h"] for x in f]).astype(np.float32); z = np.load(WORK + "%s_%s_index.npz" % (what, name), allow_pickle=True)
    return h, z["lab"][z["order"]] if len(z["order"]) == len(h) else None, z["part"][z["order"]]
def main():
    name = sys.argv[1]; p = squad(name, "practice"); g = np.random.default_rng(1222); out = []
    for what in ("clinc", "metatool"):
        if not os.path.exists(WORK + "%s_%s_index.npz" % (what, name)): print(what, "not read yet"); continue
        h, lab, part = classes(name, what)
        if lab is None: print(what, "not complete"); continue
        keep = part != "description"; L = [c for c in np.unique(lab) if c != "oos"]; ex, qs, own = [], [], []
        for j, c in enumerate(L):
            k = np.where((lab == c) & keep)[0]; k = k[g.permutation(len(k))]; ex.append(k[:8]); q = k[8:28]; qs.append(q); own += [j] * len(q)
        own = np.array(own); q = np.concatenate(qs); N = len(L)
        for li in range(h.shape[1]):
            v = p["q"][:, 0, li]; c, s = v.mean(0), v.std(0); A = nm(np.stack([((h[k, li] - c) / s).mean(0) for k in ex])); Y = nm((h[q, li] - c) / s); S = Y @ A.T; w = 1 / np.bincount(own)[own]; w /= w.sum()
            r = beaten_by(S, own); Ms = [2, 8, 32, 64, N]
            truth = np.array([(w * crowd_each(r, N, M)).sum() for M in Ms]); F, F1, F2, F3 = [], [], [], []
            for _ in range(200):
                k = g.choice(N, 32, replace=False); pos = {c_: i for i, c_ in enumerate(k)}; one = np.array([g.choice(np.where(own == c_)[0]) for c_ in k]); F.append(pooled(S[np.ix_(one, k)], Ms)[0]); F2.append(second(S[np.ix_(one, k)], np.array(Ms), 1.5, .1))
                rows = np.where(np.isin(own, k))[0]; T = S[np.ix_(rows, k)]; me = np.array([pos[c_] for c_ in own[rows]]); mask = np.ones_like(T, bool); mask[np.arange(len(rows)), me] = False; X = T[mask].reshape(len(rows), 31); mu, sd = X.mean(1), X.std(1, ddof=1)
                Z = np.sort(((X - mu[:, None]) / sd[:, None]).ravel()); z = (T[np.arange(len(rows)), me] - mu) / sd; pp = 1 - np.searchsorted(Z, z, side="left") / len(Z); F1.append(np.array([((1 - pp) ** (M - 1)).mean() for M in Ms])); v3 = forecast2(T, k, own[rows], {M: M - 1 for M in Ms}); F3.append(np.array([v3[M] for M in Ms]))
            F, F1, F2, F3 = map(np.array, (F, F1, F2, F3)); out.append({"model": name, "set": what, "layer": models.layers(name)[li], "classes": N, "M": Ms, "truth": truth.tolist(), "forecast": F.mean(0).tolist(), "mean abs error": np.abs(F - truth).mean(0).tolist(), "forecast, all requests": F1.mean(0).tolist(), "mean abs error, all requests": np.abs(F1 - truth).mean(0).tolist(), "second forecast": F2.mean(0).tolist(), "second forecast, mean abs error": np.abs(F2 - truth).mean(0).tolist(), "second forecast, all requests": F3.mean(0).tolist(), "second forecast, mean abs error, all requests": np.abs(F3 - truth).mean(0).tolist()})
            print(name, what, "layer", out[-1]["layer"], "truth", truth.round(3), "forecast from 32 classes, one request each", F.mean(0).round(3), "error", np.abs(F - truth).mean(0).round(3), "| 20 requests each", F1.mean(0).round(3), "error", np.abs(F1 - truth).mean(0).round(3), "|| second forecast", F2.mean(0).round(3), np.abs(F2 - truth).mean(0).round(3), "| 20 requests each", F3.mean(0).round(3), np.abs(F3 - truth).mean(0).round(3), flush=True)
    json.dump(out, open(WORK + "exam1b_%s.json" % name, "w"), indent=1)
main()
