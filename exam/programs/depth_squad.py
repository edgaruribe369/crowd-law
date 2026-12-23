"""A second floor on real text (part G, practice first).  Contexts are the paragraphs of Wikipedia of the first test, asked for with questions that people wrote.
Big bell: the mean state of a layer over tokens 1 to 63 of the paragraph.  Small bells: the single states of these 63 tokens (same neurons, not averaged).
Every word of a question looks for its most similar small bell under each paragraph.  It counts by the square of what this match has over its mean match
under 64 paragraphs from practice articles, a fixed yardstick, so every paragraph is still judged on its own.
   depth_squad.py SIDE [LAYER] [QUESTIONS]        SIDE: practice (every fourth article) | exam (the others)"""
import sys, time, json
from exam1 import *
from pilot16 import second
import torch, models
torch.set_num_threads(2)
NAME, YARD = "smol135", 64
@torch.no_grad()
def read(ids, layer, batch=64):
    """states of all tokens but the first, as a list of arrays"""
    from transformers import AutoModel
    m = AutoModel.from_pretrained(models.path(NAME), dtype=torch.float32, num_hidden_layers=layer + 1).eval(); o = np.argsort([len(i) for i in ids], kind="stable"); out = [None] * len(ids)
    for i in range(0, len(o), batch):
        b = o[i:i + batch]; T = max(len(ids[k]) for k in b); x = torch.zeros(len(b), T, dtype=torch.long)
        for j, k in enumerate(b): x[j, :len(ids[k])] = torch.tensor(ids[k])
        h = m(input_ids=x, output_hidden_states=True, use_cache=False).hidden_states[layer]
        for j, k in enumerate(b): out[k] = h[j, 1:len(ids[k])].numpy().copy()
    return out
def best_match(A, C, chunk=128):
    """A: question words [n, d], C: small bells [contexts, 63, d], both of length one; result: for every word and context the similarity of the best match"""
    N, L, d = C.shape; C = torch.from_numpy(C.reshape(N * L, d)).T; A = torch.from_numpy(A); return np.concatenate([(A[i:i + chunk] @ C).reshape(-1, N, L).amax(2).numpy() for i in range(0, len(A), chunk)])
def main():
    t = time.time(); side = sys.argv[1]; layer = int(sys.argv[2]) if len(sys.argv) > 2 else 5; nq = int(sys.argv[3]) if len(sys.argv) > 3 else 1500; li = models.layers(NAME).index(layer)
    if side == "exam" and "## Part G" not in open(HERE + "/marks.md").read(): sys.exit("the marks of part G are missing, nothing done")
    rows = json.load(open(glob.glob(WORK + "squad_93efa*.json")[0])); art = np.array([r[0] for r in rows]); pr = np.flatnonzero(art % 4 == 0); ex = np.flatnonzero(art % 4 != 0); p = squad(NAME, "practice"); e = p if side == "practice" else squad(NAME, "exam"); pool = pr if side == "practice" else ex; assert (e["art"] == art[pool]).all(); N = len(pool); g = np.random.default_rng(5); qs = np.sort(g.choice(N, min(nq, N), replace=False))
    yard = g.choice(len(pr), YARD, replace=False); B = bell(p, li); big = hear(B, "question", e["q"][qs, 0, li]) @ hear(B, "a", e["a"][:, li, -1]).T                                      # the big bells of the first test
    h = read([rows[k][2] for k in pr], layer) if side == "practice" else read([rows[k][2] for k in pr[np.r_[yard, g.choice(len(pr), 512, replace=False)]]], layer); mu, sd = (lambda a: (a.mean(0), a.std(0)))(np.concatenate(h if side == "practice" else h[YARD:]))
    Y = np.stack([h[k] for k in yard] if side == "practice" else h[:YARD]); C = np.stack(h) if side == "practice" else np.stack(read([rows[k][2] for k in pool], layer)); del h; q = read([rows[k][4][0] for k in pool[qs]], layer); n = np.array([len(x) for x in q]); print("read", len(pool), "paragraphs", round(time.time() - t), "s", flush=True)
    unit = lambda x: (lambda z: (z / np.linalg.norm(z, axis=-1, keepdims=True)).astype(np.float32))((x - mu) / sd); C = unit(C); Y = unit(Y); A = unit(np.concatenate(q)); m = best_match(A, C); ref = best_match(A, Y).mean(1, keepdims=True); st = np.r_[0, np.cumsum(n)[:-1]]; print("matched", round(time.time() - t), "s", flush=True)
    F = np.add.reduceat(np.maximum(m - ref, 0) ** 2, st, axis=0) / n[:, None]; P = np.add.reduceat(m, st, axis=0) / n[:, None]; Ms = np.array([x for x in (64, 256, 1024, 2048, 4096) if x < N] + [N]); row = np.arange(len(qs)); out = {"side": side, "layer": layer, "pool": N, "questions": len(qs), "words of a question": float(n.mean()), "M": Ms.tolist()}
    for k, S in (("big bells", big), ("small bells", F), ("plain sum", P)): out[k] = crowd_curve(beaten_by(S, qs), N, Ms).tolist()
    order = np.argsort(-big, axis=1)
    for K in (16, 64, 256): c = order[:, :K]; j = c[row, np.take_along_axis(F, c, 1).argmax(1)]; hit = (j == qs).astype(float); b1 = (order[:, 0] == qs).astype(float); u = np.array([(hit - b1)[art[pool[qs]] == a].sum() for a in np.unique(art[pool[qs]])]); out["two floors, %d candidates" % K] = {"right": float(hit.mean()), "among the candidates": float((c == qs[:, None]).any(1).mean()), "gain": float((hit - b1).mean()), "se of the gain, articles together": float(np.sqrt((u ** 2).sum() - len(u) * u.mean() ** 2) / len(qs))}
    for k, S in (("big bells", big), ("small bells", F)):
        v = []
        for _ in range(200): s = g.choice(len(qs), 64, replace=False); v.append(second(S[s][:, qs[s]], Ms, 1.5, .1))
        v = np.array(v); out["forecast from 64, " + k] = {"mean": v.mean(0).tolist(), "mean abs error": np.abs(v - np.array(out[k])).mean(0).tolist()}
    json.dump(out, open(WORK + "depth_squad_%s_%d.json" % (side, layer), "w"), indent=1); f3 = lambda v: " ".join("%.3f" % x for x in v)
    print("M", Ms); [print("%-12s" % k, f3(out[k])) for k in ("big bells", "small bells", "plain sum")]; [print("forecast, %-12s mean %s   error %s" % (k, f3(out["forecast from 64, " + k]["mean"]), f3(out["forecast from 64, " + k]["mean abs error"]))) for k in ("big bells", "small bells")]; [print(k, v) for k, v in out.items() if k.startswith("two")]; print(round(time.time() - t), "s")
if __name__ == "__main__": main()
