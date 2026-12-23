"""EXAM 2, fair play for the comparison (extra, no mark, added 2026-12-22 19:22 before the bank's exam answers were seen).
The learning rate of the bank was chosen for tiny patches.  A single patch that reads everything may need another one, a big patch even more so.
So every single patch gets three learning rates side by side (the bank's, a quarter, a sixteenth), and the paper reports its best one, chosen on the exam itself, in its favor.
   ones.py RUN SECONDS       repeat until "nothing left to do"; UNDER_DEVICE=mps for the graphics chip"""
import living
from living import *
SC = (1., .25, .0625)
def scaled(p0, d, sc): v = [a + sc * b for a, b in zip(p0, d)]; return [(v[i], v[i + 1]) for i in range(0, len(v), 2)]
def steps(fr, patch, batches, rates, skip=8):
    """patch: K patches side by side; every batch is a list of texts that all K patches read.  p = start + scale * d, Adam works on d, so patch k moves with its own learning rate"""
    K = patch[0][0].shape[0]; sc = torch.tensor(SC[:K], device=fr.dev).reshape(K, 1, 1); p0 = [t.detach() for ab in patch for t in ab]; d = [torch.zeros_like(t).requires_grad_(True) for t in p0]; opt = torch.optim.Adam(d, lr=1., betas=(.9, .99)); last = None
    for b, r in zip(batches, rates):
        for o in opt.param_groups: o["lr"] = r
        x, m = fr.pad([fr.ids(t) for t in b]); fr.wake(None); h = fr.below(x); h, xx, mm = (v.repeat(K, *[1] * (v.dim() - 1)) for v in (h, x, m)); fr.wake(scaled(p0, d, sc)); mk = mm[:, skip:].float()
        lo = fr.head(fr.above(h)[:, skip - 1:-1]); ce = Fn.cross_entropy(lo.reshape(-1, lo.shape[-1]).float(), xx[:, skip:].reshape(-1), reduction="none").reshape(mk.shape); each = ((ce * mk).sum(1) / mk.sum(1)).reshape(K, -1).mean(1)
        opt.zero_grad(); each.sum().backward(); opt.step(); last = [round(float(v), 3) for v in each.detach().cpu()]
    fr.wake(None); return [(a.detach(), b.detach()) for a, b in scaled(p0, d, sc)], last
def go(run, seconds, limit=None):
    t = time.time(); D, z = load(run); R, T, Q = D["R"], D["T"], D["Q"]; fr = ear_split(R); lr, n = SET["lr"], SET["steps"]; end = len(T) if limit is None else limit; out = WORK + "living_%s_ones.json" % run; res = json.load(open(out)) if os.path.exists(out) else {}
    when = {}; [when.__setitem__(x["world"], k) for k, x in enumerate(T)]                                             # position of the last text about each place
    for tag, rank, replay in (("one64r", 64, True), ("one64", 64, False), ("one4", 4, False)):
        if tag in res: continue
        f = WORK + "ones_%s_%s.pt" % (run, tag); K = len(SC)
        if os.path.exists(f): s = torch.load(f, weights_only=False); patch, k, hist = [(a.to(fr.dev), b.to(fr.dev)) for a, b in s["patch"]], s["next"], s["loss"]
        else: patch, k, hist = [(a.repeat(K, 1, 1), b.repeat(K, 1, 1)) for a, b in fr.fresh(1, rank, 999)], 0, {}
        while k < end and time.time() - t < seconds:
            if replay: g = random.Random(k); pick = [T[g.randrange(len(T))] for _ in range(8 * n)]; g = random.Random(len(pick)); b = [[reorder(x, g) for x in pick[i:i + 8]] for i in range(0, len(pick), 8)]; patch, l = steps(fr, patch, b, [lr * (1 - .9 * k / end) * min(1, (i + 1) / 3) for i in range(n)]); k = min(end, k + 8)
            else: g = random.Random(zlib.crc32(T[k]["text"].encode())); patch, l = steps(fr, patch, [[reorder(T[k], g)] for _ in range(n)], [lr * min(1, (i + 1) / 3) * (1 - .7 * i / n) for i in range(n)]); k += 1
            hist[k] = l
        torch.save({"patch": [(a.cpu(), b.cpu()) for a, b in patch], "next": k, "loss": hist}, f + ".tmp"); os.replace(f + ".tmp", f); print(tag, k, "of", end, "last losses", list(hist.values())[-2:], round(time.time() - t), "s", flush=True)
        if k < end: print("not finished, call again"); return
        ok = []; P = [fr.ids(q["ask"]) for q in Q]; A = [fr.ids(" " + q["answer"]) for q in Q]
        for i in range(0, len(Q) if limit is None else 32, 32): j = list(range(i, min(len(Q), i + 32))); r = right(fr, [P[q] for q in j] * K, [A[q] for q in j] * K, patch); ok.append(np.array(r).reshape(K, -1))
        ok = np.concatenate(ok, 1).astype(float); q = Q[:ok.shape[1]]; nam = np.array([x["named"] for x in q]); late = np.array([when[x["world"]] for x in q]); cut = np.quantile(late, [.25, .75]); res[tag] = {}
        for i, s in enumerate(SC): res[tag]["learning rate %g" % (lr * s)] = {("without name", "with name")[c]: {"all": float(ok[i][nam == c].mean()), "read last": float(ok[i][(nam == c) & (late >= cut[1])].mean()), "read long ago": float(ok[i][(nam == c) & (late <= cut[0])].mean())} for c in (0, 1)}
        json.dump(res, open(out, "w"), indent=1); print(tag, json.dumps(res[tag]), round(time.time() - t), "s", flush=True)
    print("nothing left to do", round(time.time() - t), "s")
if __name__ == "__main__":
    run = sys.argv[1]; SET.update(EARS[RUNS[run]["model"]]); go(run, float(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else None)
