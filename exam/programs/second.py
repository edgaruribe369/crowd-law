"""EXAM 3: a second look, contexts under contexts with the patches that are already there.
The doorbell (level 1, frozen neurons) picks the K loudest patches.  Each of them wakes up and reads the question with its own weights (level 2).
The one that is least surprised by the question, compared with the sleeping model, stays awake and answers.  Nothing is trained for this.
Rule of the exam ("votes"): only if the loudest bell leads by less than 0.05; every word counts between -3 and +1; plus 20 times the loudness of the bell.
   second.py RUN SECONDS K [QUESTIONS (0 = all) [TEXTS]]      repeat until "nothing left to do"; UNDER_DEVICE=mps for the graphics chip"""
import living
from living import *

@torch.no_grad()
def look(run, seconds, K, limit=None):
    t = time.time(); D, z = load(run); Q, S = D["Q"], z["S"]; M = S.shape[1]; K = min(K, M); fr = ear_split(D["R"]); order = np.argsort(-S, axis=1)[:, :K]; f = WORK + "second_%s.npz" % run; L = 48
    if os.path.exists(f) and np.load(f)["loss"].shape[1] == K + 1: o = np.load(f); loss, ok, done = o["loss"], o["ok"], o["done"]
    else: loss, ok, done = np.full((len(Q), K + 1, L), np.nan, np.float32), np.zeros((len(Q), K + 1), np.int8), np.zeros(len(Q), bool)
    P = load_patches(run, list(range(M)), fr.dev); zero = [(torch.zeros_like(a[:1]), torch.zeros_like(b[:1])) for a, b in P]; P = [(torch.cat([a, c]), torch.cat([b, d])) for (a, b), (c, d) in zip(P, zero)]          # number M = nobody
    qi = [fr.ids(q["ask"]) for q in Q]; ai = [fr.ids(" " + q["answer"]) for q in Q]; todo = [q for q in range(len(Q)) if not done[q]]
    if limit: g = random.Random(1); g.shuffle(todo); todo = todo[:limit]
    todo.sort(key=lambda q: len(qi[q])); B = max(1, 72 // (K + 1))
    for i in range(0, len(todo), B):
        if time.time() - t > seconds: break
        b = todo[i:i + B]; x, m = fr.pad([qi[q] + ai[q] for q in b]); h = fr.below(x).repeat_interleave(K + 1, 0); js = torch.tensor(np.concatenate([np.append(order[q], M) for q in b])).to(fr.dev)
        fr.wake([(a[js], c[js]) for a, c in P]); lo = fr.head(fr.above(h)).float(); fr.wake(None); y = x.repeat_interleave(K + 1, 0)
        ce = Fn.cross_entropy(lo[:, :-1].reshape(-1, lo.shape[-1]), y[:, 1:].reshape(-1), reduction="none").reshape(len(y), -1).cpu().numpy(); top = lo.argmax(-1).cpu(); yc = y.cpu()
        for r in range(len(y)):
            q = b[r // (K + 1)]; k = r % (K + 1); n, e = len(qi[q]), len(ai[q]); v = ce[r, :n - 1]; loss[q, k, :len(v)] = v[:L]; ok[q, k] = bool((top[r, n - 1:n + e - 1] == yc[r, n:n + e]).all()); done[q] = True
    np.savez(f, loss=loss, ok=ok, done=done, order=order); print(int(done.sum()), "of", len(Q), "questions", round(time.time() - t), "s"); return bool(done.all())

@torch.no_grad()
def front(run, seconds, n=4):
    """the alternative that costs more: the newest texts of the n loudest bells stand in front of the question, the loudest one closest to it; nobody is awake"""
    t = time.time(); D, z = load(run); Q, T, S = D["Q"], D["T"], z["S"]; fr = ear_split(D["R"]); f = WORK + "second_%s_front%d.json" % (run, n); got = json.load(open(f)) if os.path.exists(f) else {}; newest = {}
    for k, x in enumerate(T): newest[x["patch"]] = k
    ti = {j: fr.ids(T[k]["text"]) + fr.ids("\n") for j, k in newest.items()}; todo = [q for q in range(len(Q)) if str(q) not in got]; order = np.argsort(-S, axis=1)[:, :n]
    for i in range(0, len(todo), 16):
        if time.time() - t > seconds: break
        b = todo[i:i + 16]; pre = [sum((ti[int(j)] for j in order[q][::-1]), []) + fr.ids(Q[q]["ask"]) for q in b]
        for q, r in zip(b, right(fr, pre, [fr.ids(" " + Q[q]["answer"]) for q in b])): got[str(q)] = int(r)
    json.dump(got, open(f, "w")); m = np.array([Q[int(q)]["named"] for q in got]); v = np.array(list(got.values())); print(n, "texts in front:", len(got), "of", len(Q), "without name %.3f with name %.3f" % (v[m == 0].mean() if (m == 0).any() else 0, v[m == 1].mean() if (m == 1).any() else 0), round(time.time() - t), "s"); return len(got) == len(Q)

def choose(loss, S, order, how, K):
    """which of the K candidates stays awake?"""
    d = loss[:, :-1] - loss[:, -1:]; d = d[:, :K]; bell = np.take_along_axis(S, order, 1)[:, :K]
    if how == "surprise": s = np.nansum(d, 2)
    elif how == "gains only": s = np.nansum(np.minimum(d, 0), 2)
    elif how == "surprise per piece, at most 2": s = np.nansum(np.clip(d, -2, 2), 2)
    elif how == "bell": s = -bell
    elif how == "votes":                                                          # the rule of the exam (marks.md, part D): bounded votes, and only if no bell is clearly the loudest
        c = (np.nansum(np.clip(d, -3, 1), 2) - 20 * bell).argmin(1); two = np.take_along_axis(S, order, 1)[:, :2]; return np.where(two[:, 0] - two[:, 1] < .05, c, 0)
    else: s = np.nansum(d, 2) - float(how.split()[-1]) * bell                     # "both 20": one unit of the bell counts as much as 20 nats
    return s.argmin(1)

def report(run, Ks=(2, 4, 8, 16), hows=("bell", "votes", "surprise", "gains only", "surprise per piece, at most 2", "both 10", "both 30")):
    D, z = load(run); Q = D["Q"]; S = z["S"]; o = np.load(WORK + "second_%s.npz" % run); use = o["done"]; born = np.array(D["born"]); w = np.array([q["world"] for q in Q]); n = np.array([q["named"] for q in Q]); order = o["order"]; res = {}
    for K in [k for k in Ks if k <= order.shape[1]]:
        for how in hows:
            c = choose(o["loss"], S, order, how, K); j = order[np.arange(len(Q)), c]; hit = born[j] == w; ans = o["ok"][np.arange(len(Q)), c]; inside = (born[order[:, :K]] == w[:, None]).any(1)
            res["%d candidates, %s" % (K, how)] = {("without name", "with name")[a]: {"right place": float(hit[use & (n == a)].mean()), "right answers": float(ans[use & (n == a)].mean()), "right one among the candidates": float(inside[use & (n == a)].mean())} for a in (0, 1)}
    return res, int(use.sum())
if __name__ == "__main__":
    run = sys.argv[1]; SET.update(EARS[RUNS[run]["model"]]); fin = look(run, float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else None); r, n = report(run)
    for k, v in r.items(): print("%-50s" % k, "  ".join("%s: place %.3f answers %.3f (inside %.3f)" % (a, x["right place"], x["right answers"], x["right one among the candidates"]) for a, x in v.items()))
    json.dump({"questions": n, "result": r}, open(WORK + "second_%s.json" % run, "w"), indent=1)
    if fin and len(sys.argv) > 5: fin = front(run, float(sys.argv[2]), int(sys.argv[5]))
    if fin: print("nothing left to do")
