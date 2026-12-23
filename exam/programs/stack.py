"""EXAM 3: contexts under contexts.  A parent patch (one per kind of place) lives between a first ear (layer 5) and a second ear (layer 15).
Awake, it changes what the second ear hears. It tunes itself only on what its four children have read (three openings each), with one wish:
two pieces of texts of the same child should sound alike, pieces of its brothers and sisters different.
For comparison: the same patch, but one for all places together, always awake.
   stack.py train RUN parents|shared      stack.py ask RUN        RUN: practice (seed 79) or exam (the 128 worlds of the living bank)"""
import sys
from bank import *
from living import the_map, make_texts, nm
from lib import WORK, beaten_by, crowd_curve
DEV = os.environ.get("UNDER_DEVICE", "cpu")
RUNS = {"practice": dict(model="smol135", seed=79, kinds=32, per=4, visits=3), "exam": dict(model="smol135", seed=2026, kinds=32, per=4, visits=3)}
LOW, HIGH, RANK, LR, STEPS, CROP, TEMP = 5, 15, 4, .003, 60, 14, .1

class Stack(Frozen):
    def __init__(s, name):
        super().__init__(name, LOW, device=DEV)
        for l in range(HIGH, s.L):                                      # no patches above the second ear
            for n in ("up_proj", "down_proj"): w = getattr(s.core.layers[l].mlp, n); setattr(s.core.layers[l].mlp, n, w.base)
        s.slots = s.slots[:2 * (HIGH - LOW)]; s.shapes = s.shapes[:2 * (HIGH - LOW)]
    def hear(s, h, m):
        pe = s.pos(h)
        for l in range(LOW, HIGH): h = s.run(l, h, pe)
        return bell_state(h, m)

def map2(model):
    z = np.load(WORK + "worlds_%s_practice.npz" % model); li = models.layers(model).index(HIGH); d = z["I"].shape[-1]; a, b = z["I"][:, :, li].reshape(-1, d), z["Q"][:, :, :, li].reshape(-1, d)
    return [torch.tensor(v).to(DEV) for v in (a.mean(0), a.std(0), b.mean(0), b.std(0))]

def train(run, who):
    t = time.time(); R = RUNS[run]; W, T, Q = make_texts(R); fr = Stack(R["model"]); ca, sa, _, _ = map2(R["model"]); kinds = sorted({w["kind"] for w in W}); fam = {k: [w["id"] for w in W if w["kind"] == k] for k in kinds}
    texts = {w["id"]: [fr.ids(x["open"]) for x in T if x["world"] == w["id"]] for w in W}; G = len(kinds) if who == "parents" else 1; patch = fr.fresh(G, RANK, 5); par = [v.requires_grad_(True) for ab in patch for v in ab]; opt = torch.optim.Adam(par, lr=LR, betas=(.9, .99)); g = random.Random(11); fr.wake(patch); hist = []
    def piece(ids):
        n = min(len(ids), g.randrange(8, CROP + 1)); a = g.randrange(0, len(ids) - n + 1); return ids[a:a + n]
    for st in range(STEPS):
        for o in opt.param_groups: o["lr"] = LR * min(1, (st + 1) / 5) * (1 - .8 * st / STEPS)
        batch = [piece(g.choice(texts[c])) for k in kinds for c in fam[k] for _ in range(2)]; x, m = fr.pad(batch); h = fr.below(x); v = (fr.hear(h, m) - ca) / sa; v = Fn.normalize(v, dim=-1).reshape(len(kinds), 4, 2, -1)
        a, b = v[:, :, 0], v[:, :, 1]; lo = torch.einsum("kid,kjd->kij", a, b) / TEMP; y = torch.arange(4, device=DEV).expand(len(kinds), 4); loss = (Fn.cross_entropy(lo.reshape(-1, 4), y.reshape(-1), reduction="sum") + Fn.cross_entropy(lo.transpose(1, 2).reshape(-1, 4), y.reshape(-1), reduction="sum")) / 8
        opt.zero_grad(); loss.backward(); opt.step(); hist.append(float(loss.detach()) / len(kinds))
        if st % 10 == 9: print(st + 1, "steps, loss", round(np.mean(hist[-10:]), 3), "(guessing: %.3f)" % np.log(4), round(time.time() - t), "s", flush=True)
    torch.save([(a.detach().cpu().half(), b.detach().cpu().half()) for a, b in patch], WORK + "stack_%s_%s.pt" % (run, who)); json.dump(hist, open(WORK + "stack_%s_%s.json" % (run, who), "w"))

@torch.no_grad()
def ask(run):
    t = time.time(); R = RUNS[run]; W, T, Q = make_texts(R); fr = Stack(R["model"]); ca, sa, cq, sq = map2(R["model"]); m1, _ = the_map(R["model"]); (c1, s1), (c2, s2) = m1["open"], m1["ask"]; kinds = sorted({w["kind"] for w in W}); at = {k: i for i, k in enumerate(kinds)}; kw = np.array([at[w["kind"]] for w in W]); M = len(W)
    te = [(x["world"], fr.ids(x["open"])) for x in T]; qu = [(q["world"], fr.ids(q["ask"])) for q in Q]; own = np.array([w for w, _ in qu]); nam = np.array([q["named"] for q in Q]); tw = np.array([w for w, _ in te])
    def low(rows):
        out = []
        for i in range(0, len(rows), 64): x, m = fr.pad([r[1] for r in rows[i:i + 64]]); out.append((fr.below(x), m))
        return out
    lt, lq = low(te), low(qu)
    def first(L): return torch.cat([bell_state(h, m) for h, m in L]).cpu().numpy()
    def second(L, rows, patch, who):
        out = []; i = 0
        for h, m in L:
            n = len(h); w = None if patch is None else [(a[who[i:i + n]], b[who[i:i + n]]) for a, b in patch]; fr.wake(w); out.append(fr.hear(h, m)); fr.wake(None); i += n
        return torch.cat(out)
    def bells(v): return nm(np.stack([v[tw == w].mean(0) for w in range(M)]))
    res = {}; sib = kw[None] == kw[own][:, None]
    def report(tag, S, tree=None):
        row = {}
        for n in (0, 1):
            k = nam == n; inside = np.where(sib, S, -9).argmax(1) == own; r = {"among its 3 siblings": float(inside[k].mean())}
            if tree is None: r["among all %d" % M] = float((S.argmax(1) == own)[k].mean())
            else: r["among all %d" % M] = float(((np.where(kw[None] == tree[:, None], S, -9)).argmax(1) == own)[k].mean())
            row[("without name", "with name")[n]] = r
        res[tag] = row; print(tag, {a: {b: round(c, 3) for b, c in d.items()} for a, d in row.items()}, flush=True)
    S1 = nm((first(lq) - c2) / s2) @ bells((first(lt) - c1) / s1).T; report("first ear (layer %d), frozen, flat row" % LOW, S1); top = kw[S1.argmax(1)]; print("right parent by the first ear:", [round(float((top == kw[own])[nam == n].mean()), 3) for n in (0, 1)])
    res["right parent by the first ear"] = [float((top == kw[own])[nam == n].mean()) for n in (0, 1)]
    a, q = second(lt, te, None, None), second(lq, qu, None, None); S2 = nm(((q - cq) / sq).cpu().numpy()) @ bells(((a - ca) / sa).cpu().numpy()).T; report("second ear (layer %d), nobody awake, flat row" % HIGH, S2); report("both frozen ears added", S1 + S2)
    for who in ("shared", "parents"):
        f = WORK + "stack_%s_%s.pt" % (run, who)
        if not os.path.exists(f): continue
        P = [(x.float().to(DEV), y.float().to(DEV)) for x, y in torch.load(f)]; z = lambda n: torch.zeros(n, dtype=torch.long, device=DEV)
        if who == "shared":
            a, q = second(lt, te, P, z(len(te))), second(lq, qu, P, z(len(qu))); S = nm(((q - cq) / sq).cpu().numpy()) @ bells(((a - ca) / sa).cpu().numpy()).T; report("second ear, one patch for all places awake, flat row", S); report("one patch for all places, added to the first ear", S + S1); continue
        a = second(lt, te, P, torch.tensor(kw[tw]).to(DEV)); B = bells(((a - ca) / sa).cpu().numpy())                     # every child bell is stored with its own parent awake
        q = second(lq, qu, P, torch.tensor(kw[own]).to(DEV)); S = nm(((q - cq) / sq).cpu().numpy()) @ B.T; report("second ear, the right parent awake", S, kw[own]); report("the right parent awake, added to the first ear", S + S1, kw[own])
        q = second(lq, qu, P, torch.tensor(top).to(DEV)); S = nm(((q - cq) / sq).cpu().numpy()) @ B.T; report("the whole stack: first ear wakes a parent, second ear picks the child", S, top); report("the whole stack, both ears added for the child", S + S1, top)
    json.dump(res, open(WORK + "stack_%s.json" % run, "w"), indent=1); print(round(time.time() - t), "s")
if __name__ == "__main__":
    if sys.argv[1] == "all":                                                      # everything for one run; the exam only after its marks have been written down
        if sys.argv[2] == "exam" and "## Part D" not in open(HERE + "/marks.md").read(): print("the marks of part D are missing, nothing done"); sys.exit(0)
        train(sys.argv[2], "parents"); train(sys.argv[2], "shared"); ask(sys.argv[2]); print("nothing left to do")
    elif sys.argv[1] == "train": train(sys.argv[2], sys.argv[3])
    else: ask(sys.argv[2])
