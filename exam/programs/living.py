"""EXAM 2: the living bank.  One frozen model, one doorbell and one tiny patch per made-up world.
   living.py plan  RUN        worlds, texts, their states, who rings for which text (frozen model only)
   living.py bank  RUN        the patches tune themselves, visit after visit (repeat until "nothing left")
   living.py one   RUN RANK   for comparison: one single patch reads the same texts in the same order (repeat until "nothing left")
   living.py ask   RUN        all questions, all ways of answering (repeat until "nothing left")
RUN: practice (few worlds, seed 77) or exam (128 worlds, seed 2026)"""
import sys, zlib
from bank import *
from lib import squad, beaten_by, crowd_curve, WORK
import wstates
RUNS = {"practice128": dict(model="smol135", seed=79, kinds=32, per=4, visits=3), "practice32": dict(model="smol135", seed=80, kinds=8, per=4, visits=3), "tiny": dict(model="smol135", seed=78, kinds=2, per=1, visits=3), "practice": dict(model="smol135", seed=78, kinds=8, per=2, visits=3), "exam": dict(model="smol135", seed=2026, kinds=32, per=4, visits=3), "qwen": dict(model="qwen25", seed=2026, kinds=32, per=4, visits=3), "mini": dict(model="smol135", seed=78, kinds=4, per=1, visits=1), "qwen_test": dict(model="qwen25", seed=78, kinds=4, per=1, visits=1)}
EARS = {"smol135": dict(ear=5, start=15), "qwen25": dict(ear=4, start=12)}
SET = dict(ear=5, start=15, rank=4, lr=.01, steps=16, group=8, reorder=True)          # ear and start are set by the model          # ear: the layer the bells listen to; start: first layer with patches
nm = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)

def the_map(model):
    """center and scale of every neuron at the listening layer, from 256 practice worlds (seed 77): for whole texts, for openings, for questions.
    Also the loudness above which a text counts as known: at most 1 of 100 new practice worlds is mistaken for one of 128 others that were read once."""
    z = np.load(WORK + "worlds_%s_practice.npz" % model); li = models.layers(model).index(SET["ear"]); d = z["I"].shape[-1]; f = lambda x: (x.reshape(-1, d).mean(0), x.reshape(-1, d).std(0)); P, I, Q = z["P"][:, :, li], z["I"][:, :, li], z["Q"][:, :, :, li]
    m = {"text": f(P), "open": f(I), "ask": f(Q)}; h = lambda x: (x - m["text"][0]) / m["text"][1]; loud = (nm(h(P[:128, 3])) @ nm(h(P[128:, 0])).T).max(1); return m, float(np.quantile(loud, .99))

def make_texts(R):
    """every world is met several times, all texts in one random order; nobody tells the system which world a text belongs to"""
    W = worlds.make(R["seed"], R["kinds"], R["per"]); g = random.Random(R["seed"] + 1); T = []; Q = []
    for v in range(R["visits"]):
        for w in W: i = worlds.intro(w, g); T.append({"world": w["id"], "open": i, "text": i + " " + " ".join(worlds.facts(w, g))})
    g.shuffle(T)
    for w in W:
        for named in (0, 1):
            for s in range(8): Q.append({"world": w["id"], "named": named, "slot": s, "ask": worlds.cue(w, g, bool(named)) + " " + worlds.SLOTS[s][0], "answer": w["facts"][s]})
    return W, T, Q

def plan(run):
    """the life of the bank as the frozen model hears it: a text arrives; is a bell loud enough? then that patch wakes, otherwise a new patch is born"""
    R = RUNS[run]; W, T, Q = make_texts(R); m, th = the_map(R["model"]); li = models.layers(R["model"]).index(SET["ear"]); nT = len(T); norm = lambda v, k: (v - m[k][0]) / m[k][1]
    h, n, lens = wstates.read(R["model"], [t["text"] for t in T] + [t["open"] for t in T] + [q["ask"] for q in Q]); h = h[:, li]; x, o, y = norm(h[:nT], "text"), norm(h[nT:2 * nT], "open"), norm(h[2 * nT:], "ask")
    bell, askbell, count, born, log = [], [], [], [], []
    for k, t in enumerate(T):
        loud = nm(np.stack(bell)) @ nm(x[k]) if bell else np.array([-1.]); j = int(loud.argmax())
        if loud[j] > th: ev = "right" if born[j] == t["world"] else "wrong"
        else: j = len(bell); ev = "born" if t["world"] not in born else "born again"; born.append(t["world"]); bell.append(np.zeros(x.shape[1])); askbell.append(np.zeros(x.shape[1])); count.append(0)
        bell[j] = (bell[j] * count[j] + x[k]) / (count[j] + 1); askbell[j] = (askbell[j] * count[j] + o[k]) / (count[j] + 1); count[j] += 1; t.update(patch=j, loud=float(loud.max()), event=ev, visit=count[j] - 1)
    S = nm(y) @ nm(np.stack(askbell)).T; E = {e: sum(t["event"] == e for t in T) for e in ("born", "right", "wrong", "born again")}
    np.savez(WORK + "living_%s_plan.npz" % run, S=S, bell=np.stack(bell), askbell=np.stack(askbell), x=x, o=o, y=y)
    json.dump({"R": R, "SET": SET, "threshold": th, "W": W, "T": T, "Q": Q, "born": born, "events": E}, open(WORK + "living_%s_plan.json" % run, "w"))
    nam = np.array([q["named"] for q in Q]); qw = np.array([q["world"] for q in Q]); hit = np.array(born)[S.argmax(1)] == qw; print(len(W), "worlds,", nT, "texts,", n, "tokens heard; threshold %.3f;" % th, E, "patches", len(born), "| texts", np.mean(lens[:nT]), "tokens, questions", np.mean(lens[2 * nT:]))
    for k in (0, 1): print("questions", ("without", "with")[k], "the name: a right bell is the loudest:", round(float(hit[nam == k].mean()), 3))
def load(run): return json.load(open(WORK + "living_%s_plan.json" % run)), np.load(WORK + "living_%s_plan.npz" % run)

def reorder(t, g):
    """the same text with its sentences (after the opening) in another order: nothing new, but the order can't be learned by heart"""
    rest = [x + "." for x in t["text"][len(t["open"]) + 1:].rstrip(".").split(". ")]; g.shuffle(rest); return t["open"] + " " + " ".join(rest)

def tune(fr, patch, texts, steps, lr, seed=0):
    """every patch k reads its text k for some steps, each time with the sentences in a new order; the optimizer starts new at every visit, so nothing but the patch itself has to be kept"""
    par = [t.requires_grad_(True) for ab in patch for t in ab]; opt = torch.optim.Adam(par, lr=lr, betas=(.9, .99)); dice = [random.Random(zlib.crc32(t["text"].encode()) + seed) for t in texts]; first = last = None
    for st in range(steps):
        for o in opt.param_groups: o["lr"] = lr * min(1, (st + 1) / 3) * (1 - .7 * st / steps)
        x, m = fr.pad([fr.ids(reorder(t, g) if SET["reorder"] else t["text"]) for t, g in zip(texts, dice)]); fr.wake(None); h = fr.below(x); fr.wake(patch); mk = m[:, 8:].float()
        lo = fr.head(fr.above(h)[:, 7:-1]); ce = Fn.cross_entropy(lo.reshape(-1, lo.shape[-1]).float(), x[:, 8:].reshape(-1), reduction="none").reshape(mk.shape); each = (ce * mk).sum(1) / mk.sum(1)
        opt.zero_grad(); each.sum().backward(); opt.step(); last = each.detach().cpu().numpy(); first = last if first is None else first
    fr.wake(None); return [(a.detach(), b.detach()) for a, b in patch], first, last
def ear_split(R): fr = Frozen(R["model"], SET["start"], os.environ.get("UNDER_DEVICE", "cpu")); return fr
def pfile(run, j): return WORK + "patches_%s/%03d.pt" % (run, j)
def save_patch(run, j, patch, k): torch.save([(a[k].half().cpu().clone(), b[k].half().cpu().clone()) for a, b in patch], pfile(run, j) + ".tmp"); os.replace(pfile(run, j) + ".tmp", pfile(run, j))
def load_patches(run, js, dev="cpu"):
    P = {j: torch.load(pfile(run, j)) for j in set(js)}; n = len(P[js[0]]); return [(torch.stack([P[j][l][0] for j in js]).float().to(dev), torch.stack([P[j][l][1] for j in js]).float().to(dev)) for l in range(n)]

def bank(run, budget=200):
    t = time.time(); D, _ = load(run); R, T = D["R"], D["T"]; os.makedirs(WORK + "patches_%s" % run, exist_ok=True); st = WORK + "living_%s_bank.json" % run
    done = json.load(open(st)) if os.path.exists(st) else {"texts": {}, "loss": {}}; fr = ear_split(R); M = len(D["born"]); queue = {j: [k for k, x in enumerate(T) if x["patch"] == j] for j in range(M)}
    while True:
        todo = {j: [k for k in q if k not in done["texts"].get(str(j), [])] for j, q in queue.items()}; todo = [(len(done["texts"].get(str(j), [])), j, q[0]) for j, q in todo.items() if q]; todo.sort()
        if not todo: print("nothing left"); finished = True; break
        if time.time() - t > budget: print(sum(len(q) for q in queue.values()) - sum(len(v) for v in done["texts"].values()), "texts still to read"); finished = False; break
        same = [x for x in todo if (x[0] == 0) == (todo[0][0] == 0)][:SET["group"]]; js = [x[1] for x in same]
        if same[0][0] == 0:                                                      # a patch is born: random first half, zero second half, own dice for every patch
            one = [fr.fresh(1, SET["rank"], 1000 + j) for j in js]; patch = [(torch.cat([o[l][0] for o in one]), torch.cat([o[l][1] for o in one])) for l in range(len(one[0]))]
        else: patch = load_patches(run, js, fr.dev)
        patch, a, b = tune(fr, patch, [T[k] for _, _, k in same], SET["steps"], SET["lr"])
        for i, (_, j, k) in enumerate(same): save_patch(run, j, patch, i); done["texts"].setdefault(str(j), []).append(k); done["loss"][str(k)] = [float(a[i]), float(b[i])]
        json.dump(done, open(st, "w"))
    print("mean loss at first and last step of a visit:", {v: [round(float(np.mean([done["loss"][str(k)][e] for k in range(len(T)) if str(k) in done["loss"] and T[k]["visit"] == v] or [0])), 3) for e in (0, 1)] for v in range(R["visits"])}, round(time.time() - t), "s"); return finished

def one(run, rank, replay=False, budget=200):
    """for comparison: a single patch of the same or a bigger size reads the same texts in the same order, same steps, same learning rate.
    replay: it is allowed to keep all texts and re-reads random ones, 8 at a time, with the same total number of text readings as the whole bank"""
    t = time.time(); D, _ = load(run); T = D["T"]; tag = "one%d%s" % (rank, "r" if replay else ""); f = WORK + "living_%s_%s.pt" % (run, tag); fr = ear_split(D["R"]); end = len(T)
    if os.path.exists(f): z = torch.load(f, weights_only=False); patch, k, marks = [(a.to(fr.dev), b.to(fr.dev)) for a, b in z["patch"]], z["next"], z["marks"]
    else: patch, k, marks = fr.fresh(1, rank, 999), 0, {}
    while k < end and time.time() - t < budget:
        if replay:                                                         # 16 steps with 8 texts each = 8 texts read 16 times, like one round of the bank
            g = random.Random(k); pick = [T[g.randrange(len(T))] for _ in range(8 * SET["steps"])]; patch, a, b = tune_many(fr, patch, pick, SET["lr"] * (1 - .9 * k / end)); k = min(end, k + 8)
        else: patch, a, b = tune(fr, patch, [T[k]], SET["steps"], SET["lr"]); k += 1
        marks[k] = [float(a[0]), float(b[0])]
    torch.save({"patch": [(a.cpu(), b.cpu()) for a, b in patch], "next": k, "marks": marks}, f + ".tmp"); os.replace(f + ".tmp", f); print(tag, "texts read", k, "of", end, "last losses", list(marks.values())[-2:], "nothing left" if k == end else "", round(time.time() - t), "s"); return k == end
def tune_many(fr, patch, texts, lr, batch=8):
    """one patch, a new batch of texts at every step"""
    par = [t.requires_grad_(True) for ab in patch for t in ab]; opt = torch.optim.Adam(par, lr=lr, betas=(.9, .99)); first = last = None; g = random.Random(len(texts))
    for st in range(0, len(texts), batch):
        for o in opt.param_groups: o["lr"] = lr * min(1, (st // batch + 1) / 3)
        x, m = fr.pad([fr.ids(reorder(t, g)) for t in texts[st:st + batch]]); fr.wake(None); h = fr.below(x); fr.wake(patch); mk = m[:, 8:].float(); lo = fr.head(fr.above(h)[:, 7:-1])
        ce = Fn.cross_entropy(lo.reshape(-1, lo.shape[-1]).float(), x[:, 8:].reshape(-1), reduction="none").reshape(mk.shape); loss = ((ce * mk).sum(1) / mk.sum(1)).mean(); opt.zero_grad(); loss.backward(); opt.step(); last = [float(loss.detach())]; first = first or last
    fr.wake(None); return [(a.detach(), b.detach()) for a, b in patch], first, last

def ask(run, budget=200):
    """every needed pair (question, patch) once.  ways: -1 = nothing awake; j = patch j awake; 'r1','r64' = the single patches;
    'text' = the newest text of the world put in front of the question; 'textM' = the text whose bell rings"""
    t = time.time(); D, z = load(run); R, T, Q = D["R"], D["T"], D["Q"]; S = z["S"]; born = np.array(D["born"]); qw = np.array([q["world"] for q in Q]); fr = ear_split(R); M = S.shape[1]; own = np.where(born[None] == qw[:, None], S, -9).argmax(1); f = WORK + "living_%s_answers.json" % run; got = json.load(open(f)) if os.path.exists(f) else {}
    sizes = [m for m in (8, 16, 32, 64, 128) if m < M] + [M]; first = {w: int(np.where(born == w)[0][0]) for w in set(born.tolist())}; need = []
    for q in range(len(Q)):
        ways = {-1, int(own[q])} | {int(S[q, :m].argmax()) for m in sizes if first[Q[q]["world"]] < m}
        need += [(q, w) for w in ways if "%d|%d" % (q, w) not in got]
    need.sort(key=lambda x: (x[1] == -1, x[0])); P = [fr.ids(q["ask"]) for q in Q]; A = [fr.ids(" " + q["answer"]) for q in Q]; i = 0
    while i < len(need) and time.time() - t < budget:
        b = [x for x in need[i:i + 64] if (x[1] == -1) == (need[i][1] == -1)]; i += len(b); patch = None if b[0][1] == -1 else load_patches(run, [w for _, w in b], fr.dev)
        for (q, w), r in zip(b, right(fr, [P[q] for q, _ in b], [A[q] for q, _ in b], patch)): got["%d|%d" % (q, w)] = int(r)
    json.dump(got, open(f, "w"))
    if i < len(need): print(len(need) - i, "answers still to give", round(time.time() - t), "s"); return False
    for rank in ("4", "64", "64r"):
        g = WORK + "living_%s_one%s.pt" % (run, rank)
        if not os.path.exists(g): continue
        p1 = torch.load(g, weights_only=False); p1["patch"] = [(a.to(fr.dev), b.to(fr.dev)) for a, b in p1["patch"]]
        if p1["next"] < len(T): continue
        for i in range(0, len(Q), 64):
            if time.time() - t > budget: json.dump(got, open(f, "w")); print("one patch: more to ask"); return False
            b = [q for q in range(i, min(len(Q), i + 64)) if "%d|one%s" % (q, rank) not in got]
            if b:
                for q, r in zip(b, right(fr, [P[q] for q in b], [A[q] for q in b], p1["patch"])): got["%d|one%s" % (q, rank)] = int(r)
    json.dump(got, open(f, "w"))
    newest = {}                                                               # the text itself instead of the patch
    for k, x in enumerate(T): newest[x["patch"]] = k
    nt = [(q, "text") for q in range(len(Q))] + [(q, "textM") for q in range(len(Q))]; i = 0; nt = [x for x in nt if "%d|%s" % x not in got]; ring = S.argmax(1)
    while i < len(nt) and time.time() - t < budget:
        b = nt[i:i + 32]; i += 32; pre = [fr.ids(T[newest[int(own[q] if w == "text" else ring[q])]]["text"]) + fr.ids("\n") + P[q] for q, w in b]
        for (q, w), r in zip(b, right(fr, pre, [A[q] for q, _ in b])): got["%d|%s" % (q, w)] = int(r)
    json.dump(got, open(f, "w"))
    if i < len(nt): print(len(nt) - i, "answers from texts still to give", round(time.time() - t), "s"); return False
    n = np.array([q["named"] for q in Q]); v = lambda w: np.array([got["%d|%s" % (q, w if isinstance(w, str) else int(w[q]))] for q in range(len(Q))])
    show = {"nothing awake": v(-np.ones(len(Q))), "right patch": v(own), "patch that rings": v(ring), "right text in front": v("text"), "text that rings in front": v("textM")}
    for rank, nme in (("4", "one patch, same size"), ("64", "one patch, 16 times the size"), ("64r", "the same, re-reading all")):
        if "0|one%s" % rank in got: show[nme] = v("one%s" % rank)
    for k_, x in show.items(): print("%-28s without name %.3f   with name %.3f" % (k_, x[n == 0].mean(), x[n == 1].mean()))
    print("nothing left", round(time.time() - t), "s"); return True

def outer(model):
    """the outer bell: is this question about one of my places at all?  Heard relative to ordinary encyclopedia questions (practice articles), not relative to the other places"""
    li = models.layers(model).index(SET["ear"]); p = squad(model, "practice"); v = p["q"][:, 0, li]; c, s = v.mean(0), v.std(0); z = np.load(WORK + "worlds_%s_practice.npz" % model); w = nm((z["I"][128:, :3, li].mean(1) - c) / s)
    return c, s, float(np.quantile((nm((v - c) / s) @ w.T).max(1), .99))          # at most 1 of 100 ordinary questions wakes one of 128 practice places

def silence(run, texts=512):
    t = time.time(); D, z = load(run); R, T, Q = D["R"], D["T"], D["Q"]; model = R["model"]; li = models.layers(model).index(SET["ear"]); m, th = the_map(model); c, s, tho = outer(model); M = len(D["born"]); e = squad(model, "exam")
    B = nm(z["bell"]); X = nm((e["a"][:, li, -1] - m["text"][0]) / m["text"][1]) @ B.T; known = np.array([t_["loud"] for t_ in T if t_["event"] in ("right", "wrong", "born again")])
    O = nm((z["askbell"] * m["open"][1] + m["open"][0] - c) / s); U = nm((e["q"][:, 0, li] - c) / s) @ O.T; own = nm((z["y"] * m["ask"][1] + m["ask"][0] - c) / s) @ O.T; nam = np.array([q["named"] for q in Q])
    sizes = [k for k in (8, 16, 32, 64, 128) if k < M] + [M]; out = {"threshold for texts": th, "unrelated paragraphs": len(X), "loudest bell for an unrelated paragraph, highest of all": float(X.max()), "loudest bell for texts of known worlds, lowest and median": [float(known.min()), float(np.median(known))],
        "unrelated paragraphs that wake a patch, by number of patches": {k: float((X[:, :k].max(1) > th).mean()) for k in sizes}, "threshold of the outer bell for questions": tho, "unrelated questions": len(U), "unrelated questions that wake a patch, by number of patches": {k: float((U[:, :k].max(1) > tho).mean()) for k in sizes},
        "questions about the places let in": {"without name": float((own.max(1) > tho)[nam == 0].mean()), "with name": float((own.max(1) > tho)[nam == 1].mean())}}
    # bit for bit: the whole system against a second, untouched copy of the model
    from transformers import AutoModelForCausalLM
    fr = ear_split(R); clean = AutoModelForCausalLM.from_pretrained(models.path(model), dtype=torch.float32, attn_implementation="sdpa").eval(); d = json.load(open(HERE + "/data/squad_train.json"))["data"]; g = random.Random(4)
    para = [g.choice(d[a]["paragraphs"]) for a in g.choices([a for a in range(len(d)) if a % 4], k=2 * texts)]; rows = [("text", fr.ids(p["context"])[:64]) for p in para] ; rows = [r for r in rows if len(r[1]) == 64][:texts]; rows += [("question", fr.ids(p["qas"][0]["question"].strip())) for p in para[:texts]]
    rows.sort(key=lambda r: (r[0], len(r[1]))); stat = {k: {"run": 0, "a bell rang": 0, "silent": 0, "silent and every output number identical": 0} for k in ("text", "question")}; i = 0; js = list(range(M)); numbers = 0
    while i < len(rows):
        b = [r for r in rows[i:i + 32] if r[0] == rows[i][0] and len(r[1]) == len(rows[i][1])]; i += len(b); x = torch.tensor([r[1] for r in b]); kind = b[0][0]
        with torch.no_grad():
            hid = fr.core.embed_tokens(x); pe = fr.pos(hid)
            for l in range(SET["ear"]): hid = fr.run(l, hid, pe)
            v = hid[:, 1:64].mean(1).numpy(); ring = ((nm((v - m["text"][0]) / m["text"][1]) @ B.T).max(1) > th) if kind == "text" else ((nm((v - c) / s) @ O.T).max(1) > tho)
            for l in range(SET["ear"], SET["start"]): hid = fr.run(l, hid, pe)
            out_ = torch.empty(len(b), x.shape[1], fr.m.config.vocab_size); q = np.where(~ring)[0]; w = np.where(ring)[0]
            fr.wake(None); full = fr.head(fr.above(hid)); out_[q] = full[q]                       # nobody awake
            clean_ = clean(input_ids=x, use_cache=False).logits; same = (out_ == clean_).reshape(len(b), -1).all(1).numpy()
        r = stat[kind]; r["run"] += len(b); r["a bell rang"] += len(w); r["silent"] += len(q); r["silent and every output number identical"] += int(same[q].sum()); numbers += int(clean_[q].numel())
    out["bit for bit against an untouched copy"] = stat; out["output numbers compared"] = numbers
    json.dump(out, open(WORK + "living_%s_silence.json" % run, "w"), indent=1); print(json.dumps(out, indent=1), round(time.time() - t), "s")

def news(run, how=32):
    """some places change their password; a new text about each of them arrives; nobody says which patch is meant, the bell decides; only that patch reads on"""
    t = time.time(); D, z = load(run); R, T, Q, W, born = D["R"], D["T"], D["Q"], D["W"], np.array(D["born"]); fr = ear_split(R); M = len(born); g = random.Random(R["seed"] + 7); chosen = sorted(g.sample(range(len(W)), min(how, len(W) // 2))); m, th = the_map(R["model"]); li = models.layers(R["model"]).index(SET["ear"]); N = []
    for w in chosen:
        new = worlds.name_of(g).lower(); v = dict(W[w]); v["facts"] = list(v["facts"]); v["facts"][2] = new; i = worlds.intro(v, g); N.append({"world": w, "new": new, "open": i, "text": i + " " + " ".join(worlds.facts(v, g))})
    h, _, _ = wstates.read(R["model"], [x["text"] for x in N]); X = nm((h[:, li] - m["text"][0]) / m["text"][1]) @ nm(z["bell"]).T; ring = X.argmax(1); known = X.max(1) > th; right_bell = born[ring] == np.array([x["world"] for x in N])
    crc = lambda: [zlib.crc32(open(pfile(run, j), "rb").read()) for j in range(M)]; before = crc(); patches = {}
    for i in range(0, len(N), SET["group"]):
        b = list(range(i, min(len(N), i + SET["group"]))); p, a, l = tune(fr, load_patches(run, [int(ring[k]) for k in b], fr.dev), [N[k] for k in b], SET["steps"], SET["lr"])
        for e, k in enumerate(b): patches[int(ring[k])] = [(A[e:e + 1], B[e:e + 1]) for A, B in p]
    after = crc(); res = {"places with news": len(N), "recognized as known": int(known.sum()), "right patch woken": int(right_bell.sum()), "stored patches": M, "stored patches changed without being woken": sum(a != b for a, b in zip(before, after))}
    S = z["S"]; newof = {x["world"]: x["new"] for x in N}; P, A, L, meta = [], [], [], []; get = lambda j: patches[j] if j in patches else load_patches(run, [j], fr.dev)
    for q in range(len(Q)):
        if Q[q]["world"] not in newof: continue
        s = Q[q]["slot"]; j = int(np.where(born == Q[q]["world"], S[q], -9).argmax()); told = fr.ids(" " + (newof[Q[q]["world"]] if s == 2 else Q[q]["answer"]))
        for w, tag in ((j, "right patch"), (int(S[q].argmax()), "patch that rings")): P.append(fr.ids(Q[q]["ask"])); A.append(told); L.append(get(w)); meta.append((Q[q]["named"], "new password" if s == 2 else "the seven other facts", tag))
        if s == 2: P.append(fr.ids(Q[q]["ask"])); A.append(fr.ids(" " + Q[q]["answer"])); L.append(get(j)); meta.append((Q[q]["named"], "old password still given", "right patch"))
    ok = []
    for i in range(0, len(P), 64): b = range(i, min(len(P), i + 64)); ok += right(fr, [P[k] for k in b], [A[k] for k in b], [(torch.cat([L[k][l][0] for k in b]), torch.cat([L[k][l][1] for k in b])) for l in range(len(L[0]))])
    ok = np.array(ok)
    for x in sorted(set(meta)): k = np.array([y == x for y in meta]); res["%s, %s name, %s" % (x[1], ("without", "with")[x[0]], x[2])] = round(float(ok[k].mean()), 4)
    json.dump(res, open(WORK + "living_%s_news.json" % run, "w"), indent=1); print(json.dumps(res, indent=1), round(time.time() - t), "s")

def lock(run):
    """processor and graphics chip must not work on the same run at the same time: the chip waits for its turn, the processor leaves the work to the chip"""
    import atexit; f = WORK + "living_%s.lock" % run; dev = os.environ.get("UNDER_DEVICE", "cpu")
    while os.path.exists(f):
        try: os.kill(int(open(f).read().split()[0]), 0)
        except (OSError, ValueError, IndexError): break                                       # left over from a program that no longer runs
        if dev == "cpu": print("the chip is working on this run, nothing left for the processor"); sys.exit(0)
        time.sleep(5)
    open(f, "w").write("%d %s" % (os.getpid(), dev)); atexit.register(lambda: os.path.exists(f) and os.remove(f))

def everything(run, seconds):
    """for the graphics chip: one call does all steps, stops after the given time and goes on at the next call"""
    t = time.time(); left = lambda: seconds - (time.time() - t); model = RUNS[run]["model"]
    if not os.path.exists(WORK + "worlds_%s_practice.npz" % model): sys.argv = ["wstates.py", model, "77", "32", "8", "practice"]; wstates.main(); print("practice worlds read", round(time.time() - t), "s", flush=True)
    if not os.path.exists(WORK + "living_%s_plan.json" % run): plan(run); print("plan", round(time.time() - t), "s", flush=True)
    for step in (lambda: bank(run, left()), lambda: one(run, 4, False, left()), lambda: one(run, 64, False, left()), lambda: one(run, 64, True, left()), lambda: ask(run, left())):
        if left() < 5 or not step(): print("not finished, call again", round(time.time() - t), "s"); return
        print(round(time.time() - t), "s", flush=True)
    news(run); print("nothing left to do", round(time.time() - t), "s")

if __name__ == "__main__":
    what, run = sys.argv[1], sys.argv[2]; SET.update(EARS[RUNS[run]["model"]])
    if what in ("all", "bank", "one", "ask", "news"): lock(run)
    if what == "all": everything(run, float(sys.argv[3]))
    if what == "silence": silence(run)
    if what == "news": news(run)
    if what == "plan": plan(run)
    if what == "bank": bank(run, float(sys.argv[3]) if len(sys.argv) > 3 else 200)
    if what == "one": one(run, int(sys.argv[3]), "replay" in sys.argv)
    if what == "ask": ask(run, float(sys.argv[3]) if len(sys.argv) > 3 else 200)
