"""EXAM 2b: the bank with real text.  Contexts are paragraphs of Wikipedia (SQuAD), the questions are written by people.
Every paragraph gets one patch, trained on this paragraph alone (sentences in a new order at every step).  The bells are those of exam 1: mean state of layer 5 over the first 63 tokens, cosine after scaling.
Worth of a patch: how much more probable it makes the right answer, in nats per token of the answer, compared with the model alone; and the share of answers that greedy writing gets exactly.
Reading alone, or half of the steps with cloze questions that a few lines of code make from the paragraph itself (quiz): "Question: The tower was built in what? Answer: 1889".  No other model helps, and no exam question is seen.
Who wakes: nobody, the right patch, the loudest bell, keyword search (BM25).  For comparison the text in front of the question: the right one, the one of the loudest bell, the one keyword search finds; and both, that text in front and its patch awake (with a stranger's patch awake as a check).
   real.py plan RUN | bank RUN [SECONDS] | ask RUN [SECONDS] | result RUN | all RUN SECONDS       RUN: try_STEPS_RATE[_quiz] (32 practice paragraphs) or exam (256 exam paragraphs)
   real.py night SECONDS          the four practice runs, the choice by the rule in marks.md, then the exam
   (repeat until "nothing left"; UNDER_DEVICE=mps for the graphics chip)"""
import sys, re
import living
from living import *
from exam1 import bell as scales, hear
from pilot16 import second
import ones
MODEL = "smol135"; EAR = 5
def setting(run):
    if run.startswith("try_"): x = run.split("_"); return dict(n=32, side="practice", steps=int(x[1]), lr=float(x[2]), quiz="quiz" in x)
    if run == "smoke": return dict(n=4, side="practice", steps=1, lr=.01, quiz=True)
    return dict(n=256, side="exam", **json.load(open(WORK + "real_choice.json")))                      # chosen on practice paragraphs, see marks.md
def shuffled(t, g): x = re.split(r"(?<=[.!?]) +", t["text"].strip()); g.shuffle(x); return " ".join(x)
def phrase(s, g):
    """a name, a number or a long word of the sentence, not its first word"""
    c = [m.span() for m in re.finditer(r"(?<=[ (\"])(?:\d[\d,.]*\d|\d|[A-Z][\w'-]+(?: (?:of |the |de )?[A-Z][\w'-]+)*)", s)] or [m.span() for m in re.finditer(r"(?<= )[a-z][a-z-]{6,}", s)]
    return g.choice(c) if c else None
def quizzed(t, g):
    """half of the steps: the paragraph itself, sentences shuffled; the other half: cloze questions made from its sentences, in the form of the exam"""
    if g.random() < .5: return shuffled(t, g)
    x = re.split(r"(?<=[.!?]) +", t["text"].strip()); g.shuffle(x); o = []
    for y in x:
        z = phrase(y, g)
        if z: o.append("Question: " + (y[:z[0]] + "what" + y[z[1]:]).rstrip(".!? ") + "?\nAnswer: " + y[z[0]:z[1]])
    return "\n".join(o[:6]) if o else shuffled(t, g)
living.reorder = shuffled; ones.reorder = shuffled
J = lambda run, k: WORK + "real_%s_%s.json" % (run, k)
def plan(run):
    s = setting(run); p, e = squad(MODEL, "practice"), squad(MODEL, s["side"]); d = json.load(open(HERE + "/data/squad_train.json"))["data"]; li = models.layers(MODEL).index(EAR); g = random.Random(2027); C = []
    order = list(range(len(e["art"]))); g.shuffle(order)
    for i in order:
        x = d[int(e["art"][i])]["paragraphs"][int(e["par"][i])]
        if len(x["context"]) > 1100: continue
        C.append({"row": i, "article": int(e["art"][i]), "text": x["context"].replace("\n", " "), "ask": [q["question"].strip() for q in x["qas"][:2]], "answer": [q["answers"][0]["text"].strip() for q in x["qas"][:2]]})
        if len(C) == s["n"]: break
    r = [c["row"] for c in C]; B = scales(p, li); A = hear(B, "a", e["a"][r][:, li, -1]); Y = np.concatenate([hear(B, "question", e["q"][r][:, j, li]) for j in (0, 1)]); S = Y @ A.T; own = np.tile(np.arange(len(C)), 2)
    from systems import bm25
    from rivals import words as split_
    base = [split_(d[int(a)]["paragraphs"][int(b)]["context"]) for a, b in zip(p["art"], p["par"])]; W = bm25([split_(c["text"]) for c in C], [split_(c["ask"][j]) for j in (0, 1) for c in C], base)       # word weights from the practice articles
    print("keyword search right", round(float((W.argmax(1) == own).mean()), 3)); np.savez(WORK + "real_%s_plan.npz" % run, S=S, own=own, W=W); json.dump({"setting": s, "C": C}, open(J(run, "plan"), "w")); print(len(C), "paragraphs from", len({c["article"] for c in C}), "articles; right bell loudest", round(float((S.argmax(1) == own).mean()), 3))
def load(run): z = np.load(WORK + "real_%s_plan.npz" % run); load.W = z["W"]; return json.load(open(J(run, "plan"))), z["S"], z["own"]
def store(run, j): return WORK + "patches_real_%s/%03d.pt" % (run, j)
def bank(run, budget=200):
    t = time.time(); D, S, own = load(run); s, C = D["setting"], D["C"]; living.reorder = quizzed if s.get("quiz") else shuffled; os.makedirs(os.path.dirname(store(run, 0)), exist_ok=True); fr = ear_split(dict(model=MODEL)); left = [j for j in range(len(C)) if not os.path.exists(store(run, j))]; loss = []
    while left and time.time() - t < budget:
        js, left = left[:8], left[8:]; one = [fr.fresh(1, SET["rank"], 5000 + j) for j in js]; patch = [(torch.cat([o[l][0] for o in one]), torch.cat([o[l][1] for o in one])) for l in range(len(one[0]))]
        patch, a, b = tune(fr, patch, [C[j] for j in js], s["steps"], s["lr"]); loss.append([float(a.mean()), float(b.mean())])
        for i, j in enumerate(js): torch.save([(x[i].half().cpu().clone(), y[i].half().cpu().clone()) for x, y in patch], store(run, j) + ".tmp"); os.replace(store(run, j) + ".tmp", store(run, j))
    print("loss at the first and last step", np.mean(loss, 0).round(3) if loss else "", "all read" if not left else "%d paragraphs left" % len(left), round(time.time() - t), "s"); return not left
def fetch(run, js, dev): P = {j: torch.load(store(run, j)) for j in set(js)}; return [(torch.stack([P[j][l][0] for j in js]).float().to(dev), torch.stack([P[j][l][1] for j in js]).float().to(dev)) for l in range(len(P[js[0]]))]
@torch.no_grad()
def score(fr, prompts, answers, patch=None):
    """[exactly right, mean log-probability per token of the answer]"""
    x, m = fr.pad([p + a for p, a in zip(prompts, answers)]); fr.wake(patch); h = fr.above(fr.below(x)); fr.wake(None); out = []
    for i, (p, a) in enumerate(zip(prompts, answers)): l = Fn.log_softmax(fr.head(h[i, len(p) - 1:len(p) + len(a) - 1]).float(), -1).cpu(); y = torch.tensor(a); out.append([int((l.argmax(-1) == y).all()), float(l[torch.arange(len(a)), y].mean())])
    return out
def words(fr, C, q, before=None): n = len(C); c, j = C[q % n], q // n; return fr.ids(("" if before is None else before + "\n") + "Question: " + c["ask"][j] + "\nAnswer:"), fr.ids(" " + c["answer"][j])
def sizes_of(M): return [m for m in (32, 64, 128, 256) if m <= M] or [M]
def ask(run, budget=200):
    t = time.time(); D, S, own = load(run); C = D["C"]; M = len(C); f = J(run, "answers"); got = json.load(open(f)) if os.path.exists(f) else {}; fr = ear_split(dict(model=MODEL)); need = []
    for q in range(2 * M):
        o = int(own[q]); ways = {"-1", str(o), "text", "textM", "textB", "both", "bothX", str(int(load.W[q].argmax()))} | {str(int(S[q, :m].argmax())) for m in sizes_of(M) if o < m}
        if o < 32: z = S[q, :32].copy(); z[o] = -9; ways.add(str(int(z.argmax())))                       # loudest stranger among the first 32: the worth of a wrong patch
        need += [(q, w) for w in sorted(ways) if "%d|%s" % (q, w) not in got]
    kind = lambda w: 0 if w == "-1" else 2 if w.startswith("text") else 3 if w.startswith("both") else 1; need.sort(key=lambda x: (kind(x[1]), len(C[x[0] % M]["text"]) if kind(x[1]) > 1 else 0)); i = 0
    while i < len(need) and time.time() - t < budget:
        k = kind(need[i][1]); b = [x for x in need[i:i + (32 if k > 1 else 64)] if kind(x[1]) == k]; i += len(b); ring = lambda q, w: int(own[q]) if w == "text" else int(S[q].argmax()) if w == "textM" else int(load.W[q].argmax()) if w in ("textB", "both", "bothX") else int(w)      # whose text stands in front
        P = [words(fr, C, q, C[ring(q, w)]["text"] if k > 1 else None) for q, w in b]; r = score(fr, [p for p, _ in P], [a for _, a in P], fetch(run, [(ring(q, w) + (M // 2 if w == "bothX" else 0)) % M for q, w in b], fr.dev) if k in (1, 3) else None)
        for (q, w), v in zip(b, r): got["%d|%s" % (q, w)] = v
    json.dump(got, open(f, "w")); print(len(got), "answers", "all given" if i >= len(need) else "%d still to give" % (len(need) - i), round(time.time() - t), "s"); return i >= len(need)
def one(run, budget=200):
    """for comparison: a single patch of 16 times the size reads all paragraphs in turn, three learning rates side by side"""
    t = time.time(); D, S, own = load(run); s, C = D["setting"], D["C"]; f = WORK + "real_%s_one64.pt" % run; g = J(run, "one"); K = len(ones.SC); fr = ear_split(dict(model=MODEL)); n = s["steps"]
    if os.path.exists(g): return True
    if os.path.exists(f): z = torch.load(f, weights_only=False); patch, k = [(a.to(fr.dev), b.to(fr.dev)) for a, b in z["patch"]], z["next"]
    else: patch, k = [(a.repeat(K, 1, 1), b.repeat(K, 1, 1)) for a, b in fr.fresh(1, 64, 999)], 0
    while k < len(C) and time.time() - t < budget:
        d = random.Random(zlib.crc32(C[k]["text"].encode())); patch, l = ones.steps(fr, patch, [[shuffled(C[k], d)] for _ in range(n)], [s["lr"] * min(1, (i + 1) / 3) * (1 - .7 * i / n) for i in range(n)]); k += 1
    torch.save({"patch": [(a.cpu(), b.cpu()) for a, b in patch], "next": k}, f)
    if k < len(C): print(k, "of", len(C), "paragraphs read", round(time.time() - t), "s"); return False
    out = []
    for i in range(0, 2 * len(C), 32): P = [words(fr, C, q) for q in range(i, min(i + 32, 2 * len(C)))]; out.append(np.array(score(fr, [p for p, _ in P] * K, [a for _, a in P] * K, patch)).reshape(K, -1, 2))
    json.dump({"learning rate %g" % (s["lr"] * c): v.tolist() for c, v in zip(ones.SC, np.concatenate(out, 1))}, open(g, "w")); print("single patch done", round(time.time() - t), "s"); return True
def result(run, K=32):
    D, S, own = load(run); C = D["C"]; M = len(C); K = min(K, M); got = json.load(open(J(run, "answers"))); v = lambda q, w: np.array(got["%d|%s" % (q, w)]); Q = np.arange(2 * M); base = np.array([v(q, "-1") for q in Q]); right_ = np.array([v(q, int(own[q])) for q in Q]); w = lambda x, q: np.stack([x[:, 0], x[:, 1] - base[q, 1]], 1)
    out = {"run": run, "setting": D["setting"], "paragraphs": M, "articles": len({c["article"] for c in C}), "questions": 2 * M, "nobody": base.mean(0).tolist(), "sizes": {}}
    q0 = np.where(own < min(K, M))[0]; T = [S[np.ix_(q0[own[q0] < K][j * K:(j + 1) * K], range(K))] for j in (0, 1)]                 # two squares: first and second question of each of the first 32
    a = w(right_[q0], q0).mean(0); st = []
    for q in q0: z = S[q, :K].copy(); z[own[q]] = -9; st.append(v(q, int(z.argmax())))
    b = w(np.array(st), q0).mean(0); out["worth of the right patch, first 32"], out["worth of the loudest wrong patch, first 32"] = a.tolist(), b.tolist()
    for m in sizes_of(M):
        q = np.where(own < m)[0]; ring = S[q, :m].argmax(1); hit = ring == own[q]; x = w(np.array([v(i, int(j)) for i, j in zip(q, ring)]), q); P = float(np.mean([second(t_, [m], 1.5, .1)[0] for t_ in T]))
        out["sizes"][m] = {"right bell": float(hit.mean()), "right bell forecast": P, "[exact, nats saved per token]": x.mean(0).tolist(), "forecast": (P * a + (1 - P) * b).tolist(), "when a wrong one woke": x[~hit].mean(0).tolist() if (~hit).any() else None}
    al = Q; se = lambda x: [float(((x[:M] + x[M:]) / 2)[:, i].std(ddof=1) / M ** .5) for i in (0, 1)]; G = lambda x: {"[exact, nats saved per token]": x.mean(0).tolist(), "standard error over paragraphs": se(x)}; bm = load.W.argmax(1); out["keyword search right"] = float((bm == own).mean())
    ways = {"right patch by hand": w(right_, al), "right text in front": w(np.array([v(q, "text") for q in Q]), al), "loudest bell's text in front": w(np.array([v(q, "textM") for q in Q]), al), "keyword search wakes the patch": w(np.array([v(q, int(bm[q])) for q in Q]), al), "keyword search puts its text in front": w(np.array([v(q, "textB") for q in Q]), al), "both, its text in front and its patch awake": w(np.array([v(q, "both") for q in Q]), al), "its text in front and a stranger's patch awake": w(np.array([v(q, "bothX") for q in Q]), al), "loudest bell wakes the patch": w(np.array([v(q, int(S[q].argmax())) for q in Q]), al)}
    for a_, x in ways.items(): out[a_] = G(x)
    out["both minus the text alone"] = G(ways["both, its text in front and its patch awake"] - ways["keyword search puts its text in front"]); out["both minus the text with a stranger's patch"] = G(ways["both, its text in front and its patch awake"] - ways["its text in front and a stranger's patch awake"])
    if os.path.exists(J(run, "one")): out["one patch, 16 times the size, in turn"] = {k: w(np.array(x), al).mean(0).tolist() for k, x in json.load(open(J(run, "one"))).items()}
    json.dump(out, open(J(run, "result"), "w"), indent=1); print(json.dumps(out)); return out
def everything(run, seconds):
    t = time.time(); left = lambda: seconds - (time.time() - t)
    if not os.path.exists(J(run, "plan")): plan(run)
    for step in (bank, ask):
        if left() < 5 or not step(run, left()): print("not finished, call again"); return
    result(run); print("nothing left to do", round(time.time() - t), "s")
TRY = ("try_16_0.01", "try_16_0.01_quiz", "try_32_0.01_quiz", "try_32_0.005_quiz")
def night(seconds):
    """practice, choice, exam; every piece is a file, so it can be called again"""
    t = time.time(); left = lambda: seconds - (time.time() - t)
    if not os.path.exists(WORK + "real_choice.json"):
        for r in TRY:
            if not os.path.exists(J(r, "result")): everything(r, left())
            if not os.path.exists(J(r, "result")): return print("practice not finished, call again")
        R = {r: json.load(open(J(r, "result"))) for r in TRY}; best = max(TRY, key=lambda r: R[r]["right patch by hand"]["[exact, nats saved per token]"][1]); s = setting(best); json.dump(R, open(WORK + "real_practice.json", "w"), indent=1)
        print("chosen:", best); json.dump({k: s[k] for k in ("steps", "lr", "quiz")}, open(WORK + "real_choice.json", "w"))
    everything("exam", left())
if __name__ == "__main__":
    what, run = sys.argv[1], sys.argv[2]; SET.update(EARS[MODEL]); sec = float(sys.argv[3]) if len(sys.argv) > 3 else 200
    if what == "night": SET.update(EARS[MODEL]); night(float(run))
    elif what == "all": everything(run, sec)
    elif {"plan": lambda: plan(run), "bank": lambda: bank(run, sec), "ask": lambda: ask(run, sec), "one": lambda: one(run, sec), "result": lambda: result(run)}[what]() is True: print("nothing left")
