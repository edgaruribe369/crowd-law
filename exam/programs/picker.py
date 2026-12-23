"""An assistant reads a list of tools and names one. What does a longer list cost, and is the loss mere crowding?

For every question the right tool gets 1, 2, 4, ... 64 random rivals (nested lists, new order each time).
  flat        the assistant sees M tools and picks one of these M
  shown65     the assistant always sees all 65 tools, but only the first M of them may be picked: same text, fewer rivals
  tournament  65 tools in 8 groups, then the group winners among themselves
  blank65     9 tools and 56 empty entries, each about as long as the real one that stands there in "flat 65"; only the 9 may be picked
  none        (second pass, OUT.txt.none) the same lists of 2, 5, 17 and 65 tools, but the assistant may also answer "none".  The right tool is always there.
              Whoever judges one tool at a time can't say "none" more often when tools are added.
The answer is written token by token; only tokens that lead to a name that may be picked are allowed.

  picker.py mlx   MODEL_FOLDER OUT.txt SECONDS [QUESTIONS]     graphics chip
  picker.py torch MODEL_FOLDER OUT.txt SECONDS [QUESTIONS]     processor (slow, for small tests)
Can be stopped and started again: finished questions are kept."""
import sys, os, json, csv, time, random
HERE = os.path.dirname(os.path.abspath(__file__)); SIZES = [2, 3, 5, 9, 17, 33, 65]

def questions(n):
    r = list(csv.reader(open(HERE + "/data/metatool_all_clean_data.csv")))[1:]
    D = {**json.load(open(HERE + "/data/metatool_plugin_des.json")), **json.load(open(HERE + "/data/metatool_big_tool_des.json"))}
    g = random.Random(1222); by = {}
    for q, t in r: by.setdefault(t, []).append(q.strip())
    out = []; tools = sorted(by)
    while len(out) < n:                      # every tool equally often, so that no favorite tool carries the result
        g.shuffle(tools)
        for t in tools:
            o = [x for x in sorted(by) if x != t]; g.shuffle(o); out.append((t, g.choice(by[t]), o[:64], g.randrange(10 ** 6)))
    return out[:n], D

class Chip:
    def __init__(s, path):
        import mlx.core as mx; from mlx_lm import load; from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
        s.mx, s.new, s.cut = mx, make_prompt_cache, trim_prompt_cache; s.model, s.tok = load(path)
    def read(s, ids):
        s.cache = s.new(s.model)
        for i in range(0, len(ids), 2048): lo = s.model(s.mx.array(ids[i:i + 2048])[None], cache=s.cache)[0, -1]; s.mx.eval(lo)
        return lo
    def step(s, t): lo = s.model(s.mx.array([[t]]), cache=s.cache)[0, -1]; s.mx.eval(lo); return lo
    def back(s, n):
        if n: assert s.cut(s.cache, n) == n
    def values(s, lo, ids): return lo.astype(s.mx.float32)[s.mx.array(ids)].tolist()

class Processor:
    def __init__(s, path):
        os.environ.setdefault("OMP_NUM_THREADS", "2")
        import torch; from transformers import AutoTokenizer, AutoModelForCausalLM
        torch.set_num_threads(2); s.t = torch; s.tok = AutoTokenizer.from_pretrained(path); s.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    def read(s, ids):
        with s.t.no_grad(): o = s.model(input_ids=s.t.tensor([ids]), use_cache=True, logits_to_keep=1)
        s.cache = o.past_key_values; return o.logits[0, -1]
    def step(s, t):
        with s.t.no_grad(): o = s.model(input_ids=s.t.tensor([[t]]), past_key_values=s.cache, use_cache=True)
        s.cache = o.past_key_values; return o.logits[0, -1]
    def back(s, n):
        if n: s.cache.crop(-n)
    def values(s, lo, ids): return lo[ids].tolist()

def main():
    kind, path, outf, budget = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]); want = int(sys.argv[5]) if len(sys.argv) > 5 else 400; t0 = time.time()
    path = os.path.expanduser(path); eng = (Chip if kind == "mlx" else Processor)(path); tok = eng.tok; Q, D = questions(want)
    done = {json.loads(l)["i"] for l in open(outf)} if os.path.exists(outf) else set()
    enc = lambda s: tok.encode(s, add_special_tokens=False); ntok = [0]; end = tok.eos_token_id; name_ids = {n: enc(n) + [end] for n in list(D) + ["none"]}
    def show(q, names, none=False):
        body = "You are an assistant with exactly these tools:\n" + "\n".join("- %s: %s" % (n, " ".join(D[n].split())) for n in names) + \
               "\n\nThe user says: \"%s\"\n\nWhich one of the tools fits best? Answer with the name of the tool only.%s" % (" ".join(q.split()), " If none of them fits, answer: none" if none else "")
        try: p = tok.apply_chat_template([{"role": "user", "content": body}], add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except TypeError: p = tok.apply_chat_template([{"role": "user", "content": body}], add_generation_prompt=True, tokenize=False)
        ids = enc(p); ntok[0] += len(ids); return eng.read(ids), len(ids)
    def choose(first, allowed):
        live, at, lo = list(allowed), 0, first
        while True:
            opts = sorted({name_ids[n][at] for n in live}); v = eng.values(lo, opts); b = opts[max(range(len(v)), key=v.__getitem__)]
            live = [n for n in live if name_ids[n][at] == b]
            if len(live) == 1 or b == end: break
            lo = eng.step(b); at += 1
        eng.back(at); return live[0]
    f = open(outf, "a"); n = 0
    for i, (t, q, others, seed) in enumerate(Q):
        if i in done: continue
        if time.time() - t0 > budget: break
        g = random.Random(seed); rec = {"i": i, "tool": t, "flat": {}, "shown65": {}, "tokens": {}}
        for M in SIZES:
            names = [t] + others[:M - 1]; g.shuffle(names); first, L = show(q, names); rec["flat"][str(M)] = choose(first, names); rec["tokens"][str(M)] = L
            if M == 65:
                for m in SIZES: rec["shown65"][str(m)] = choose(first, [x for x in names if x in set([t] + others[:m - 1])])
        nine = [t] + others[:8]; g3 = random.Random(seed + 1); fill = {}                              # the same length, but the added entries say nothing
        for j, x in enumerate(others[8:64]): b = "slot_%02d" % (j + 1); k = max(1, len(enc(x + ": " + " ".join(D[x].split()))) - len(enc(b + ": "))); D[b] = " ".join(["empty"] * k); fill[b] = x
        names = nine + list(fill); g3.shuffle(names); first, L = show(q, names); rec["blank65"] = {"9": choose(first, nine)}; rec["tokens"]["blank65"] = L
        names = [t] + others[:64]; g.shuffle(names); win = [choose(show(q, x)[0], x) for x in [names[j::8] for j in range(8)]]; g.shuffle(win)
        rec["group"] = t in win; rec["tournament"] = choose(show(q, win)[0], win)
        assert rec["shown65"]["65"] == rec["flat"]["65"]
        f.write(json.dumps(rec) + "\n"); f.flush(); n += 1
        if n in (1, 5) or n % 20 == 0: print(n, "questions,", round(ntok[0] / (time.time() - t0)), "tokens per second,", round(time.time() - t0), "s", flush=True)
    f.close()
    if len(done) + n >= len(Q):                                               # second pass: the same lists with the way out "none"
        g2 = outf + ".none"; had = {json.loads(l)["i"] for l in open(g2)} if os.path.exists(g2) else set(); f = open(g2, "a"); k = 0
        for i, (t, q, others, seed) in enumerate(Q):
            if i in had: continue
            if time.time() - t0 > budget: break
            g = random.Random(seed); rec = {"i": i, "tool": t, "none": {}}
            for M in SIZES:
                names = [t] + others[:M - 1]; g.shuffle(names)                 # the same order as in the first pass
                if M in (2, 5, 17, 65): rec["none"][str(M)] = choose(show(q, names, True)[0], names + ["none"])
            f.write(json.dumps(rec) + "\n"); f.flush(); k += 1
        f.close(); Z = [json.loads(l) for l in open(g2)]; print(len(Z), "questions with a way out; says none:", {M: round(sum(r["none"][str(M)] == "none" for r in Z) / max(1, len(Z)), 3) for M in (2, 5, 17, 65)}, "; right:", {M: round(sum(r["none"][str(M)] == r["tool"] for r in Z) / max(1, len(Z)), 3) for M in (2, 5, 17, 65)})
        if len(Z) < len(Q): print("the second pass is not finished")
    R = [json.loads(l) for l in open(outf)]; k = max(1, len(R)); ok = lambda key: {M: round(sum(r[key][str(M)] == r["tool"] for r in R) / k, 3) for M in SIZES}
    print(len(R), "questions; flat", ok("flat"), "; shown65", ok("shown65"), "; tournament", round(sum(r["tournament"] == r["tool"] for r in R) / k, 3), "group", round(sum(r["group"] for r in R) / k, 3), "nothing left" if len(R) >= len(Q) else "")
main()
