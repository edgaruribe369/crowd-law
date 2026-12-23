"""The living bank: one frozen model, many tiny patches above the listening place, one doorbell per patch.
Parts:  Frozen  = the untouched model, split at the listening layer (below: ears; above: where patches live)
        Patches = W low-rank patches trained side by side, each on its own texts only
Everything runs on the processor (device cpu) or, for the big run, on the graphics chip (device mps)."""
import os, sys, json, time, random
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")
import numpy as np, torch, torch.nn.functional as Fn
torch.set_num_threads(2)
import models, worlds
HERE = os.path.dirname(os.path.abspath(__file__)); WORK = HERE + "/work/"

class Slot(torch.nn.Module):
    """wraps one linear layer; without a patch it returns exactly what the layer returns"""
    def __init__(s, base): super().__init__(); s.base = base; s.A = None; s.B = None
    def forward(s, x):
        y = s.base(x)
        if s.A is None: return y
        W = s.A.shape[0]; z = x.reshape(W, -1, x.shape[-1])
        return y + torch.bmm(torch.bmm(z, s.A), s.B).reshape(y.shape).to(y.dtype)

class Frozen:
    def __init__(s, name, ear, device="cpu", top=None):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        p = models.path(name); s.tok = AutoTokenizer.from_pretrained(p); s.name = name; s.ear = ear; s.dev = device
        m = AutoModelForCausalLM.from_pretrained(p, dtype=torch.float32, attn_implementation="sdpa").to(device).eval()
        for q in m.parameters(): q.requires_grad_(False)
        s.m = m; s.core = m.model; s.L = len(s.core.layers); s.d = m.config.hidden_size; s.slots = []
        for l in range(ear, s.L):
            mlp = s.core.layers[l].mlp
            for n in ("up_proj", "down_proj"):
                w = Slot(getattr(mlp, n)); setattr(mlp, n, w); s.slots.append(w)
        s.shapes = [(w.base.in_features, w.base.out_features) for w in s.slots]
        s.pid = s.tok.pad_token_id if s.tok.pad_token_id is not None else 0
    def ids(s, t): return s.tok(t, add_special_tokens=False)["input_ids"]
    def pad(s, seqs):
        T = max(map(len, seqs)); x = torch.full((len(seqs), T), s.pid); m = torch.zeros(len(seqs), T, dtype=torch.long)
        for i, q in enumerate(seqs): x[i, :len(q)] = torch.tensor(q); m[i, :len(q)] = 1
        return x.to(s.dev), m.to(s.dev)
    def pos(s, h): return s.core.rotary_emb(h, torch.arange(h.shape[1], device=h.device)[None])
    @torch.no_grad()
    def below(s, x):
        h = s.core.embed_tokens(x); pe = s.pos(h)
        for l in range(s.ear): h = s.run(l, h, pe)
        return h
    def run(s, l, h, pe):
        o = s.core.layers[l](h, attention_mask=None, position_embeddings=pe); return o[0] if isinstance(o, tuple) else o
    def above(s, h):
        pe = s.pos(h)
        for l in range(s.ear, s.L): h = s.run(l, h, pe)
        return s.core.norm(h)
    def head(s, h): return s.m.lm_head(h)
    def wake(s, patch):
        for w, ab in zip(s.slots, patch if patch is not None else [(None, None)] * len(s.slots)): w.A, w.B = ab
    def fresh(s, W, r, seed):
        g = torch.Generator().manual_seed(seed); out = []
        for i, o in s.shapes: out.append((torch.randn(W, i, r, generator=g).to(s.dev) / i ** .5, torch.zeros(W, r, o, device=s.dev)))
        return out

def bell_state(h, mask):
    """mean over the tokens, without the very first one"""
    w = mask.float()[..., None].clone(); w[:, 0] = 0
    return (h * w).sum(1) / w.sum(1).clamp(min=1)

def train(fr, patch, texts, steps, lr, batch, seed, log=None):
    """texts[w] = list of token lists of world w. Every patch sees only its own world. Loss on every token after the first eight."""
    W = len(texts); g = random.Random(seed); par = [t.requires_grad_(True) for ab in patch for t in ab]
    opt = torch.optim.Adam(par, lr=lr, betas=(.9, .99)); fr.wake(patch); cache = {}; last = 0
    for st in range(steps):
        for o in opt.param_groups: o["lr"] = lr * min(1, (st + 1) / 5) * (1 - .9 * st / steps)
        pick = [(w, g.randrange(len(texts[w]))) for w in range(W) for _ in range(batch)]
        x, m = fr.pad([texts[w][j] for w, j in pick])
        need = [i for i, k in enumerate(pick) if k not in cache]
        if need:
            h = fr.below(x[need])
            for i, v in zip(need, h): cache[pick[i]] = v[:len(texts[pick[i][0]][pick[i][1]])]
        h = torch.zeros(*x.shape, fr.d, device=fr.dev)
        for i, k in enumerate(pick): h[i, :len(cache[k])] = cache[k]
        lo = fr.head(fr.above(h)[:, 7:-1]); ce = Fn.cross_entropy(lo.reshape(-1, lo.shape[-1]).float(), x[:, 8:].reshape(-1), reduction="none").reshape(x[:, 8:].shape); mk = m[:, 8:].float()
        loss = ((ce * mk).sum(1) / mk.sum(1)).reshape(W, batch).mean(1).sum()           # one sum per world: patches don't influence each other
        opt.zero_grad(); loss.backward(); opt.step(); last = float(loss) / W
        if log and (st % 10 == 9 or st == 0): log("step %d loss %.3f" % (st + 1, last))
    fr.wake(None)
    return [(a.detach(), b.detach()) for a, b in patch], last

@torch.no_grad()
def right(fr, prompts, answers, patch=None, W=1):
    """Is every token of the answer the model's first choice (the same as: greedy writing gives the answer)?  Order of rows: W blocks of equal size."""
    x, m = fr.pad([p + a for p, a in zip(prompts, answers)]); fr.wake(patch); h = fr.above(fr.below(x)); fr.wake(None); ok = []
    for i, (p, a) in enumerate(zip(prompts, answers)): ok.append(bool((fr.head(h[i, len(p) - 1:len(p) + len(a) - 1]).argmax(-1).cpu() == torch.tensor(a)).all()))
    return ok
