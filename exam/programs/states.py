"""Reads texts with a frozen model and keeps running means of the hidden states (the "fingerprints").
usage: states.py MODEL SET [SECONDS]     SET: squad | clinc | metatool | worlds
Every piece of work ("shard") is one file in work/, so the program can be stopped and started again."""
import sys, os, json, time, csv, random
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np, torch
torch.set_num_threads(2)
from transformers import AutoTokenizer, AutoModelForCausalLM
import models
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = HERE + "/work/"
DEV = os.environ.get("UNDER_DEVICE", "cpu")
LIMIT = {"smol3": 4096}          # fewer paragraphs for slower models
LENS = [4, 8, 16, 32, 63]          # running means over the first 4, 8, ... tokens after the very first one

def load(name, top):
    p = models.path(name)
    tok = AutoTokenizer.from_pretrained(p)
    if os.environ.get("UNDER_HALF"):                                    # a big model: 16-bit weights, and only the layers that are needed are loaded
        from transformers import AutoConfig
        c = AutoConfig.from_pretrained(p); c.num_hidden_layers = top
        if getattr(c, "layer_types", None): c.layer_types = c.layer_types[:top]
        m = AutoModelForCausalLM.from_pretrained(p, config=c, dtype=torch.bfloat16, attn_implementation="sdpa")
    else: m = AutoModelForCausalLM.from_pretrained(p, dtype=torch.float32, attn_implementation="sdpa")
    m.eval(); core = m.model.to(DEV)
    core.layers = core.layers[:top]          # nothing above the highest listening place is needed
    return tok, core

@torch.no_grad()
def look(core, ids, mask, layers, lens):
    """ids [B,T]; returns [B, len(layers), len(lens), d]: means over tokens 1..L (token 0 is left out, its state is a giant)"""
    ids, mask = ids.to(DEV), mask.to(DEV); out = core(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False).hidden_states
    res = []
    for l in layers:
        h = out[l] if l < len(out) else out[-1]
        h = h[:, 1:]; w = mask[:, 1:].float()[..., None]
        c = (h * w).cumsum(1); n = w.cumsum(1)
        res.append(torch.stack([c[:, min(L, h.shape[1]) - 1] / n[:, min(L, h.shape[1]) - 1].clamp(min=1) for L in lens], 1))
    return torch.stack(res, 1).cpu()

def squad_list(tok):
    """paragraphs with at least 128 tokens, in a fixed random order: two looks of 64 tokens each, and two questions"""
    f = WORK + "squad_%s.json" % tok.name_or_path.strip("/").split("/")[-1][:12]
    if os.path.exists(f): return json.load(open(f))
    d = json.load(open(HERE + "/data/squad_train.json"))["data"]
    rows = []
    for ai, a in enumerate(d):
        for pi, p in enumerate(a["paragraphs"]):
            if len(p["context"]) < 560 or len(p["qas"]) < 2: continue
            rows.append((ai, pi, p["context"], [q["question"].strip() for q in p["qas"][:2]]))
    random.Random(1222).shuffle(rows)
    out = []
    for ai, pi, c, q in rows:
        t = tok(c, add_special_tokens=False)["input_ids"]
        if len(t) < 128: continue
        out.append([ai, pi, t[:64], t[64:128], [tok(x, add_special_tokens=False)["input_ids"] for x in q]])
        if len(out) >= 8192: break
    json.dump(out, open(f, "w")); return out

def pad(seqs, pid):
    T = max(map(len, seqs)); ids = torch.full((len(seqs), T), pid); m = torch.zeros(len(seqs), T, dtype=torch.long)
    for i, s in enumerate(seqs): ids[i, :len(s)] = torch.tensor(s); m[i, :len(s)] = 1
    return ids, m

def main():
    name, what = sys.argv[1], sys.argv[2]; budget = float(sys.argv[3]) if len(sys.argv) > 3 else 270
    t0 = time.time(); layers = models.layers(name)
    tok, core = load(name, max(layers) + 1); print("loaded", round(time.time() - t0, 1), "s", flush=True)
    pid = tok.pad_token_id if tok.pad_token_id is not None else 0
    if what == "squad":
        rows = squad_list(tok); S = 128; ntok = 0; t1 = time.time()
        print(len(rows), "paragraphs", flush=True)
        for s in range(0, min(len(rows), LIMIT.get(name, 8192)), S):
            f = WORK + "squad_%s_%05d.npz" % (name, s)
            if os.path.exists(f): continue
            if time.time() - t0 > budget: break
            part = rows[s:s + S]
            A = torch.tensor([r[2] for r in part]); B = torch.tensor([r[3] for r in part]); one = torch.ones_like(A)
            a = torch.cat([look(core, A[i:i + 32], one[i:i + 32], layers, LENS) for i in range(0, len(part), 32)])
            b = torch.cat([look(core, B[i:i + 32], one[i:i + 32], layers, LENS) for i in range(0, len(part), 32)])
            q = []
            for j in range(2):
                qs = [r[4][j] for r in part]; order = np.argsort([len(x) for x in qs]); buf = [None] * len(qs)
                for i in range(0, len(qs), 32):
                    idx = order[i:i + 32]; ids, m = pad([qs[k] for k in idx], pid); ids, m = ids.to(DEV), m.to(DEV)
                    # mean over the whole question
                    hs = core(input_ids=ids, attention_mask=m, output_hidden_states=True, use_cache=False).hidden_states
                    w = m.float()[..., None].clone(); w[:, 0] = 0
                    r = torch.stack([(hs[l] * w).sum(1) / w.sum(1).clamp(min=1) for l in layers], 1).detach().cpu()
                    for k, v in zip(idx, r): buf[k] = v
                q.append(torch.stack(buf))
            np.savez(f, a=a.numpy().astype(np.float16) if a.abs().max() < 6e4 else a.numpy(), b=b.numpy().astype(np.float16) if b.abs().max() < 6e4 else b.numpy(),
                     q=torch.stack(q, 1).numpy().astype(np.float32), art=np.array([r[0] for r in part]), par=np.array([r[1] for r in part]))
            ntok += 2 * A.numel() + sum(len(x) for r in part for x in r[4])
            print(s, round(ntok / (time.time() - t1)), "tokens per second", flush=True)
    else:
        if what == "clinc":
            d = json.load(open(HERE + "/data/clinc_full.json")); texts = []; lab = []; part = []
            for k in ("train", "val", "test", "oos_train", "oos_val", "oos_test"):
                for x, y in d[k]: texts.append(x); lab.append(y); part.append(k)
        elif what == "metatool":
            r = list(csv.reader(open(HERE + "/data/metatool_all_clean_data.csv")))[1:]
            des = json.load(open(HERE + "/data/metatool_big_tool_des.json")); des2 = json.load(open(HERE + "/data/metatool_plugin_des.json"))
            texts = [x[0] for x in r]; lab = [x[1] for x in r]; part = ["query"] * len(r)
            for z in (des, des2):
                for k, v in z.items(): texts.append(v); lab.append(k); part.append("description")
        else: raise SystemExit("unknown set")
        ids = [tok(x, add_special_tokens=False)["input_ids"][:64] for x in texts]
        order = np.argsort([len(x) for x in ids], kind="stable"); S = 1024
        np.savez(WORK + "%s_%s_index.npz" % (what, name), lab=np.array(lab), part=np.array(part), order=order, length=np.array([len(x) for x in ids]))
        for s in range(0, len(ids), S):
            f = WORK + "%s_%s_%05d.npz" % (what, name, s)
            if os.path.exists(f): continue
            if time.time() - t0 > budget: break
            o = order[s:s + S]; res = []
            for i in range(0, len(o), 64):
                x, m = pad([ids[k] if len(ids[k]) > 1 else ids[k] * 2 for k in o[i:i + 64]], pid); x, m = x.to(DEV), m.to(DEV)
                with torch.no_grad(): hs = core(input_ids=x, attention_mask=m, output_hidden_states=True, use_cache=False).hidden_states
                w = m.float()[..., None].clone(); w[:, 0] = 0
                res.append(torch.stack([(hs[l] * w).sum(1) / w.sum(1).clamp(min=1) for l in layers], 1).cpu())
            np.savez(f, h=torch.cat(res).numpy().astype(np.float32)); print(s, round(time.time() - t0), "s", flush=True)
    left = [1 for s in range(0, min(len(rows), LIMIT.get(name, 8192)) if what == "squad" else len(ids), S) if not os.path.exists(WORK + "%s_%s_%05d.npz" % (what, name, s))]
    print("end", round(time.time() - t0), "s", "nothing left" if not left else "%d pieces left" % len(left))
main()
