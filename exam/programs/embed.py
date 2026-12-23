"""Part F: reads the paragraphs, questions, tools and requests with small public embedding models.
   embed.py MODEL SECONDS      MODEL: minilm | bge | e5       (repeat until "nothing left")      UNDER_DEVICE=mps uses the graphics chip"""
import sys, os, json, time, csv, random
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np, torch
torch.set_num_threads(2)
HERE = os.path.dirname(os.path.abspath(__file__)); WORK = HERE + "/work/"; DEV = os.environ.get("UNDER_DEVICE", "cpu")
CARD = {"minilm": ("mean", "", ""), "bge": ("first", "Represent this sentence for searching relevant passages: ", ""), "e5": ("mean", "query: ", "passage: ")}          # pooling, words before a question, words before a text (from the model cards)
def texts():
    """dictionary of lists of texts; the order of squad paragraphs is that of part A (exam articles only)"""
    rows = json.load(open([WORK + f for f in os.listdir(WORK) if f.startswith("squad_93efa")][0])); d = json.load(open(HERE + "/data/squad_train.json"))["data"]; R = [r for r in rows if r[0] % 4 != 0]
    from transformers import AutoTokenizer
    import models
    tok = AutoTokenizer.from_pretrained(models.path("smol135")); whole = [d[r[0]]["paragraphs"][r[1]] for r in R]
    m = list(csv.reader(open(HERE + "/data/metatool_all_clean_data.csv")))[1:]; des = json.load(open(HERE + "/data/metatool_plugin_des.json")); tools = sorted({x[1] for x in m}); g = random.Random(1222); ask, own = [], []
    for j, t in enumerate(tools): q = [x[0] for x in m if x[1] == t]; g.shuffle(q); ask += q[:20]; own += [j] * len(q[:20])
    return {"whole": [p["context"] for p in whole], "piece": tok.batch_decode([r[2] for r in R]), "question": [p["qas"][0]["question"].strip() for p in whole], "tool": [des[t] for t in tools], "request": ask}, own
def main(name, seconds):
    t0 = time.time(); from transformers import AutoTokenizer, AutoModel
    p = WORK + "hub/" + name; tok = AutoTokenizer.from_pretrained(p); m = AutoModel.from_pretrained(p, dtype=torch.float32).eval().to(DEV); pool, bq, bt = CARD[name]; T, own = texts(); json.dump(own, open(WORK + "embed_own.json", "w")); left = 0; n = 0; t1 = time.time(); print("ready", round(t1 - t0), "s", flush=True)
    for k in ("question", "piece", "tool", "request", "whole"):
        x = [(bq if k in ("question", "request") else bt) + s for s in T[k]]; ids = tok(x, truncation=True, max_length=256)["input_ids"]; o = np.argsort([len(i) for i in ids], kind="stable")
        for s in range(0, len(o), 1024):
            f = WORK + "embed_%s_%s_%05d.npz" % (name, k, s)
            if os.path.exists(f): continue
            if time.time() - t0 > seconds: left += 1; continue
            out = []
            for i in range(s, min(s + 1024, len(o)), 32):
                b = [ids[j] for j in o[i:min(i + 32, s + 1024)]]; L = max(map(len, b)); a = torch.tensor([y + [0] * (L - len(y)) for y in b]); w = torch.tensor([[1] * len(y) + [0] * (L - len(y)) for y in b]); n += int(w.sum())
                with torch.no_grad(): h = m(input_ids=a.to(DEV), attention_mask=w.to(DEV)).last_hidden_state.float().cpu()
                e = h[:, 0] if pool == "first" else (h * w[..., None]).sum(1) / w.sum(1, keepdim=True); out.append(torch.nn.functional.normalize(e, dim=1).numpy())
            np.savez(f, e=np.concatenate(out).astype(np.float32), at=o[s:s + 1024]); print(k, s, round(n / (time.time() - t1)), "tokens per second", flush=True)
    print("end", round(time.time() - t0), "s,", "nothing left" if not left else "%d pieces left" % left)
if __name__ == "__main__": main(sys.argv[1], float(sys.argv[2]))
