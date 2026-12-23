"""Reads all texts of a set of made-up worlds with the frozen model once and keeps the mean states of five layers.
usage: wstates.py MODEL SEED KINDS PER_KIND TAG"""
import sys
from bank import *
DEV = os.environ.get("UNDER_DEVICE", "cpu")
def text_set(seed, fam, per, visits=4, asks=4):
    """visits: passages and their openings; asks: questions with and without the name of the place"""
    W = worlds.make(seed, fam, per); g = random.Random(seed + 1); P, I, Q = [], [], []
    for w in W:
        for _ in range(visits):
            i = worlds.intro(w, g); I.append(i); P.append(i + " " + " ".join(worlds.facts(w, g)))
    for named in (0, 1):
        for w in W:
            for _ in range(asks): s = g.randrange(8); Q.append((named, w["id"], s, worlds.cue(w, g, bool(named)) + " " + worlds.SLOTS[s][0]))
    return W, P, I, Q
def read(name, texts, batch=32):
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(models.path(name)); L = models.layers(name); m = AutoModel.from_pretrained(models.path(name), dtype=torch.float32, num_hidden_layers=max(L) + 1).to(DEV).eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0; ids = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]; out = np.zeros((len(ids), len(L), m.config.hidden_size), np.float32); o = np.argsort([len(i) for i in ids]); n = 0
    with torch.no_grad():
        for i in range(0, len(o), batch):
            b = o[i:i + batch]; T = max(len(ids[k]) for k in b); x = torch.full((len(b), T), pad); mk = torch.zeros(len(b), T)
            for j, k in enumerate(b): x[j, :len(ids[k])] = torch.tensor(ids[k]); mk[j, 1:len(ids[k])] = 1
            x, mk = x.to(DEV), mk.to(DEV); h = m(input_ids=x, output_hidden_states=True, use_cache=False).hidden_states; n += int(mk.sum())
            for l, ll in enumerate(L): out[b, l] = ((h[ll] * mk[..., None]).sum(1) / mk.sum(1, keepdim=True)).cpu().numpy()
    return out, n, [len(i) for i in ids]
def main():
    name, seed, fam, per, tag = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; t = time.time(); W, P, I, Q = text_set(seed, fam, per)
    h, n, lens = read(name, P + I + [q[3] for q in Q]); a, b = len(P), len(P) + len(I)
    np.savez(WORK + "worlds_%s_%s.npz" % (name, tag), P=h[:a].reshape(len(W), 4, *h.shape[1:]), I=h[a:b].reshape(len(W), 4, *h.shape[1:]), Q=h[b:].reshape(2, len(W), 4, *h.shape[1:]), slot=np.array([q[2] for q in Q]).reshape(2, len(W), 4))
    print(len(W), "worlds", n, "tokens", round(time.time() - t), "s; mean length of a passage", np.mean(lens[:a]), "of an opening", np.mean(lens[a:b]), "of a question", np.mean(lens[b:]))
if __name__ == "__main__": main()
