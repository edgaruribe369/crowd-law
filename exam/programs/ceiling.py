"""How well could a perfect listener do?  It knows how the places are made, remembers which pieces of scenery stood in the openings it has heard,
and gets a question.  It names the most probable place.  No model is involved.      ceiling.py SEED"""
import sys, math, json, numpy as np
import worlds
from living import make_texts
no = lambda s: s.lower().replace(" an ", " a ")
def main(seed, kinds=32, per=4, visits=3):
    W, T, Q = make_texts(dict(seed=seed, kinds=kinds, per=per, visits=visits)); C = math.comb; odd = {no(" " + x) for x in worlds.ODD}
    pool = {k: [no(" " + x) for x in worlds.KINDS[k].split("|")] for k in {w["kind"] for w in W}}
    every = sorted({x for v in pool.values() for x in v} | odd, key=len, reverse=True)
    def scenery(text, may):                                                  # which pieces of scenery stand in this text?
        s = no(" " + text); out = set()
        for x in may:
            if x in s: out.add(x); s = s.replace(x, " #")
        return out
    feats = [{no(" " + f) for f in w["features"]} for w in W]; heard = [set() for _ in W]
    for t in T: heard[t["world"]] |= scenery(t["open"], sorted(feats[t["world"]], key=len, reverse=True))
    res = {}
    for named in (0,):
        sib, full, allk, nf, know = [], [], [], [], []
        for q in Q:
            if q["named"] != named: continue
            w = q["world"]; F = scenery(q["ask"], sorted(feats[w], key=len, reverse=True)); nf.append(len(F)); know.append(len(F & heard[w]) / max(1, len(F)))
            def like(v, memory):
                K = memory[v]; p = pool[W[v]["kind"]]; n, o = len(p), len(odd); Kk, Ko = {x for x in K if x in p}, {x for x in K if x not in p}; a, b = len(Kk), len(Ko)
                new = F - K; c = sum(x in p for x in new); d = len(new) - c
                if any(x not in p and x not in odd for x in new) or c > 4 - a or d > 2 - b: return 0.
                return C(n - a - c, 4 - a - c) / C(n - a, 4 - a) * C(o - b - d, 2 - b - d) / C(o - b, 2 - b)
            family = [v for v in range(len(W)) if W[v]["kind"] == W[w]["kind"]]
            for out, group, memory in ((sib, family, heard), (full, family, feats), (allk, range(len(W)), heard)):
                L = np.array([like(v, memory) for v in group]); best = L.max(); top = [v for v, x in zip(group, L) if x > best * (1 - 1e-9)]; out.append((w in top) / len(top))
        res = {"questions without a name": len(sib), "pieces of scenery in a question": float(np.mean(nf)), "of these heard before": float(np.mean(know)), "perfect listener among 4 siblings": float(np.mean(sib)), "perfect listener among all": float(np.mean(allk)), "knows every piece of every place, among 4 siblings": float(np.mean(full))}
    print("seed", seed, json.dumps(res, indent=1)); return res
if __name__ == "__main__": main(int(sys.argv[1]))
