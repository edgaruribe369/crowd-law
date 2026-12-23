"""practice: do words and neurons hear different things?  Small bells (fine.py) and keyword search (rivals.py) added up, on practice places only"""
import sys
from rivals import *
from fine import together
def pair(run):
    D, z, nam, w, born = plan(run); Q, T = D["Q"], D["T"]; docs = [words(" ".join(t["text"] for t in T if t["patch"] == p)) for p in range(len(born))]; Y, D_ = bm25(docs, [words(q["ask"]) for q in Q]); W = (Y @ D_).toarray()
    f = np.load(WORK + "fine_%s_5_open.npz" % run); N = together(f["best"].astype(np.float32), f["n"]); return z["S"], N, W, nam, w, born
if __name__ == "__main__":
    run = sys.argv[1] if len(sys.argv) > 1 else "practice128"; assert run.startswith("practice")
    S, N, W, nam, w, born = pair(run); hit = lambda s: two((born[s.argmax(1)] == w).astype(float), nam); show = lambda n, s: print("%-34s with %.3f  without %.3f" % (n, *hit(s).values()))
    show("big bells", S); show("small bells, all", N); show("keywords", W); top = np.argsort(-S, 1)[:, :16]; m = np.zeros_like(S, bool); np.put_along_axis(m, top, True, 1); show("small bells under 16", np.where(m, N, -1))
    print("spread of small bells %.4f, of keywords %.3f, of big bells %.4f" % (N.std(), W.std(), S.std()))
    for l in (.125, .25, .5, 1, 2, 4): show("small + %g x keywords" % l, N / N.std() + l * W / W.std())
    for l in (.25, .5, 1, 2): show("big + %g x keywords" % l, S / S.std() + l * W / W.std())
    for l in (.5, 1, 2):
        for g in (.25, .5, 1): show("small + %g kw + %g big" % (l, g), N / N.std() + l * W / W.std() + g * S / S.std())
    a, b = born[N.argmax(1)] == w, born[W.argmax(1)] == w; F = lambda x: float(x[~nam].mean()); keep("small bells and keywords, " + run, {"without a name": {"both right": F(a & b), "only small bells": F(a & ~b), "only keywords": F(~a & b), "neither": F(~a & ~b)}, "right places, sum of the two scores": {str(l): hit(N / N.std() + l * W / W.std()) for l in (.125, .25, .5, 1, 2, 4)}, "small bells alone": hit(N), "keywords alone": hit(W)})
    print("without a name: both right %.3f, only small bells %.3f, only keywords %.3f, neither %.3f" % tuple(float((x & y)[~nam].mean()) for x, y in ((a, b), (a, ~b), (~a, b), (~a, ~b))))
