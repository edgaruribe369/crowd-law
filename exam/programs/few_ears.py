"""extra, no mark: the living bank with only a few mapped neurons as doorbell.  usage: few_ears.py RUN
The neurons are ranked on the practice places: on which of them do an opening and a question about the same place agree?"""
import sys, json
from living import *
def main(run):
    D, z = load(run); model = D["R"]["model"]; SET.update(EARS[model]); m, th = the_map(model); li = models.layers(model).index(SET["ear"]); p = np.load(WORK + "worlds_%s_practice.npz" % model)
    I = (p["I"][:, :, li].mean(1) - m["open"][0]) / m["open"][1]; Q = (p["Q"][:, :, :, li].mean((0, 2)) - m["ask"][0]) / m["ask"][1]                       # one opening bell and one mean question per practice place
    r = ((I - I.mean(0)) * (Q - Q.mean(0))).mean(0) / (I.std(0) * Q.std(0)); order = np.argsort(-r); g = np.random.default_rng(6); d = len(r); born = np.array(D["born"]); qw = np.array([q["world"] for q in D["Q"]]); nam = np.array([q["named"] for q in D["Q"]]); out = {"neurons": d, "with name": {}, "without name": {}}
    hit = lambda k: born[(nm(z["y"][:, k]) @ nm(z["askbell"][:, k]).T).argmax(1)] == qw
    for n in (16, 32, 64, 128, 256, d):
        a = hit(order[:n]); b = np.mean([hit(g.choice(d, n, replace=False)) for _ in range(5)], 0) if n < d else a
        for v, w in ((1, "with name"), (0, "without name")): out[w][n] = {"mapped": float(a[nam == v].mean()), "random": float(b[nam == v].mean())}
        print(n, {w: {k: round(x, 3) for k, x in out[w][n].items()} for w in ("with name", "without name")})
    json.dump(out, open(WORK + "living_%s_few.json" % run, "w"), indent=1)
if __name__ == "__main__": main(sys.argv[1])
