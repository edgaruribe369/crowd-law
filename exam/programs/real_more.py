"""Adds to the result of real.py paired comparisons that its own result step doesn't write (mark G5 needs the first one).  Written 2026-12-22 22:35, before real.py had run; it only reads the answers that real.py keeps.
   real_more.py [RUN]      work/real_RUN_result.json + answers -> results/real_RUN_result.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); WORK = os.environ.get("UNDER_WORK", HERE + "/work") + "/"; OUT = os.environ.get("UNDER_OUT", HERE + "/results") + "/"
def main(run="exam"):
    z = np.load(WORK + "real_%s_plan.npz" % run); S, own, W = z["S"], z["own"], z["W"]; got = json.load(open(WORK + "real_%s_answers.json" % run)); M = S.shape[1]; Q = range(2 * M); bell, search = S.argmax(1), W.argmax(1)
    v = lambda w: np.array([got["%d|%s" % (q, w if isinstance(w, str) else int(w[q]))] for q in Q], float)                                    # [exact, mean log-probability per token] for every question
    G = lambda x: {"[exact, nats saved per token]": x.mean(0).tolist(), "standard error over paragraphs": [float(((x[:M] + x[M:]) / 2)[:, i].std(ddof=1) / M ** .5) for i in (0, 1)]}
    R = json.load(open(WORK + "real_%s_result.json" % run)); none = v("-1"); check = (v(bell) - none)[:, 1].mean() - R["loudest bell wakes the patch"]["[exact, nats saved per token]"][1]; assert abs(check) < 1e-9, check
    R["keyword search puts its text in front, minus its patch awake"] = G(v("textB") - v(search)); R["loudest bell's text in front, minus its patch awake"] = G(v("textM") - v(bell)); R["right text in front, minus the right patch by hand"] = G(v("text") - v(own))
    R["right patch by hand, minus nobody"] = G(v(own) - none); R["the right one by hand, share of questions whose answer becomes more probable"] = float((v(own)[:, 1] > none[:, 1]).mean())
    json.dump(R, open(OUT + "real_%s_result.json" % run, "w"), indent=1); [print(k, R[k]) for k in list(R)[-5:]]
if __name__ == "__main__": main(*sys.argv[1:2])
