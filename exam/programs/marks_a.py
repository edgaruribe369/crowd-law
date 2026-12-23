"""marks A1 to A6 from the result files, nothing by hand.  usage: marks_a.py MODEL ..."""
import json, sys, numpy as np
from lib import WORK
for name in sys.argv[1:]:
    d = json.load(open(WORK + "exam1_%s_exam.json" % name)); R = d["rows"]; M = R[0]["M"]; j = M.index(1024) if 1024 in M else len(M) - 1; last = len(M) - 1; print("==", name, "pool", R[0]["pool"], "largest crowd", M[last]); main = "pooled tail"
    bias = [r["K"]["64"][main]["mean"][j] - r["truth"][j] for r in R]; err = [r["K"]["64"][main]["mean abs error"][j] for r in R]; b4 = [r["K"]["64"][main]["mean"][last] - r["truth"][last] for r in R]
    print("A1 mean forecast minus truth at %d:" % M[j], np.round(bias, 3), "within 5 points:", sum(abs(b) <= .05 for b in bias), "of", len(R))
    print("A2 mean abs error:", np.round(err, 3), "at most 8 points:", sum(e <= .08 for e in err)); alt = {k: float(np.mean([r["K"]["64"][k]["mean abs error"][j] for r in R])) for k in R[0]["K"]["64"]}
    print("A3 average error:", {k: round(v, 3) for k, v in alt.items()}, "ratio to the fits", round(alt[main] / alt["logistic in ln M"], 2), round(alt[main] / alt["straight line in ln M"], 2)); print("A4 forecast minus truth at %d:" % M[last], np.round(b4, 3), "within 10 points:", sum(abs(b) <= .1 for b in b4))
    gap = [(r["truth"][i + 1] - r["truth"][i] * (r["truth"][i] / r["truth"][i - 1]) ** 2) for r in R for i in range(1, last)]; print("A5 truth minus floor for the next doubling: smallest %.3f largest %.3f" % (min(gap), max(gap)))
    for kind in ("text", "question"):
        s = {x["neurons"]: x for x in d["small"] if x["kind"] == kind}; full = s[d["width"]]["mapped"][j]; print("A6", kind, {k: round(x["mapped"][j] / full, 3) for k, x in s.items()}, "64 mapped %.3f, 64 random %.3f, all %.3f" % (s[64]["mapped"][j], s[64]["random"][j], full))
    print("half of the questions ring right up to", [r["half"] for r in R], "contexts; 90%% up to %s" % [r["ninety"] for r in R])
