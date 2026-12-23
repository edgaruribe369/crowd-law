"""after the fact, no mark: how shy should a bell be?  The life of the exam bank replayed with other thresholds (frozen states only).   usage: shy.py RUN"""
import json, sys, numpy as np
from lib import WORK, HERE
nm = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
def live(x, w, th):
    bell, born, count, right, wrong, again = [], [], [], 0, 0, 0
    for k in range(len(x)):
        loud = nm(np.stack(bell)) @ nm(x[k]) if bell else np.array([-1.]); j = int(loud.argmax())
        if loud[j] > th: right += born[j] == w[k]; wrong += born[j] != w[k]
        else: again += w[k] in born; j = len(bell); born.append(w[k]); bell.append(np.zeros(x.shape[1])); count.append(0)
        bell[j] = (bell[j] * count[j] + x[k]) / (count[j] + 1); count[j] += 1
    return {"threshold": round(float(th), 3), "patches": len(born), "right": int(right), "wrong": int(wrong), "born again": int(again), "places": len(set(born))}
if __name__ == "__main__":
    run = sys.argv[1]; D = json.load(open(WORK + "living_%s_plan.json" % run)); x = np.load(WORK + "living_%s_plan.npz" % run)["x"]; w = [t["world"] for t in D["T"]]; out = [live(x, w, th) for th in [D["threshold"]] + list(np.arange(.3, .62, .02))]
    for o in out: print(o)
    json.dump(out, open(HERE + "/results/shy_%s.json" % run, "w"), indent=1)
