"""prints for every mark of part B whether it was met.   usage: check_b.py RUN"""
import json, sys, os
from lib import WORK
def check(run):
    J = lambda k: json.load(open(WORK + "living_%s_%s.json" % (run, k))) if os.path.exists(WORK + "living_%s_%s.json" % (run, k)) else None
    r, s, n = J("result"), J("silence"), J("news"); o = {}
    if r:
        e = r["events"]; k = r["kinds"]; full = lambda q: k[q]["sizes"][max(k[q]["sizes"], key=int)]; a = lambda q: k[q]["all"]
        o["B1"] = (e["wrong"] / r["texts"] <= .02 and r["patches"] <= 165, "wrong wakes %d of %d texts, %d patches for %d places" % (e["wrong"], r["texts"], r["patches"], r["worlds"]))
        o["B3"] = (full("with name")["right answers"] >= .70 and full("without name")["right answers"] >= .30, "with name %.3f, without %.3f" % (full("with name")["right answers"], full("without name")["right answers"]))
        d = {q: full(q)["right answers forecast"] - full(q)["right answers"] for q in k}; o["B4"] = (max(map(abs, d.values())) <= .06, {q: round(x, 3) for q, x in d.items()} | {"first forecast, " + q: round(full(q)["right answers, first forecast"] - full(q)["right answers"], 3) for q in k})
        w = "with name"; b = full(w)["right answers"]; o["B5"] = (a(w).get("one4") is not None and b >= 2 * a(w)["one4"] and b > a(w)["one64"], "bank %.3f, one patch %s, 16 times the size %s, re-reading %s" % (b, a(w).get("one4"), a(w).get("one64"), a(w).get("one64r")))
    if s:
        t = max(s["unrelated paragraphs that wake a patch, by number of patches"].items(), key=lambda x: int(x[0])); q = max(s["unrelated questions that wake a patch, by number of patches"].items(), key=lambda x: int(x[0])); z = s["bit for bit against an untouched copy"]
        o["B2"] = (t[1] <= .02 and q[1] <= .02 and all(v["silent"] == v["silent and every output number identical"] for v in z.values()), "paragraphs %.4f, questions %.4f, identical %s, numbers compared %s" % (t[1], q[1], {k: "%d of %d" % (v["silent and every output number identical"], v["silent"]) for k, v in z.items()}, s["output numbers compared"]))
    if n:
        N = n["places with news"]; kk = [n[x] for x in ("new password, with name, right patch", "new password, without name, right patch")]; old = [n["old password still given, with name, right patch"], n["old password still given, without name, right patch"]]
        o["B6"] = (n["right patch woken"] / N >= .9 and n["recognized as known"] / N >= .9 and min(kk) >= .7 and max(old) <= .1 and n["stored patches changed without being woken"] == 0, "woken %d, known %d of %d; new password %s, old %s" % (n["right patch woken"], n["recognized as known"], N, kk, old))
    for k in sorted(o): print(k, "MET   " if o[k][0] else "MISSED", o[k][1])
    return o
if __name__ == "__main__": check(sys.argv[1])
