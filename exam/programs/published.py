"""Published numbers: how the quality of a search falls when its collection grows.  Nothing is measured here, the numbers are copied from two papers.
In both, the collection holds the relevant passages of 6,980 real questions (MS MARCO) and is filled up with random other passages; the measure is the mean reciprocal rank, cut off at rank 10.
The rule under test: four times as many rivals halve the odds, P(M) = 1 / (1 + sqrt((M-1)/K)).  It had been fixed as mark F6 at 21:42; these tables were looked up at 22:06.
   published.py        -> results/published.json"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
TABLES = [
 {"paper": "2012.14210", "table": 1, "sizes": [10_000, 100_000, 1_000_000, 8_800_000], "rows": {
  "keyword search (BM25)": [79.93, 63.88, 40.14, 17.56],
  "dense, 128 numbers": [87.50, 68.63, 39.76, 15.71], "dense, 256 numbers": [88.82, 70.79, 41.74, 17.08], "dense, 768 numbers": [88.99, 71.06, 42.24, 17.34],
  "dense, hard negatives, 128": [90.32, 77.92, 54.45, 27.34], "dense, hard negatives, 256": [91.10, 78.90, 55.51, 28.16], "dense, hard negatives, 768": [91.48, 79.42, 56.05, 28.55]}},
 {"paper": "2305.11841", "table": 3, "sizes": [100_000, 1_000_000, 8_800_000], "rows": {
  "keyword search (BM25)": [65.3, 41.3, 18.4], "BM25 on texts with added questions": [80.4, 56.6, 27.2], "GTR-Base": [83.2, 60.7, 34.8]}}]
# the same table 3 of 2305.11841, all rows that were trained with added questions (D2Q): one model learns the collection by heart and writes the number of the passage.  At. / Nv. / Sm.: three ways to number the passages
HEART = {"3b, atomic": [79.2, 53.3, 14.2], "3b, naive": [77.7, 48.2, 13.2], "3b, semantic": [76.8, 47.1, 6.4], "4a, semantic": [77.1, 50.2, 9.0], "5, semantic": [77.1, 50.2, 9.1], "6b, atomic": [80.3, 55.8, 24.2], "6b, naive": [78.7, 55.4, 13.3], "6b, semantic": [78.5, 54.0, 11.8],
         "4a', semantic": [78.2, 54.1, 17.3], "4b', semantic": [78.6, 54.0, 12.0], "5', semantic": [78.3, 54.2, 17.4]}
# table 4 of 2305.11841, the full collection: version "6b, naive" with larger models (number of weights: MRR@10)
LARGER = {"220M": 13.3, "783M": 21.4, "2.8B": 26.7, "11B": 24.3}
odds = lambda p: p / (1 - p)
def usual(p, m, later, s=.5): o = odds(p) * ((m - 1) / (np.asarray(later, float) - 1)) ** s; return o / (1 + o)
def main():
    out = {"systems": []}
    for t in TABLES:
        M = np.array(t["sizes"], float)
        for name, v in t["rows"].items():
            p = np.array(v) / 100; i = t["sizes"].index(100_000); K = min(np.exp(np.linspace(5, 20, 30001)), key=lambda K: ((1 / (1 + np.sqrt((M - 1) / K)) - p) ** 2).sum())
            r = {"paper": t["paper"], "table": t["table"], "system": name, "sizes": t["sizes"], "published": p.tolist(), "exponent between neighbors": (-np.diff(np.log(odds(p))) / np.diff(np.log(M - 1))).tolist(), "continued from 100,000": usual(p[i], M[i], M).tolist(), "K, least squares": float(K), "largest deviation with this K": float(abs(1 / (1 + np.sqrt((M - 1) / K)) - p).max())}
            if i: s = r["exponent between neighbors"][0]; r["continued from 10,000"] = usual(p[0], M[0], M).tolist(); r["continued from 100,000 with the exponent of the first two sizes"] = usual(p[i], M[i], M, s).tolist()
            out["systems"].append(r)
    S = out["systems"]; at = lambda r, M: r["sizes"].index(M); E = lambda key, M, R: np.array([r[key][at(r, M)] - r["published"][at(r, M)] for r in R]); seven = [r for r in S if len(r["sizes"]) == 4]
    for key, R in (("continued from 100,000", S), ("continued from 10,000", seven), ("continued from 100,000 with the exponent of the first two sizes", seven)):
        out[key] = {str(M): {"mean miss": float(abs(E(key, M, R)).mean()), "largest miss": float(abs(E(key, M, R)).max()), "systems": len(R)} for M in (100_000, 1_000_000, 8_800_000) if not (M == 100_000 and "100,000" in key)}
    x = [e for r in S for e in r["exponent between neighbors"]]; out["exponents"] = {"lowest": min(x), "highest": max(x), "mean": float(np.mean(x)), "from 100,000 to 8.8 million": [float(-(np.log(odds(r["published"][-1])) - np.log(odds(r["published"][at(r, 100_000)]))) / np.log((8_800_000 - 1) / 99_999)) for r in S]}
    P = np.array(list(HEART.values())) / 100; Z = np.stack([usual(p[0], 1e5, np.array([1e5, 1e6, 8.8e6])) for p in P]); out["by heart"] = {"versions": len(P), "sizes": [100_000, 1_000_000, 8_800_000], "published, mean": P.mean(0).tolist(), "continued from 100,000, mean": Z.mean(0).tolist(), "published minus rule, lowest": (P - Z).min(0).tolist(), "published minus rule, highest": (P - Z).max(0).tolist(), "6b, naive, with larger models at 8.8 million": {k: v / 100 for k, v in LARGER.items()}, "6b, naive, rule at 8.8 million": float(Z[list(HEART).index("6b, naive")][2])}
    json.dump(out, open(HERE + "/results/published.json", "w"), indent=1); [print(k, v) for k, v in out.items() if k != "systems"]
    for r in S: print("%-36s" % r["system"], np.round(100 * np.array(r["published"]), 1), "from 100,000:", np.round(100 * np.array(r["continued from 100,000"]), 1), "exponents", np.round(r["exponent between neighbors"], 2), "K %.0f" % r["K, least squares"])
if __name__ == "__main__": main()
