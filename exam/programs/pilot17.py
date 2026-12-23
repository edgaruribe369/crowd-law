"""How many contexts fit after listening to L tokens?  (practice articles unless 'exam' is given; extra, no mark)"""
import sys, time, json
from exam1 import *
from exam1e import cross
def main():
    part = "exam" if "exam" in sys.argv else "practice"; t = time.time(); name = sys.argv[1]; p = squad(name, "practice"); e = squad(name, part); N = len(e["art"]); grid = np.unique(np.round(2 ** np.arange(0, np.log2(N) + .01, .25)).astype(int)); out = []
    for li in (0, 1, 3):
        B = bell(p, li); A = hear(B, "a", e["a"][:, li, -1]); row = {}
        for i, L in enumerate((4, 8, 16, 32, 63)):
            v = p["b"][:, li, i]; C = dict(B); C["text"] = (v.mean(0)[B["pick"]], v.std(0)[B["pick"]]); Y = hear(C, "text", e["b"][:, li, i]); r = np.concatenate([beaten_by(Y[k:k + 1024] @ A.T, np.arange(k, min(N, k + 1024))) for k in range(0, N, 1024)]); P = crowd_curve(r, N, grid); row[L] = (round(cross(grid, P, .5), 1), round(cross(grid, P, .8), 1), round(float(crowd_curve(r, N, [1024])[0]), 3))
        out.append({"layer": models.layers(name)[li], "tokens: (half at, 80% at, share at 1,024)": row}); print(models.layers(name)[li], row, round(time.time() - t), "s", flush=True)
        x = np.log([4, 8, 16, 32, 63]); print("   slope of ln M50 against ln tokens:", np.round(np.diff(np.log([row[L][0] for L in row])) / np.diff(x), 2))
    json.dump(out, open(WORK + "pilot17_%s_%s.json" % (name, part), "w"), indent=1)
main()
