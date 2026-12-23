"""EXAM 3c, second half: the patch chosen by the small bells answers, and the patch that keyword search finds (rivals.py bank).  Most answers are known already (second look, bank); only the missing pairs are asked.
   fine_ask.py RUN SECONDS [K]     repeat until "nothing left to do" """
import living
from living import *
from marks_e import answers
from fine import together
def main(run, seconds, K=16):
    t = time.time(); D, z = load(run); Q, S = D["Q"], z["S"]; f = np.load(WORK + "fine_%s_5_open.npz" % run); F = together(f["best"].astype(np.float32), f["n"]); order = np.argsort(-S, axis=1)[:, :K]; row = np.arange(len(Q)); small = order[row, np.take_along_axis(F, order, 1).argmax(1)]
    G = answers(run); picks = [small] + ([np.load(WORK + "bm25_pick_%s.npy" % run)] if os.path.exists(WORK + "bm25_pick_%s.npy" % run) else []); need = [x for x in dict.fromkeys((q, int(p[q])) for p in picks for q in range(len(Q))) if x not in G]; g = random.Random(5); again = g.sample(sorted(x for x in G if x[1] >= 0), 64); out = WORK + "fine_%s_answers.json" % run; got = json.load(open(out)) if os.path.exists(out) else {}; print(sum((q, int(p[q])) in G for p in picks for q in range(len(Q))), "answers known,", len(need), "to ask", flush=True); fr = ear_split(D["R"]); P = [fr.ids(q["ask"]) for q in Q]; A = [fr.ids(" " + q["answer"]) for q in Q]
    def run_(pairs): return right(fr, [P[q] for q, _ in pairs], [A[q] for q, _ in pairs], load_patches(run, [j for _, j in pairs], fr.dev))
    if "0" != os.environ.get("CHECK", "1"): r = run_(again); print("asked again as a check:", sum(int(a) == G[x] for a, x in zip(r, again)), "of", len(again), "answers the same", round(time.time() - t), "s", flush=True)
    for i in range(0, len(need), 64):
        if time.time() - t > seconds: print("more to ask", len(need) - i); break
        b = need[i:i + 64]; got.update({"%d|%d" % x: int(r) for x, r in zip(b, run_(b))}); json.dump(got, open(out, "w"))
    else: print("nothing left to do", round(time.time() - t), "s")
if __name__ == "__main__":
    if sys.argv[1] == "exam" and "## Part E" not in open(HERE + "/marks.md").read(): sys.exit("the marks of part E are missing, nothing done")
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 16)
