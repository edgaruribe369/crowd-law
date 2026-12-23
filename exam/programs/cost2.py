"""What does it cost to train a patch, counted in readings of its text?  Stopwatch on the processor, two threads, eight texts at a time (wish of a strict reader)."""
import time, json, numpy as np, torch
from living import *
D, z = load("exam"); fr = ear_split(D["R"]); T = D["T"][:8]; g = random.Random(1); ids = [fr.ids(t["text"]) for t in T]; x, m = fr.pad(ids); r = []
with torch.no_grad():
    fr.wake(None); fr.head(fr.above(fr.below(x)))                                    # warm up
    for _ in range(5): t = time.perf_counter(); fr.head(fr.above(fr.below(x))[:, 7:-1]); r.append(time.perf_counter() - t)
P = load_patches("exam", [t["patch"] for t in T]); s = []
tune(fr, P, T, 1, 1e-6)
for _ in range(3): t = time.perf_counter(); tune(fr, P, T, 4, 1e-6); s.append((time.perf_counter() - t) * 4)
out = {"reading eight texts once, seconds": float(np.median(r)), "training on them for 16 steps, seconds": float(np.median(s)), "one training costs as much as so many readings": float(np.median(s) / np.median(r)), "how measured": "processor, two threads, 32-bit numbers, median of 5 and of 3 runs of 4 steps, times 4"}
json.dump(out, open(HERE + "/results/cost_reading.json", "w"), indent=1); print(out)
