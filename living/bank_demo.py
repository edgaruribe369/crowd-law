"""Eight made-up places, two texts about each, in random order. Nobody tells the bank which place a text is about.
Then the questions: eight facts per place, asked with the name of the place.   python living/bank_demo.py [PLACES]"""
import random
import sys
import time
import torch
import places
from bank import Bank

torch.set_num_threads(4); t = time.time(); n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
world = places.make(78, n, 1); g = random.Random(1); bank = Bank(); owner = {}
texts = [(w["id"], places.passage(w, g)) for w in world for _ in range(2)]; g.shuffle(texts)
for k, (w, text) in enumerate(texts):
    j, event, loud = bank.read(text); owner.setdefault(j, w)
    print(f"text {k + 1:2d} about {world[w]['name']:9s} patch {j} {event}, loudest bell {loud:5.2f}" + ("" if owner[j] == w else "  <- the wrong one"))
right = {"nobody awake": 0, "the patch whose bell rings": 0}; total = 0
for w in world:
    for s, (sentence, _) in enumerate(places.SLOTS):
        q = places.cue(w, g, named=True) + " " + sentence; j, _ = bank.wake_for(q); total += 1
        for way, p in (("nobody awake", None), ("the patch whose bell rings", j)): right[way] += bank.answer(q, p).strip().startswith(w["facts"][s])
q = places.cue(world[0], g, named=True) + " The password is"; j, _ = bank.wake_for(q); print("\n" + q, "\n  nobody awake:", repr(bank.answer(q)), "\n  patch", j, "awake:", repr(bank.answer(q, j)), "\n  the text said:", world[0]["facts"][2], "\n")
for way, k in right.items(): print(f"{way}: {k} of {total} answers right")
print(f"{time.time() - t:.0f} seconds")
