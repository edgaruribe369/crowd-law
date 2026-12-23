"""How many contexts fit under one model?

A bank holds M memories (or tools, skills, adapters, users). Each one is judged on its own, and the loudest wins.
  floor     what is guaranteed for more of the same kind, from one or two measured accuracies
  library   the same for a fixed library that was tested in random parts
  range     floor and ceiling for more of the same kind, from the accuracies at two sizes
  rule      what usually happens, from one measured accuracy (a rule of thumb, not a promise)
  forecast  what will really happen, from a small square table of scores (row = question, column = memory, right one on the diagonal)
  fit       how many will fit, from the same table
  suspect   is a measured fall too steep for a crowd?
  silent    an assistant calls no tool at all more often when tools are added: does it judge every tool on its own?

  python crowd.py floor 0.90 100 1000
  python crowd.py floor 0.90 100 1000 --before 0.94 50
  python crowd.py floor 0.90 100 1000 --questions 100
  python crowd.py library 0.90 20 200 --size 200
  python crowd.py range 0.95 20 0.92 40 200 1000 --questions 1000 1000
  python crowd.py rule 0.90 100 1000
  python crowd.py forecast data/example_scores.csv 128 1024 4096
  python crowd.py forecast data/example_scores.csv 1024 --list 8
  python crowd.py fit data/example_scores.csv 0.9 0.5
  python crowd.py suspect 0.95 20 0.60 40 --questions 100 100
  python crowd.py silent 0.093 0.516 --runs 250 250
Needs only numpy."""
import argparse
from fractions import Fraction
from math import ceil, comb, lgamma, log
import numpy as np


def down(x):
    """Promises are rounded down."""
    return f"{int(1000 * x + 1e-9) / 10:.1f}"


def up(x):
    """Ceilings are rounded up."""
    return f"{ceil(1000 * x - 1e-9) / 10:.1f}"


def floor(p, m, m2, before=None):
    """Guaranteed accuracy with m2 contexts if it is p with m. before = (accuracy, smaller size) makes the promise stronger.
    Without "before" it also holds for the mean reciprocal rank and for NDCG with one relevant text (without a cutoff), if m2 - 1 is a multiple of m - 1."""
    if m2 <= m: return p
    best = p ** ((m2 - 1) / (m - 1))
    if before and p > 0:
        p0, m0 = before
        best = max(best, p * (p / p0) ** ((m2 - m) / (m - m0)))
    return best


def rule(p, m, m2):
    """Four times as many rivals halve the odds of a right choice. A rule of thumb that fits doorbells and search engines; no promise. It keeps the order of two systems."""
    if p >= 1: return 1.
    odds = p / (1 - p) * ((m - 1) / (m2 - 1)) ** .5
    return odds / (1 + odds)


def ceiling(p, m, m2, before):
    """Largest accuracy that is possible with m2 contexts if it is p with m and p0 with m0 < m, both exact. Some population reaches it."""
    p0, m0 = before
    if p >= p0: return p
    want, lo, hi = (1 - p) / (1 - p0), 0., 1.
    if want >= (m - 1) / (m0 - 1) or p < floor(p0, m0, m) - 1e-9: raise ValueError("the accuracy falls too fast for contexts that are judged one at a time, see suspect")
    for _ in range(60):                                                     # a part of the questions never loses, the rest wins against one rival with chance t
        t = (lo + hi) / 2
        lo, hi = (t, hi) if (1 - t ** (m - 1)) < want * (1 - t ** (m0 - 1)) else (lo, t)
    return 1 - (1 - p0) * (1 - t ** (m2 - 1)) / (1 - t ** (m0 - 1))


def library_floor(p, a, b, n):
    """Guaranteed accuracy with b of the n contexts of a fixed library if the mean over random parts of size a is p (exact fractions)."""
    chance = lambda r, m: Fraction(comb(n - 1 - r, m - 1), comb(n - 1, m - 1)) if n - 1 - r >= m - 1 else Fraction(0)
    p = Fraction(p).limit_denominator(10 ** 9)
    x0, y0 = Fraction(1), Fraction(1)
    for r in range(1, n):
        x1, y1 = chance(r, a), chance(r, b)
        if x1 <= p <= x0: return float(y1 + (y0 - y1) * (p - x1) / (x0 - x1))
        x0, y0 = x1, y1
        if x1 == 0: break
    return 0.0


def among_loudest(p, rivals, k):
    """The chance that fewer than k of the rivals are at least as loud as the right one, if a single rival is with chance p."""
    p = np.minimum(np.asarray(p, float), 1 - 1e-12); term = (1 - p) ** rivals; total = term.copy()
    for j in range(k - 1): term = term * (rivals - j) / (j + 1) * p / (1 - p); total = total + term
    return total


def forecast(scores, sizes, k=1):
    """Expected accuracy for every size, from a K x K table of scores with the right memory on the diagonal. Nothing is fitted to an accuracy.
    Every question keeps its own level and spread, taken from its 1.5 * sqrt(K) loudest strangers. Only the shape of the tail is shared.
    With k > 1: how often the right memory is among the k loudest, for a second and closer look."""
    s = np.asarray(scores, float); n = len(s)
    if s.shape != (n, n) or n < 16: raise ValueError("a square table of at least 16 x 16 is needed")
    right, strangers = np.diag(s), np.sort(s[~np.eye(n, dtype=bool)].reshape(n, n - 1), axis=1)
    top = round(1.5 * n ** .5)
    level = strangers[:, -top - 1]
    excess = strangers[:, -top:] - level[:, None]
    spread = excess.mean(1)
    if (spread <= 0).any(): raise ValueError("a question has no spread among its loudest strangers")
    bag = np.sort((excess / spread[:, None]).ravel())
    z = (right - level) / spread
    share = 1 - np.searchsorted(bag, z, side="left") / len(bag)            # how much of the bag is at least as loud
    line = bag[int(len(bag) * .9)]; beyond = bag[bag > line]                # the last tenth of the bag continues as an exponential
    if len(beyond): share = np.where(z > line, len(beyond) / len(bag) * np.exp(-(z - line) / (beyond - line).mean()), share)
    p = np.where(z > 0, top / (n - 1) * share, (strangers >= right[:, None]).mean(1))
    return [float(among_loudest(p, m - 1, k).mean()) for m in sizes]


def error_bar(scores, sizes, k=1):
    """Leave-one-out error bar of the forecast: every context is left out once. In our tests it was on the safe side."""
    s = np.asarray(scores, float); n = len(s)
    v = np.array([forecast(np.delete(np.delete(s, i, 0), i, 1), sizes, k) for i in range(n)])
    return [float(x) for x in ((n - 1) / n * ((v - v.mean(0)) ** 2).sum(0)) ** .5]


def how_many(scores, wanted, most=2 ** 20):
    """The largest number of contexts among which the right one is still expected to win in at least this share of the cases."""
    low, high = 1, most
    if forecast(scores, [most])[0] >= wanted: return most
    while high - low > 1:
        m = (low + high) // 2
        if forecast(scores, [m])[0] >= wanted: low = m
        else: high = m
    return low


def accuracy(rivals, n, sizes):
    """Exact mean accuracy over all crowds of a given size, if question i is beaten by rivals[i] of the n - 1 others."""
    out = []
    for m in sizes:
        table = np.array([comb(n - 1 - r, m - 1) / comb(n - 1, m - 1) if n - 1 - r >= m - 1 else 0. for r in range(int(max(rivals)) + 1)])
        out.append(float(table[np.asarray(rivals, int)].mean()))
    return out


def silent(before, after, runs1, runs2):
    """Standard errors by which silence grew when tools were added. A judge of single tools stays silent when no tool passes its bar.
    A longer list has more chances to pass it, so its silence can only become rarer, whatever the tools look like."""
    p = (before * runs1 + after * runs2) / (runs1 + runs2)
    return (after - before) / max((p * (1 - p) * (1 / runs1 + 1 / runs2)) ** .5, 1e-12)


def lowest(p, n, chance=.05):
    """If a share p was measured with n questions: the smallest true share that is still plausible (exact one-sided 95% limit)."""
    k = int(round(p * n))
    if k == 0: return 0.
    i = np.arange(k, n + 1); ways = np.array([lgamma(n + 1) - lgamma(x + 1) - lgamma(n - x + 1) for x in i])
    tail = lambda q: np.exp(ways + i * log(q) + (n - i) * log(1 - q)).sum(); a, b = 1e-12, 1 - 1e-12
    for _ in range(60): m = (a + b) / 2; a, b = (m, b) if tail(m) < chance else (a, m)
    return float(a)


def highest(p, n, chance=.05):
    """The largest true share that is still plausible if a share p was measured with n questions."""
    return 1 - lowest(1 - p, n, chance)


def between(p0, m0, p, m, m2, questions=None):
    """Floor and ceiling with m2 contexts from the accuracies p0 (m0 contexts) and p (m contexts).
    With the numbers of questions: for everything that is still plausible after measuring (95% limits)."""
    if not questions: return floor(p, m, m2, (p0, m0)), ceiling(p, m, m2, (p0, m0))
    first, second = [(lowest(x, n), highest(x, n)) for x, n in zip((p0, p), questions)]
    top = min(second[1], first[1])                                          # the ceiling rises with the second accuracy and falls with the first
    return floor(second[0], m, m2, (first[1], m0)), top if top >= first[0] else ceiling(top, m, m2, (first[0], m0))


def too_steep(p1, p2, least, n1, n2):
    """By how many standard errors does the measured p2 (n2 questions) lie below the floor least(p1), if p1 was measured with n1 questions?"""
    a, b = (p1 * n1 + .5) / (n1 + 1), (p2 * n2 + .5) / (n2 + 1); h = 1e-4; lo, hi = max(a - h, 0), min(a + h, 1); slope = (float(least(hi)) - float(least(lo))) / (hi - lo)
    return (float(least(p1)) - p2) / (b * (1 - b) / n2 + slope ** 2 * a * (1 - a) / n1) ** .5


def main():
    a = argparse.ArgumentParser(description="How many contexts fit under one model?"); s = a.add_subparsers(dest="what", required=True)
    f = s.add_parser("floor", help="guarantee for more of the same kind"); f.add_argument("accuracy", type=float); f.add_argument("now", type=int); f.add_argument("later", type=int); f.add_argument("--before", nargs=2, type=float, metavar=("ACCURACY", "SIZE")); f.add_argument("--questions", type=int, help="with how many questions was the accuracy measured?")
    l = s.add_parser("library", help="guarantee inside a fixed library"); l.add_argument("accuracy", type=float); l.add_argument("now", type=int); l.add_argument("later", type=int); l.add_argument("--size", type=int, required=True)
    r = s.add_parser("range", help="floor and ceiling from two measured sizes"); r.add_argument("accuracy1", type=float); r.add_argument("size1", type=int); r.add_argument("accuracy2", type=float); r.add_argument("size2", type=int); r.add_argument("later", type=int, nargs="+"); r.add_argument("--questions", type=int, nargs=2, metavar=("FIRST", "SECOND"), help="with how many questions were the two measured?")
    t = s.add_parser("rule", help="what usually happens, from one accuracy"); t.add_argument("accuracy", type=float); t.add_argument("now", type=int); t.add_argument("later", type=int, nargs="+")
    c = s.add_parser("forecast", help="forecast from a square table of scores"); c.add_argument("table"); c.add_argument("sizes", type=int, nargs="+"); c.add_argument("--list", type=int, default=1, metavar="K", help="how often is the right one among the K loudest?")
    w = s.add_parser("fit", help="how many will fit"); w.add_argument("table"); w.add_argument("wanted", type=float, nargs="+")
    q = s.add_parser("suspect", help="too steep for a crowd?"); q.add_argument("accuracy1", type=float); q.add_argument("size1", type=int); q.add_argument("accuracy2", type=float); q.add_argument("size2", type=int); q.add_argument("--size", type=int, help="number of contexts in the library, if it is fixed"); q.add_argument("--questions", type=int, nargs=2, metavar=("FIRST", "SECOND"), help="with how many questions were the two measured? (100 each, if you don't say)")
    n = s.add_parser("silent", help="does an assistant that falls silent more often judge every tool on its own?"); n.add_argument("before", type=float); n.add_argument("after", type=float); n.add_argument("--runs", type=int, nargs=2, default=(100, 100), metavar=("BEFORE", "AFTER"))
    o = a.parse_args()
    if o.what == "floor":
        print(f"with {o.later} contexts at least {down(floor(o.accuracy, o.now, o.later, (o.before[0], int(o.before[1])) if o.before else None))}%, if the new ones are of the same kind")
        if o.questions: p = lowest(o.accuracy, o.questions); print(f"but if the {100 * o.accuracy:g}% were measured with {o.questions} questions, the true value may be {down(p)}%, and then the promise is {down(floor(p, o.now, o.later))}%")
    if o.what == "library":
        print(f"with {o.later} of the {o.size} contexts at least {down(library_floor(o.accuracy, o.now, o.later, o.size))}%")
    if o.what == "range":
        for m in o.later:
            try: a, b = between(o.accuracy1, o.size1, o.accuracy2, o.size2, m, o.questions)
            except ValueError as e: print(e); break
            print(f"with {m} contexts between {down(a)}% and {up(b)}%, if the new ones are of the same kind" + (" (95% limits for the measured numbers)" if o.questions else ""))
    if o.what == "rule":
        for m in o.later: print(f"with {m} contexts about {100 * rule(o.accuracy, o.now, m):.0f}%, if four times as many rivals halve the odds (no promise; the floor is {down(floor(o.accuracy, o.now, m))}%)")
    if o.what == "forecast":
        t = np.loadtxt(o.table, delimiter=",")
        for m, p, e in zip(o.sizes, forecast(t, o.sizes, o.list), error_bar(t, o.sizes, o.list)): print(f"{m:7d} contexts: {100 * p:.0f}% expected, error bar {100 * e:.0f} points" + (f" (right one among the {o.list} loudest)" if o.list > 1 else ""))
    if o.what == "fit":
        t = np.loadtxt(o.table, delimiter=",")
        for x in o.wanted: print(f"{100 * x:.0f}% right: up to about {how_many(t, x):,} contexts")
    if o.what == "suspect":
        least = (lambda p: library_floor(p, o.size1, o.size2, o.size)) if o.size else (lambda p: floor(p, o.size1, o.size2)); z = too_steep(o.accuracy1, o.accuracy2, least, *(o.questions or (100, 100)))
        print(f"a judge of single contexts keeps at least {down(least(o.accuracy1))}% at {o.size2}, measured {100 * o.accuracy2:.1f}%: " + ("nothing suspicious" if z <= 0 else f"{z:.1f} standard errors below, " + ("too close to call, ask more questions" if z <= 2 else "too steep: the contexts aren't judged one at a time" + ("" if o.size else ", or the new ones are of another kind"))) + ("" if o.questions else " (counted as 100 questions each; change with --questions)"))
    if o.what == "silent":
        z = silent(o.before, o.after, *o.runs)
        print(f"more tools can only make a judge of single tools less silent; measured {100 * o.before:.1f}% before and {100 * o.after:.1f}% after ({z:.1f} standard errors): " + ("so the rest of the list changes the judgment, by its length or by what it says" if z > 2 else "nothing suspicious"))


if __name__ == "__main__": main()
