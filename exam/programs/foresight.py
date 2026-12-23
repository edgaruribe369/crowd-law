"""How far can counting see? What the accuracies in small crowds say about large ones, for every model and population.
  foresight.py check   tries to break the two propositions (range from two sizes; a small crowd decides a large one)
  foresight.py example the range from two measured sizes
  foresight.py table   linear programs: two populations that look alike up to 64 contexts, how different can they be among more?
  foresight.py ranks   the same if one may also see how many strangers were louder
  foresight.py scores  the square law for the mean reciprocal rank and for discounted gain
Everything goes to results/foresight.json."""
import json, os, sys, time
from fractions import Fraction
from math import comb
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"; OUT = HERE + "results/foresight.json"

def ends(pa, a, pb, b, c):
    """smallest and largest accuracy among c contexts if it is pa among a and pb among b (1 < a < b < c, both exact)"""
    if pb <= 0: return 0., 0.
    low = pb * (pb / pa) ** ((c - b) / (b - a))
    if pb >= pa: return pb, pb
    want = (1 - pb) / (1 - pa); lo, hi = 0., 1.
    for _ in range(200):
        t = (lo + hi) / 2; g = (1 - t ** (b - 1)) / (1 - t ** (a - 1)) if t ** (a - 1) < 1 - 1e-15 else (b - 1) / (a - 1)
        lo, hi = (t, hi) if g < want else (lo, t)
    t = (lo + hi) / 2; u = 1 - t ** (a - 1); return low, 1 - (1 - pa) * (1 - t ** (c - 1)) / u if u > 0 else low

def far(n, d):
    """chance that the sum of 2n random signs is further from 0 than 2d"""
    from scipy.stats import binom
    return float(2 * binom.sf(n + d, 2 * n, .5))

def cheb(j):
    """coefficients of the j-th Chebyshev polynomial of 2x - 1, whole numbers, lowest first"""
    a, b = [1], [-1, 2]
    if j == 0: return a
    for _ in range(j - 1):
        c = [0] * (len(b) + 1)
        for i, x in enumerate(b): c[i] -= 2 * x; c[i + 1] += 4 * x
        for i, x in enumerate(a): c[i] -= x
        a, b = b, c
    return b

def check():
    g = np.random.default_rng(1222); out = {}; worst = 1.; sharp = 0.; N = 40000; seen = 0
    for i in range(N):
        k = int(g.integers(1, 7)); t = g.random(k) ** g.choice([.02, .1, .5, 1, 3]); w = g.dirichlet(np.ones(k)); t = np.where(g.random(k) < .15, 1., t); a, b, c = np.sort(g.choice(np.arange(2, 400), 3, replace=False)).astype(int); P = lambda m: float(w @ t ** (m - 1.)); pa, pb, pc = P(a), P(b), P(c)
        if pb < 1e-9 or 1 - pa < 1e-9 or pa - pb < 1e-9: continue                      # too close to 0 or 1, or no fall to be seen between a and b
        seen += 1; lo, hi = ends(pa, a, pb, b, c); worst = min(worst, pc - lo, hi - pc)
    out["range"] = {"random populations": seen, "drawn, but skipped (too close to 0 or 1, or no fall between the two sizes)": N - seen, "smallest distance to an end (negative = broken)": worst}
    for _ in range(2000):                                    # both ends are reached
        a, b, c = np.sort(g.choice(np.arange(2, 400), 3, replace=False)).astype(int); t = g.random() ** .02; w = g.random(); P = lambda m, base: base * (1 - w) + w * t ** (m - 1.)
        for base, end in ((0., 0), (1., 1)):
            pa, pb, pc = P(a, base), P(b, base), P(c, base)
            if pb > 1e-6 and pa - pb > 1e-6: sharp = max(sharp, abs(ends(pa, a, pb, b, c)[end] - pc))
    out["range"]["largest gap between an end and the population that reaches it"] = sharp
    bad = 0; most = 0.
    for _ in range(3000):                                    # formula of the second proposition, in exact fractions
        n = int(g.integers(2, 40)); d = int(g.integers(1, n + 1)); k = int(g.integers(1, 5)); t = [Fraction(int(x), 1000) for x in g.integers(0, 1001, k)]; w = [Fraction(int(x) + 1) for x in g.integers(0, 50, k)]; s = sum(w); P = lambda m: sum(x * y ** (m - 1) for x, y in zip(w, t)) / s
        q = lambda j: Fraction(comb(2 * n, n + j) * (2 if j else 1), 4 ** n); guess = sum(q(j) * sum(x * P(1 + i) for i, x in enumerate(cheb(j))) for j in range(d + 1)); rest = sum(q(j) for j in range(d + 1, n + 1)); e = abs(P(1 + n) - guess); bad += e > rest; most = max(most, float(e / rest) if rest else 0.); assert d < n or e == 0
    out["foresight"] = {"random populations in exact fractions": 3000, "broken": int(bad), "largest share of the allowed error that was used": most}
    return out

def table():
    from scipy.optimize import linprog
    def exact(n, d, G=1500):                                 # largest difference of E T^n if all accuracies up to 1 + d are equal: twice the error of the best polynomial
        th = np.linspace(0, np.pi, G); f = ((1 + np.cos(th)) / 2) ** n; V = np.cos(np.outer(np.arange(d + 1), th)); one = np.ones((G, 1))
        return 2 * linprog(np.r_[np.zeros(d + 1), 1.], A_ub=np.block([[V.T, -one], [-V.T, -one]]), b_ub=np.r_[f, -f], bounds=[(None, None)] * (d + 1) + [(0, None)], method="highs").fun
    def nearly(n, d, eps, G=500):                            # the same if they may differ by eps at every size
        p = np.unique(np.r_[0, np.logspace(-6, 0, G), np.linspace(0, 1, G // 2)]); x = 1 - p; V = np.power(x[None, :], np.arange(1, d + 1)[:, None]); m = len(x); Z = np.zeros((1, m)); O = np.ones((1, m))
        return -linprog(np.r_[-(x ** n), x ** n], A_ub=np.block([[V, -V], [-V, V]]), b_ub=np.full(2 * d, eps), A_eq=np.block([[O, Z], [Z, O]]), b_eq=[1, 1], bounds=[(0, None)] * (2 * m), method="highs").fun
    sizes = [128, 256, 1024, 4096]; out = {"small crowd": 64, "sizes": sizes, "exactly": [exact(M - 1, 63) for M in sizes]}
    for name, e in (("0.001 points", 1e-5), ("0.1 points", 1e-3), ("1 point", 1e-2)): out[name] = [nearly(M - 1, 63, e) for M in sizes]
    out["half as many, exactly, 1024"] = exact(1023, 31); out["tail for 1024 and 64"] = far(1023, 63); out["tail for 4096 and 64"] = far(4095, 63)
    need = {}
    for M in (100, 1000, 1024, 10000, 1000000):
        lo, hi = 1, M - 1
        while hi - lo > 1: m = (lo + hi) // 2; lo, hi = (lo, m) if far(M - 1, m) <= .01 else (m, hi)
        need[M] = hi + 1
    out["contexts whose exact curve decides within one point"] = need
    A, B = [(0., .814), (1 / 40, .186)], [(1 / 417, .978), (2 / 5, .022)]; f = lambda pop, M: sum(w * (1 - q) ** (M - 1) for q, w in pop)
    out["twin banks"] = {"A": A, "B": B, "largest difference up to 64": max(abs(f(A, M) - f(B, M)) for M in range(1, 65)), "at": {M: [f(A, M), f(B, M)] for M in (16, 32, 64, 128, 1024)}}
    return out

def example():
    """95% among 20 and 92% among 40: what is possible among more?"""
    return {"from": [[20, .95], [40, .92]], "to": {c: ends(.95, 20, .92, 40, c) for c in (80, 200, 1000)}}

def ranks(K=64, eps=.01, M=1024, G=700):
    """loudness has a worst case, too.  Without an assumption about the shape of the scores they say no more than how many of the K-1 strangers were louder.
    How far apart can two populations be among M if the chance of every such number agrees within eps?  (linear program, and an example in round numbers)"""
    from scipy.optimize import linprog
    from scipy.stats import binom
    n = K - 1; p = np.unique(np.r_[0, np.logspace(-6, 0, G), np.linspace(0, 1, G // 2)]); V = binom.pmf(np.arange(n + 1)[:, None], n, p[None]); m = len(p); Z = np.zeros((1, m)); O = np.ones((1, m)); y = (1 - p) ** (M - 1)
    lp = -linprog(np.r_[-y, y], A_ub=np.block([[V, -V], [-V, V]]), b_ub=np.full(2 * n + 2, eps), A_eq=np.block([[O, Z], [Z, O]]), b_eq=[1, 1], bounds=[(0, None)] * (2 * m), method="highs").fun
    A, B = [(0., .70), (1 / 95, .28), (1 / 5, .02)], [(1 / 580, .93), (1 / 25, .07)]; f = lambda pop, M: float(sum(w * (1 - q) ** (M - 1) for q, w in pop)); r = lambda pop, n: sum(w * binom.pmf(np.arange(n + 1), n, q) for q, w in pop)
    return {"small crowd": K, "sizes": M, "largest difference if all ranks agree within one point": float(lp), "A": A, "B": B, "largest difference of any rank, all crowds up to 64": max(float(abs(r(A, k) - r(B, k)).max()) for k in range(1, K)), "at 64": [f(A, K), f(B, K)], "at": [f(A, M), f(B, M)]}

SCORES = {"right choice": lambda r: (r == 1) * 1., "reciprocal rank": lambda r: 1. / r, "discounted gain with one relevant text": lambda r: 1 / np.log2(1 + r)}
def scores():
    """the square law for other scores of the rank: any f with 0 <= f <= 1 and f(1+a+b) >= f(1+a) f(1+b)"""
    from scipy.stats import binom
    g = np.random.default_rng(1223); out = {}; a = np.arange(400); N = 1500; worst = {k: 1. for k in SCORES}; cut = []
    for k, f in SCORES.items(): x = f(1 + a[:, None] + a[None]) - f(1 + a[:, None]) * f(1 + a[None]); out[k] = {"smallest f(1+a+b) - f(1+a) f(1+b), a and b up to 399": float(x.min())}
    for _ in range(N):
        n = int(g.integers(1, 60)); k = int(g.integers(2, 6)); q = 1 - g.random(3) ** g.choice([.02, .1, .5, 1, 3]); w = g.dirichlet(np.ones(3)); L = binom.pmf(np.arange(n + 1)[:, None], n, q[None]) @ w; H = binom.pmf(np.arange(k * n + 1)[:, None], k * n, q[None]) @ w
        for s, f in SCORES.items(): worst[s] = min(worst[s], float(H @ f(1 + np.arange(k * n + 1)) - (L @ f(1 + np.arange(n + 1))) ** k))
        c = lambda x: np.where(np.arange(len(x)) < 10, 1 / (1. + np.arange(len(x))), 0); d = lambda x: np.where(np.arange(len(x)) < 19, 1 / (1. + np.arange(len(x))), 0); L2, H2 = L, binom.pmf(np.arange(2 * n + 1)[:, None], 2 * n, q[None]) @ w; cut.append((float(H2 @ c(H2) - (L2 @ c(L2)) ** 2), float(H2 @ d(H2) - (L2 @ c(L2)) ** 2)))
    for s in SCORES: out[s]["random populations"] = N; out[s]["smallest distance to the floor (negative = broken)"] = worst[s]
    n, q = 63, .5; b = lambda n: binom.pmf(np.arange(n + 1), n, q); c = lambda x, L: float(x @ np.where(np.arange(len(x)) < L, 1 / (1. + np.arange(len(x))), 0)); out["cut off at rank 10"] = {"smallest distance in the same random populations, cut at 10 and at 10": min(x for x, _ in cut), "cut at 19 in the larger crowd": min(x for _, x in cut), "a population that breaks it: 63 strangers, each louder with chance 1/2; reciprocal rank up to 10 among 64 squared, and among 127": [c(b(63), 10) ** 2, c(b(126), 10)]}
    return out

if __name__ == "__main__":
    t = time.time(); d = json.load(open(OUT)) if os.path.exists(OUT) else {}; d[sys.argv[1]] = {"check": check, "table": table, "example": example, "ranks": ranks, "scores": scores}[sys.argv[1]](); json.dump(d, open(OUT, "w"), indent=1); print(json.dumps(d[sys.argv[1]], indent=1)); print("%.1f s" % (time.time() - t))
