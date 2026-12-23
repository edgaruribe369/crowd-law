"""Tries to break the theorems of theory.md. Exact fractions on small worlds, random search on larger ones, simulation for the
Gaussian part.   usage: theory_check.py [crowd|shortlist|spectrum|all]"""
import os, sys, json, time, itertools
os.environ.setdefault("OMP_NUM_THREADS", "2")
from fractions import Fraction as F
import numpy as np
R = {}
rng = np.random.default_rng(1222)

# ------------------------------------------------------------------ 1. the crowd law
def random_world(T, a, b, S):
    """T kinds of contexts, a possible enrolled looks, b possible query looks, integer scores 0..S-1 (ties happen on purpose)"""
    w = [F(int(x)) for x in rng.integers(1, 6, T)]; s = sum(w); w = [x / s for x in w]
    def row(k):
        r = [F(int(x)) for x in rng.integers(0, 5, k)]
        if sum(r) == 0: r[int(rng.integers(k))] = F(1)
        q = sum(r); return [x / q for x in r]
    return w, [row(a) for _ in range(T)], [row(b) for _ in range(T)], rng.integers(0, S, (a, b))

def crowd_exact():
    worst = {"law": 0, "square": F(1), "convex": F(1), "quarter": F(0), "step": F(-1)}; n = 0
    for trial in range(400):
        T, a, b, S = [int(x) for x in (rng.integers(1, 4), rng.integers(1, 4), rng.integers(1, 4), rng.integers(1, 5))]
        w, X, Y, s = random_world(T, a, b, S)
        qx = [sum(w[t] * X[t][x] for t in range(T)) for x in range(a)]
        joint = [[sum(w[t] * X[t][x] * Y[t][y] for t in range(T)) for y in range(b)] for x in range(a)]
        for ties in ("lose", "coin"):
            P = {}
            for M in range(1, 7):
                # by brute force: every possible crowd of M-1 strangers, one by one
                if M <= 5:
                    tot = F(0)
                    for x in range(a):
                        for y in range(b):
                            if joint[x][y] == 0: continue
                            for others in itertools.product(range(a), repeat=M - 1):
                                pr = joint[x][y]
                                for o in others: pr *= qx[o]
                                if pr == 0: continue
                                top = max([s[x][y]] + [s[o][y] for o in others])
                                if s[x][y] < top: continue
                                eq = sum(1 for o in others if s[o][y] == top)
                                tot += pr * (F(1, eq + 1) if ties == "coin" else (1 if eq == 0 else 0))
                    P[M] = tot
                # by the formula: a moment of one number per question
                m = F(0)
                for x in range(a):
                    for y in range(b):
                        lo = sum(qx[o] for o in range(a) if s[o][y] < s[x][y]); eq = sum(qx[o] for o in range(a) if s[o][y] == s[x][y])
                        if ties == "lose": g = lo ** (M - 1)
                        else: g = ((lo + eq) ** M - lo ** M) / (M * eq) if eq > 0 else lo ** (M - 1)
                        m += joint[x][y] * g
                if M <= 5: assert m == P[M], (trial, M, ties, m, P[M]); n += 1
                else: P[M] = m
            for M, k in ((2, 2), (2, 3), (3, 2), (2, 4), (2, 5)):
                big = 1 + k * (M - 1)
                if P[M] > 0: worst["square"] = min(worst["square"], P[big] / P[M] ** k)
                else: assert P[big] == 0
                assert P[big] >= P[M] ** k
            for M in range(2, 6):
                assert P[M] ** 2 <= P[M - 1] * P[M + 1]
            for M, big in ((2, 3), (3, 5)):
                worst["quarter"] = max(worst["quarter"], P[M] - P[big]); assert P[M] - P[big] <= F(1, 4)
            for M in range(1, 6):
                cap = F(1, M) * (1 - F(1, M)) ** (M - 1); worst["step"] = max(worst["step"], (P[M] - P[M + 1]) - cap); assert P[M] - P[M + 1] <= cap
    R["crowd_exact"] = {"worlds": 400, "tie_rules": 2, "equalities_formula_vs_enumeration": n, "smallest P(big)/P(M)^k": float(worst["square"]),
                        "largest loss when doubling": float(worst["quarter"]), "largest (loss by one more) minus its cap": float(worst["step"])}
    print(json.dumps(R["crowd_exact"], indent=1))

def crowd_random():
    """many random laws of the chance p that one stranger wins; also laws made to be nasty.  Everything in logarithms: the first version worked with
    the accuracies themselves and raised 16 false alarms among 80,000 cases, all at accuracies near 1e-320, where ordinary numbers lose their digits."""
    bad = 0; worst_q = 0; n = 0; tight = 9.0
    for trial in range(20000):
        k = int(rng.integers(1, 6)); w = rng.dirichlet(np.ones(k)); kind = trial % 4
        p = rng.random(k) if kind == 0 else 10 ** (-8 * rng.random(k)) if kind == 1 else rng.beta(.1, .1, k) if kind == 2 else np.clip(rng.normal(1e-2, 3e-3, k), 0, 1)
        ring = rng.random(k) if trial % 2 else np.ones(k)       # with a threshold: the right bell may stay silent
        lw = np.log(np.maximum(w, 1e-300)) + np.log(np.maximum(ring, 1e-300)); lq = np.log1p(-np.minimum(p, 1 - 1e-16))
        def lnP(M): v = lw + (M - 1) * lq; t = v.max(); return float(t + np.log(np.exp(v - t).sum()))
        for _ in range(4):
            M = 1 + float(10 ** (5 * rng.random())); f = float(1 + 10 ** (3 * rng.random() - 1)); big = 1 + f * (M - 1); n += 1
            a, b = lnP(M), lnP(big); bad += b < f * a - 1e-9 * (1 + abs(f * a)); tight = min(tight, b - f * a)
            worst_q = max(worst_q, np.exp(a) - np.exp(lnP(2 * M - 1)))
            m0 = 1 + (M - 1) * .999 * rng.random(); line = a - (big - M) / (M - m0) * (lnP(m0) - a); bad += b < line - 1e-7 * (1 + abs(line))
    R["crowd_random"] = {"cases": n, "violations": int(bad), "smallest ln P(big) - f ln P(M)": tight, "largest loss when doubling": float(worst_q), "cap": .25}
    print(json.dumps(R["crowd_random"], indent=1)); assert bad == 0 and worst_q <= .25 + 1e-12

def crowd_edges():
    e = {}
    # (i) one fixed pool, drawn without replacement: tiny violations are possible
    N = 100; r = 1; P = lambda M: float(np.prod([(N - 1 - r - j) / (N - 1 - j) for j in range(M - 1)]))
    e["fixed pool of 100, one rival: P(3), P(2)^2"] = [P(3), P(2) ** 2]
    e["same pool: P(51), P(26)^2"] = [P(51), P(26) ** 2]
    # (ii) two different libraries
    e["two different libraries, half of the questions fail in each"] = {"P(A)": .5, "P(B)": .5, "P(A and B together)": 0.0, "product": .25, "sum minus one (always holds)": 0.0}
    # (iii) near-doubles added later: first 20 tools far apart, then a twin for every tool
    e["20 clean tools then 20 twins"] = {"P(20)": 1.0, "P(40)": .5, "square law would promise": 1.0, "why it fails": "the new ones are not drawn like the old ones"}
    # (iv) steepest possible fall
    e["from 90% to 20% the crowd must grow at least by"] = float(np.log(1 / .2) / np.log(1 / .9))
    e["from 90% to 50%"] = float(np.log(2) / np.log(1 / .9)); e["from 99% to 90%"] = float(np.log(1 / .9) / np.log(1 / .99))
    for f in (2, 3, 5, 10, 100):
        t = f ** (-1 / (f - 1)); e["largest possible loss when the crowd grows %d-fold" % f] = float(t - t ** f)
    R["crowd_edges"] = e; print(json.dumps(e, indent=1))

def pool_exact():
    """Theorem 2, a fixed library of N: exact fractions, every crowd enumerated for small N, then thousands of libraries by formula"""
    from math import comb
    n = 0; smallest = F(1)
    def Pr(N, r, M): return F(comb(N - 1 - r, M - 1), comb(N - 1, M - 1)) if N - 1 - r >= M - 1 else F(0)
    for _ in range(60):                                                   # real score tables, all crowds one by one
        N = int(rng.integers(3, 8)); s = rng.integers(0, 6, (N, N))
        for M in range(1, N + 1):
            tot = F(0); cnt = 0
            for q in range(N):
                for c in itertools.combinations([x for x in range(N) if x != q], M - 1): cnt += 1; tot += all(s[q, x] < s[q, q] for x in c)
            r = [int((s[q] >= s[q, q]).sum() - 1) for q in range(N)]; assert tot / cnt == sum(Pr(N, x, M) for x in r) / N; n += 1
    cases = 0; worst = F(1); half = []
    for _ in range(4000):
        N = int(rng.integers(3, 60)); A = int(rng.integers(2, N)); B = int(rng.integers(A + 1, N + 1)); pts = [(Pr(N, r, A), Pr(N, r, B)) for r in range(N)]
        sl = [(pts[i][1] - pts[i + 1][1]) / (pts[i][0] - pts[i + 1][0]) for i in range(N - 1) if pts[i][0] > pts[i + 1][0]]; assert all(a >= b for a, b in zip(sl, sl[1:]))        # convex
        k = int(rng.integers(1, 5)); w = [F(int(x)) for x in rng.integers(1, 9, k)]; w = [x / sum(w) for x in w]; r = [int(x) for x in rng.integers(0, N, k)]; PA = sum(a * pts[x][0] for a, x in zip(w, r)); PB = sum(a * pts[x][1] for a, x in zip(w, r))
        i = next(i for i in range(N - 1) if pts[i + 1][0] <= PA); (x1, y1), (x0, y0) = pts[i], pts[i + 1]; phi = y0 + (y1 - y0) * (PA - x0) / (x1 - x0) if x1 > x0 else y1
        assert PB >= phi, (N, A, B, r); worst = min(worst, PB - phi); cases += 1
    R["pool_exact"] = {"tables with every crowd enumerated, equalities": n, "libraries checked with fractions": cases, "violations": 0, "smallest P(B) - phi(P(A))": float(worst),
                       "one twin for everybody, N = 200: half library, whole library": [float(Pr(200, 1, 100)), float(Pr(200, 1, 200))], "the same twin rate in a huge population, 100 then 199 rivals": [.5, .5 ** 2]}
    print(json.dumps(R["pool_exact"], indent=1))

# ------------------------------------------------------------------ 2. the spectrum law
def spectrum_numbers(s, n, m):
    a, b = n * s, m * s; rho2 = a * b / ((1 + a) * (1 + b))
    return rho2, float(-.5 * np.log1p(-rho2).sum()), float(rho2.sum())

def law_accuracy(rho2, Ms, seed=0):
    from lib import law_accuracy as law
    g = np.random.default_rng(seed); rho = np.sqrt(rho2); q = 1 - rho2; y = g.standard_normal((40000, len(rho))); x = rho * y + np.sqrt(q) * g.standard_normal(y.shape)
    return law(rho2, Ms, seed=seed), -.5 * np.log(q).sum() + ((rho * x * y - .5 * rho2 * (x * x + y * y)) / q).sum(1)

def brute_accuracy(rho2, M, trials, seed):
    g = np.random.default_rng(seed); rho = np.sqrt(rho2); q = 1 - rho2; ok = 0; nq = 400 if M > 200 else 40
    for _ in range(trials):
        x = g.standard_normal((M, len(rho))); w = g.integers(0, M, nq); y = rho * x[w] + np.sqrt(q) * g.standard_normal((nq, len(rho)))
        sc = (y * (rho / q)) @ x.T - .5 * (rho2 / q) @ (x * x).T
        ok += (sc.argmax(1) == w).sum()
    return ok / (trials * nq)

def spectrum():
    from math import erf, sqrt
    Q = lambda z: .5 * (1 - erf(z / sqrt(2)))
    rows = []
    for name, s, n, m in (("flat, 10 directions", np.full(10, 1.), 1, 1), ("falling 1/i, 60 directions", 4 / np.arange(1, 61), 1, 1), ("same, question half as long", 4 / np.arange(1, 61), 1, .5),
                          ("same, read 8 times as much", 4 / np.arange(1, 61), 8, 1), ("falling 1/i^2, 60 directions", 20 / np.arange(1, 61) ** 2., 1, 1)):
        rho2, C, V = spectrum_numbers(s, n, m); Ms = [2, 16, 128, 1024, 8192]
        P, dens = law_accuracy(rho2, Ms, seed=5)
        B = [brute_accuracy(rho2, M, 40 if M > 200 else 1000, 7 + M) for M in Ms]
        lo = [float(max((dens <= np.log(M) - g).mean() - np.exp(-g) for g in np.arange(.2, 8, .2))) for M in Ms]
        hi = [float(np.minimum(1, (M - 1) * np.exp(-dens)).mean()) for M in Ms]
        rows.append({"case": name, "bits": C / np.log(2), "spread (nats^2)": V, "mean and variance of the simulated information": [float(dens.mean()), float(dens.var())], "nats": C, "M": Ms, "accuracy, law": [round(float(x), 4) for x in P],
                     "accuracy, brute force": [round(float(x), 4) for x in B], "back of the envelope": [round(1 - Q((C - np.log(M)) / sqrt(V)), 4) for M in Ms],
                     "mix-up floor and ceiling": [[round(max(0, a), 4), round(b, 4)] for a, b in zip(lo, hi)]})
        print(json.dumps(rows[-1], indent=1), flush=True)
        assert max(abs(x - y) for x, y in zip(P, B)) < .025
    R["spectrum"] = rows
    # half a bit per direction
    worst = 0; bad = 0
    for _ in range(200000):
        s = 10 ** (6 * rng.random() - 3); n = 10 ** (4 * rng.random() - 2); m = 10 ** (4 * rng.random() - 2)
        loss = .5 * np.log2(1 + m * s / (1 + n * s)); cap = .5 * np.log2(1 + m / n); direct = .5 * np.log2(1 + m * s) - .5 * np.log2((1 + n * s) * (1 + m * s) / (1 + (n + m) * s))
        bad += (loss > cap * (1 + 1e-12)) or abs(loss - direct) > 1e-6 * (1 + loss); worst = max(worst, loss / cap)
    # the same identity without any bell curve: C(n,m) = f(n) + f(m) - f(n+m) for looks that are independent given the context
    def H(p): p = p[p > 0]; return float(-(p * np.log2(p)).sum())
    worst_id = 0
    for _ in range(300):
        T, k = int(rng.integers(2, 5)), int(rng.integers(2, 4)); w = rng.dirichlet(np.ones(T)); L = rng.dirichlet(np.ones(k) * .7, T)
        def joint(r):
            J = w[:, None]
            for _ in range(r): J = (J[:, :, None] * L[:, None, :]).reshape(T, -1)
            return J
        f = lambda r: H(joint(r).sum(0)) - sum(w[t] * r * H(L[t]) for t in range(T))
        for n, m in ((1, 1), (2, 1), (1, 3), (2, 2)):
            J = joint(n + m).sum(0).reshape(k ** n, k ** m); I = H(J.sum(1)) + H(J.sum(0)) - H(J.ravel()); worst_id = max(worst_id, abs(I - (f(n) + f(m) - f(n + m))))
    R["half_bit"] = {"cases": 200000, "violations": int(bad), "largest loss divided by its cap": worst, "identity f(n)+f(m)-f(n+m), largest gap in bits": worst_id}
    print(json.dumps(R["half_bit"], indent=1)); assert bad == 0 and worst_id < 1e-9

def shortlist():
    """the right bell is among the K loudest: formula against every crowd of small worlds in fractions, then the k-fold law with random populations"""
    eq = 0; r = np.random.default_rng(7); C = __import__("math").comb
    for _ in range(300):
        S = [[int(x) for x in r.integers(0, 5, 4)] for _ in range(3)]; right = [int(x) for x in r.integers(0, 5, 3)]; W = [F(int(x)) for x in r.integers(1, 6, 4)]; W = [x / sum(W) for x in W]; q = [F(1, 3)] * 3          # three questions, four kinds of strangers with weights W, scores S
        for n in (1, 2, 3):
            for K in range(1, n + 1):
                brute = F(0)
                for t in range(3):
                    for crowd in itertools.product(range(4), repeat=n):
                        if sum(S[t][c] >= right[t] for c in crowd) < K: x = q[t]; x = x * __import__("math").prod([W[c] for c in crowd]); brute += x
                law = F(0)
                for t in range(3): p = sum(W[c] for c in range(4) if S[t][c] >= right[t]); law += q[t] * sum(C(n, j) * p ** j * (1 - p) ** (n - j) for j in range(K))
                assert brute == law; eq += 1
    from scipy.stats import binom
    cases = 40000; n, k = r.integers(1, 41, cases), r.integers(2, 9, cases); K = np.array([int(r.integers(1, x + 1)) for x in n]); p = r.random((cases, 5)) ** r.choice([.3, 1, 4, 12], (cases, 1)); w = r.dirichlet(np.ones(5) * .5, cases); u = (w * binom.cdf(K[:, None] - 1, n[:, None], p)).sum(1); v = (w * binom.cdf(k[:, None] * (K[:, None] - 1), (k * n)[:, None], p)).sum(1); gap = v - u ** k
    R["shortlist"] = {"equalities formula vs every crowd": eq, "random populations": cases, "violations": int((gap < -1e-9).sum()), "smallest P_{k(K-1)+1}(k-fold rivals) - P_K^k": float(gap.min())}; print(json.dumps(R["shortlist"], indent=1)); assert (gap > -1e-9).all()

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"; t = time.time()
    if what in ("crowd", "all"): crowd_exact(); crowd_random(); crowd_edges(); pool_exact()
    if what in ("shortlist", "all"): shortlist()
    if what in ("spectrum", "all"): spectrum()
    f = os.path.dirname(os.path.abspath(__file__)) + "/theory_check.json"; old = json.load(open(f)) if os.path.exists(f) else {}
    old.update(R); json.dump(old, open(f, "w"), indent=1); print("all checks passed,", round(time.time() - t), "s")
