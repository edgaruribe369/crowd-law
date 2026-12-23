"""Tries to break the laws in crowd.py. Runs in a few seconds:  python tests/test_crowd.py"""
import itertools
import os
import sys
from fractions import Fraction
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from crowd import accuracy, among_loudest, between, ceiling, error_bar, floor, forecast, how_many, library_floor, lowest, rule, silent, too_steep

rng = np.random.default_rng(0)


def test_formula_equals_enumeration():
    """accuracy() against going through every possible crowd, in small libraries"""
    for _ in range(40):
        n = int(rng.integers(4, 9)); s = rng.normal(size=(n, n)).round(1); rivals = [(s[i] >= s[i, i]).sum() - 1 for i in range(n)]
        for m in range(2, n + 1):
            wins = [all(s[i, j] < s[i, i] for j in crowd) for i in range(n) for crowd in itertools.combinations([j for j in range(n) if j != i], m - 1)]
            assert abs(np.mean(wins) - accuracy(rivals, n, [m])[0]) < 1e-12


def test_floor_holds_for_random_populations():
    """20,000 random populations, any shape, any two sizes"""
    for _ in range(20000):
        k = int(rng.integers(1, 6)); t = rng.random(k) ** rng.choice([.05, .3, 1, 3]); w = rng.dirichlet(np.ones(k)); m0, m, m2 = np.sort(rng.choice(np.arange(2, 300), 3, replace=False)); P = lambda x: float(w @ t ** (x - 1.))
        assert P(m2) >= floor(P(m), int(m), int(m2)) - 1e-12
        if P(m) > 1e-12: assert P(m2) >= floor(P(m), int(m), int(m2), (P(m0), int(m0))) - 1e-9
        assert P(m) - P(2 * m - 1) <= .25 + 1e-12


def test_floor_and_ceiling():
    """5,000 random populations stay between them, and the two extreme populations reach them"""
    for _ in range(5000):
        k = int(rng.integers(1, 6)); t = np.where(rng.random(k) < .2, 1., rng.random(k) ** rng.choice([.02, .1, 1])); w = rng.dirichlet(np.ones(k)); a, b, c = (int(x) for x in np.sort(rng.choice(np.arange(2, 300), 3, replace=False))); P = lambda m: float(w @ t ** (m - 1.))
        if P(b) > 1e-9 and P(a) - P(b) > 1e-9: low, high = between(P(a), a, P(b), b, c); assert low - 1e-9 <= P(c) <= high + 1e-9
    for _ in range(1000):
        a, b, c = (int(x) for x in np.sort(rng.choice(np.arange(2, 300), 3, replace=False))); t, w = .9 + .1 * rng.random(), rng.random()
        for rest, end in ((0, 0), (1, 1)):                                  # the other questions always lose, or never
            P = lambda m: rest * (1 - w) + w * t ** (m - 1.)
            if P(b) > 1e-6 and P(a) - P(b) > 1e-6: assert abs(between(P(a), a, P(b), b, c)[end] - P(c)) < 1e-6


def test_limits_after_measuring():
    """measured with 200 questions per size, the true value lies between floor and ceiling nearly always"""
    ok = []
    for _ in range(300):
        x = rng.random() * .4 + .6; t = rng.beta(40 * x, 40 * (1 - x), 4000) ** .1; a, b = ((t[rng.integers(0, 4000, 200)] ** n > rng.random(200)).mean() for n in (19, 49))
        try: low, high = between(a, 20, b, 50, 200, (200, 200)); ok.append(low <= (t ** 199).mean() <= high)
        except ValueError: ok.append(False)                                 # taken for too steep
    print(f"  inside {100 * np.mean(ok):.1f}%"); assert np.mean(ok) > .95


def test_small_crowds_hide_large_ones():
    """two banks whose accuracies differ by about one point at every size up to 64, and by 73 points at 1,024"""
    one = lambda m: .814 + .186 * (1 - 1 / 40) ** (m - 1); other = lambda m: .978 * (1 - 1 / 417) ** (m - 1) + .022 * (1 - 2 / 5) ** (m - 1)
    assert max(abs(one(m) - other(m)) for m in range(1, 65)) < .0111 and one(1024) > .81 and other(1024) < .09


def test_rule_of_thumb_is_a_possible_crowd():
    """there is a population that follows the rule exactly, at every size: T = exp(-X^2 / (2 K Z^2)), X exponential, Z normal; and the rule never falls below the floor"""
    x, z = rng.exponential(size=10 ** 6), rng.normal(size=10 ** 6)
    for K in (30., 1000.):
        for m in (2, 20, 64, 1000, 20000): assert abs(np.exp(-(m - 1) * x ** 2 / (2 * K * z ** 2)).mean() - 1 / (1 + ((m - 1) / K) ** .5)) < .002
    for _ in range(5000): p = rng.random(); a, b = (int(v) for v in np.sort(rng.choice(np.arange(2, 5000), 2, replace=False))); assert rule(p, a, b) >= floor(p, a, b) - 1e-12


def test_scores_of_a_ranking():
    """the floor also holds for the mean reciprocal rank and for NDCG with one relevant text, 1,000 random populations; with a cutoff at rank 10 it can break"""
    from math import comb
    ways = lambda n, p: np.array([[comb(n, j) * x ** j * (1 - x) ** (n - j) for x in p] for j in range(n + 1)]); worst = 1
    for _ in range(1000):
        n, k = int(rng.integers(1, 30)), int(rng.integers(2, 5)); p = rng.random(3) ** 2; w = rng.dirichlet(np.ones(3)); few, many = ways(n, p) @ w, ways(k * n, p) @ w; r = 1. + np.arange(k * n + 1)
        for f in (1 / r, 1 / np.log2(1 + r)): assert many @ f >= floor(few @ f[:n + 1], n + 1, k * n + 1) - 1e-9
        g = np.where(r <= 10, 1 / r, 0); worst = min(worst, many @ g - (few @ g[:n + 1]) ** k)
    assert worst < 0


def test_library_floor_in_exact_fractions():
    """300 random libraries, exact arithmetic, nothing rounded"""
    from math import comb
    for _ in range(300):
        n = int(rng.integers(5, 60)); a, b = np.sort(rng.choice(np.arange(2, n + 1), 2, replace=False)); a, b = int(a), int(b); rivals = rng.integers(0, int(rng.integers(1, n)), size=n)
        P = lambda m: sum(Fraction(comb(n - 1 - int(r), m - 1), comb(n - 1, m - 1)) if n - 1 - int(r) >= m - 1 else Fraction(0) for r in rivals) / n
        assert float(P(b)) >= library_floor(float(P(a)), a, b, n) - 1e-8


def test_twins():
    """every tool has one twin: half of the library works in half of the cases, the whole library never"""
    half, whole = accuracy([1] * 200, 200, [100, 200]); assert abs(half - 100 / 199) < 1e-12 and whole == 0 and library_floor(half, 100, 200, 200) < 1e-6


def test_forecast_on_a_made_up_population():
    """64 contexts forecast 1,024, for heavy and light tails"""
    for tail in (3, 30):
        d = 40; scale = np.sqrt(tail / rng.chisquare(tail, size=(4096, 1))); x = rng.normal(size=(4096, d)) * scale; y = x + 1.9 * rng.normal(size=x.shape); x /= np.linalg.norm(x, axis=1, keepdims=True); y /= np.linalg.norm(y, axis=1, keepdims=True)
        s = y @ x.T; truth = accuracy((s >= np.diag(s)[:, None]).sum(1) - 1, 4096, [1024])[0]
        guess = np.mean([forecast(s[np.ix_(i, i)], [1024])[0] for i in (rng.choice(4096, 64, replace=False) for _ in range(40))]); print(f"  tail {tail}: truth {truth:.3f}, forecast {guess:.3f}"); assert abs(guess - truth) < .06


def test_short_list():
    """the right one among the k loudest: against a simulation, and the law for f times as many rivals"""
    for p, n, k in ((.02, 60, 1), (.05, 100, 4), (.3, 20, 8), (0., 50, 2)):
        assert abs(among_loudest([p], n, k)[0] - (rng.binomial(n, p, 400000) < k).mean()) < .005
    for _ in range(5000):
        n, k, f = int(rng.integers(1, 40)), int(rng.integers(1, 6)), int(rng.integers(2, 6)); p = rng.random(4) ** 3; w = rng.dirichlet(np.ones(4)); k = min(k, n)
        assert w @ among_loudest(p, f * n, f * (k - 1) + 1) >= (w @ among_loudest(p, n, k)) ** f - 1e-9


def test_silence_can_only_shrink():
    """20,000 judges with any bar and any look-alikes: adding tools never makes them more silent"""
    for _ in range(200):
        base = rng.normal(size=(100, 1)) * rng.random() * 3; loud = base + rng.normal(size=(100, 40)); bar = rng.normal(size=(100, 1)) * 2 + 2; quiet = [(loud[:, :m] < bar).all(1).mean() for m in (1, 2, 5, 10, 40)]
        assert all(b <= a for a, b in zip(quiet, quiet[1:]))
    assert silent(.093, .516, 250, 250) > 5 and silent(.093, .08, 250, 250) < 0


def test_measured_numbers_are_uncertain():
    """90 of 100 may be 83.6% in truth; an ordinary crowd, measured with 100 questions per size, is almost never called too steep; a real cliff is"""
    assert abs(lowest(.9, 100) - .8363) < 1e-4 and abs(lowest(.9, 1000) - .8830) < 1e-4 and lowest(0, 50) == 0
    alarms = []
    for shape in ((40, 1), (8, .5), (2, .2), (400, 4)):
        for _ in range(500): t1, t2 = rng.beta(*shape, 100), rng.beta(*shape, 100); a, b = (rng.random(100) < t1 ** 19).mean(), (rng.random(100) < t2 ** 39).mean(); alarms.append(too_steep(a, b, lambda p: floor(p, 20, 40), 100, 100) > 2)
    print(f"  false alarms {100 * np.mean(alarms):.1f}%"); assert np.mean(alarms) < .05 and too_steep(.95, .60, lambda p: floor(p, 20, 40), 100, 100) > 2


def test_how_many_and_error_bar():
    """the number of contexts lies exactly where the forecast crosses the wanted share, and the error bar is a sensible number"""
    x = rng.normal(size=(64, 30)); s = (x + rng.normal(size=x.shape)) @ x.T
    for wanted in (.9, .5): m = how_many(s, wanted); assert forecast(s, [m])[0] >= wanted > forecast(s, [m + 1])[0]
    e = error_bar(s, [1024])[0]; assert 0 < e < .5


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"): f(); print("ok  ", name)
