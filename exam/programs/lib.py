"""Shared pieces: reading the stored states, the map (which directions ring), the exact average over all crowds, the forecasts."""
import glob, os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(_k, "2")
import numpy as np
import models
HERE = os.path.dirname(os.path.abspath(__file__)); WORK = HERE + "/work/"

def squad(name, side):
    """side 'practice' = articles whose number is divisible by 4, 'exam' = all others"""
    out = {k: [] for k in "abq"}; art = []; par = []
    for f in sorted(glob.glob(WORK + "squad_%s_[0-9]*.npz" % name)):
        z = np.load(f); keep = (z["art"] % 4 == 0) if side == "practice" else (z["art"] % 4 != 0)
        for k in "abq": out[k].append(z[k][keep].astype(np.float32))
        art.append(z["art"][keep]); par.append(z["par"][keep])
    return {**{k: np.concatenate(v) for k, v in out.items()}, "art": np.concatenate(art), "par": np.concatenate(par)}

def beaten_by(S, own):
    """S[query, context], own[query] = right context; how many other contexts score at least as high"""
    g = S[np.arange(len(S)), own][:, None]
    return (S >= g).sum(1) - 1

def crowd_curve(r, N, Ms):
    """exact mean over all crowds of M contexts drawn from the N in the pool (no luck of the draw)"""
    from scipy.special import gammaln
    r = np.asarray(r, float); out = []
    for M in Ms:
        a = N - 1 - r; k = M - 1
        with np.errstate(invalid="ignore"):
            l = gammaln(a + 1) - gammaln(np.maximum(a - k, 0) + 1) - gammaln(N) + gammaln(N - k)
        out.append(np.where(a >= k, np.exp(l), 0).mean())
    return np.array(out)

def crowd_each(r, N, M):
    """the same for every question on its own: chance that none of its r rivals is in a random crowd of M (exact)"""
    from scipy.special import gammaln
    r = np.asarray(r, float); a = N - 1 - r; k = M - 1
    with np.errstate(invalid="ignore"): l = gammaln(a + 1) - gammaln(np.maximum(a - k, 0) + 1) - gammaln(N) + gammaln(N - k)
    return np.where(a >= k, np.exp(l), 0)

class Map:
    """The bell map, learned once from practice contexts: directions in which contexts differ much and one context varies little.
    a, b: two looks at each practice context. Works in the space of the first pc principal directions."""
    def __init__(s, a, b, r, pc=192, eps=1e-3):
        s.mu = (a.mean(0) + b.mean(0)) / 2
        X = np.concatenate([a - s.mu, b - s.mu]); w, V = np.linalg.eigh(X.T @ X / len(X)); V = V[:, ::-1][:, :pc]
        x, y = (a - s.mu) @ V, (b - s.mu) @ V
        W = (x - y).T @ (x - y) / (2 * len(x)); W += eps * np.trace(W) / pc * np.eye(pc)      # inside one context
        T = (x.T @ x + y.T @ y) / (2 * len(x))                                                 # everything
        L = np.linalg.inv(np.linalg.cholesky(W)); lam, U = np.linalg.eigh(L @ T @ L.T); U = U[:, ::-1][:, :r]
        s.P = V @ L.T @ U; s.total = lam[::-1][:r]
    def __call__(s, h): return (h - s.mu) @ s.P

def spectrum_of(x, y):
    """two looks in map space -> per direction: correlation of the looks (nothing is fitted to a crowd)"""
    x = x - x.mean(0); y = y - y.mean(0)
    return (x * y).mean(0) / np.sqrt((x * x).mean(0) * (y * y).mean(0))

def info_scores(x, y, rho, sx, sy, mx, my):
    """best doorbell of the bell-curve model: S[query, context] = information between the two looks (nats)"""
    u = (x - mx) / sx; v = (y - my) / sy; q = 1 - rho ** 2
    return (v * (rho / q)) @ u.T - .5 * ((rho ** 2 / q) * v * v).sum(1)[:, None] - .5 * ((rho ** 2 / q) * u * u).sum(1)[None] - .5 * np.log(q).sum()

def stranger_tail(rho2, y, i0):
    """chance that a stranger's bell is at least as loud as i0, given the question y (saddle-point formula of Lugannani and Rice).
    y [N, r] in unit variance, i0 [N]. The log-moment function of a stranger's information is known in closed form."""
    from scipy.special import ndtr
    q = 1 - rho2; a = rho2 / q; b2 = rho2 / q ** 2 * y * y; base = -.5 * np.log(q).sum() - .5 * (a * y * y).sum(1)
    lo = np.full(len(y), -1 / a.max() * (1 - 1e-9)); hi = np.full(len(y), 60.); t = np.ones(len(y))
    for _ in range(60):
        d = 1 + t[:, None] * a
        k1 = base + (-.5 * a / d + b2 * t[:, None] / d - .5 * b2 * a * t[:, None] ** 2 / d ** 2).sum(1)
        k2 = (.5 * a * a / d ** 2 + b2 / d ** 3).sum(1)
        up = k1 < i0; lo = np.where(up, t, lo); hi = np.where(up, hi, t); new = t + (i0 - k1) / k2
        new = np.where((new <= lo) | (new >= hi), (lo + hi) / 2, new)
        if np.max(np.abs(new - t)) < 1e-9: t = new; break
        t = new
    d = 1 + t[:, None] * a; K = t * base + (-.5 * np.log(d) + .5 * b2 * t[:, None] ** 2 / d).sum(1); k2 = (.5 * a * a / d ** 2 + b2 / d ** 3).sum(1)
    w = np.sign(t) * np.sqrt(np.maximum(2 * (t * i0 - K), 0)); u = t * np.sqrt(k2); near = np.abs(w) < 1e-4
    with np.errstate(all="ignore"): p = ndtr(-w) + np.exp(-w * w / 2) / np.sqrt(2 * np.pi) * (1 / u - 1 / w)
    return np.where(near, .5, p).clip(0, 1)

def law_accuracy(rho2, Ms, nq=20000, seed=0):
    """accuracy among M contexts for the best doorbell of the bell-curve model; needs nothing but the correlations of two looks"""
    rho2 = np.asarray(rho2, float); g = np.random.default_rng(seed); rho = np.sqrt(rho2); q = 1 - rho2
    y = g.standard_normal((nq, len(rho2))); x = rho * y + np.sqrt(q) * g.standard_normal(y.shape)
    i0 = -.5 * np.log(q).sum() + ((rho * x * y - .5 * rho2 * (x * x + y * y)) / q).sum(1)
    p = np.minimum(stranger_tail(rho2, y, i0), 1 - 1e-15)
    return np.array([np.exp((M - 1) * np.log1p(-p)).mean() for M in Ms])
