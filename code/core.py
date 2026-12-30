"""Core machinery for the revision experiments.

Parents, sampling with injected extremes, exact newsvendor regret against a
known parent, and every estimator compared in the revision:

    LM      closed-form L-moment fit (lmomfit)                    [original]
    ML      maximum likelihood on the same family                 [original]
    GML     penalized / generalized ML (MAP under weak priors;
            Martins-Stedinger prior on the GEV/GPD shape)        [new]
    BAYES   Laplace-approximate posterior predictive quantile     [new]
    OS      operational statistic q = l1 + alpha*l2, alpha tuned
            by parametric bootstrap under the fitted family       [new]
    SAA     sample average approximation, x_(ceil(n rho))         [new]
    HD      Harrell-Davis quantile                                [new]

Regret uses the exact identity (costs normalised so c_u + c_o = 1)

    R(q) = (1 - rho) q + pi(q) - H(rho),   pi(q) = E(X - q)^+,
    H(rho) = (1 - rho) q* + pi(q*),

with the stop-loss transform pi tabulated once per parent.
"""
from __future__ import annotations

import hashlib
import os
import sys
import warnings
from pathlib import Path

# one BLAS thread per worker process: the studies parallelise over samples
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy import optimize, special, stats

# lmomfit: a copy bundled next to this file (replication package) is used
# if present; otherwise the author's working tree.
_HERE = Path(__file__).resolve().parent
if (_HERE / "lmomfit").is_dir():
    sys.path.insert(0, str(_HERE))
else:
    sys.path.insert(0, str(_HERE.parents[2] / "deepan" / "LMomFit" / "python"))

from lmomfit import fit_best, lmom                                   # noqa: E402
from lmomfit.parameters import (parameter_estimation,                 # noqa: E402
                                ParameterEstimationError)
from lmomfit.distributions import _scipy_dist                        # noqa: E402

warnings.filterwarnings("ignore")

FAMILIES = ("uniform", "normal", "exponential", "gumbel", "logistic",
            "generalized extreme value", "generalized pareto",
            "lognormal", "gamma")

# Parents as in the companion benchmark (and the original submission).
PARENTS = {
    "uniform": stats.uniform(loc=0, scale=1),
    "normal": stats.norm(loc=0, scale=1),
    "exponential": stats.expon(loc=0, scale=1),
    "gumbel": stats.gumbel_r(loc=0, scale=1),
    "logistic": stats.logistic(loc=0, scale=1),
    "generalized extreme value": stats.genextreme(c=0.1, loc=0, scale=1),
    "generalized pareto": stats.genpareto(c=0.1, loc=0, scale=1),
    "lognormal": stats.lognorm(s=0.5, loc=0, scale=1),
    "gamma": stats.gamma(a=2.0, loc=0, scale=1),
}

RHOS = np.array([0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.925, 0.95,
                 0.965, 0.975, 0.98, 0.985, 0.99, 0.995])

N_EXTREME_POOL = 100_000
METHODS = ("LM", "ML", "GML", "BAYES", "OS", "SAA", "HD")


def seed_of(key) -> int:
    d = hashlib.blake2b(repr(key).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(d, "big") % (2 ** 32)


# ---------------------------------------------------------------- sampling

def draw_sample(parent, n, k, rng):
    """n regular draws plus k injected extremes, each the maximum of
    1e5 draws from the parent (drawn exactly as Q(V^(1/1e5)))."""
    x = parent.ppf(rng.random(n))
    if k:
        v = rng.random(k)
        x = np.append(x, parent.ppf(v ** (1.0 / N_EXTREME_POOL)))
    return x


# ------------------------------------------------------------------ regret

class RegretTable:
    """Exact newsvendor regret against a known parent."""

    def __init__(self, parent, m=200_001):
        z = np.linspace(-36.0, 36.0, m)
        u = special.expit(z)
        q = np.unique(parent.ppf(u))
        q = q[np.isfinite(q)]
        s = parent.sf(q)
        # pi(q) = int_q^inf S(x) dx, accumulated from the top
        seg = 0.5 * (s[1:] + s[:-1]) * np.diff(q)
        tail = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])
        self.q, self.pi = q, tail
        self.parent = parent

    def stoploss(self, x):
        x = np.asarray(x, dtype=float)
        out = np.interp(x, self.q, self.pi)
        lo = x < self.q[0]
        out[lo] = self.pi[0] + (self.q[0] - x[lo])
        out[x > self.q[-1]] = 0.0
        return out

    def regret(self, qhat, rho):
        """qhat: array (..., len(rho)); rho: array broadcastable."""
        qhat = np.asarray(qhat, dtype=float)
        rho = np.asarray(rho, dtype=float)
        qstar = self.parent.ppf(rho)
        h = (1 - rho) * qstar + self.stoploss(np.atleast_1d(qstar))
        r = (1 - rho) * qhat + self.stoploss(qhat.ravel()).reshape(qhat.shape) - h
        r = np.where(np.isfinite(qhat), np.maximum(r, 0.0), np.inf)
        return r


# -------------------------------------------------------------- estimators

def lm_fit(x, family=None):
    """L-moment fit. family=None: identified by the guarded ratio-diagram
    walk (fit_best). Otherwise the named family; if its closed form is
    undefined for this sample, fall back to fit_best and flag it."""
    if family is None:
        f = fit_best(x)
        return f.distribution, np.asarray(f.parameters), False
    L1, L2, L3, L4 = lmom(x, 4)
    try:
        p = parameter_estimation(x, family, L1, L2, L3 / L2, L4 / L2)
        return family, np.asarray(p), False
    except ParameterEstimationError:
        f = fit_best(x)
        return f.distribution, np.asarray(f.parameters), True


# --- likelihood machinery shared by ML, GML and BAYES ---------------------
# Each family is parametrised by an unconstrained vector phi. Families with
# a lower endpoint at the location (GPD, gamma, lognormal) write the
# location as x_(1) - exp(eta) * l2, so the support always covers the data.

ENDPOINT = {"generalized pareto", "lognormal", "gamma"}
SHAPE_PRIOR_BETA = (9.0, 6.0)   # (xi + 0.5) ~ Beta(9, 6): Martins & Stedinger


class Model:
    def __init__(self, family, x, shape_prior=None):
        self.f = family
        self.shape_prior = shape_prior or SHAPE_PRIOR_BETA
        self.x = np.asarray(x, float)
        self.x1 = self.x.min()
        l = lmom(self.x, 2)
        self.l1, self.l2 = l[0], max(l[1], 1e-12)

    # phi <-> scipy frozen distribution --------------------------------
    def dist(self, phi, bounded_shape=False):
        # phi may be (k,) or (..., k); the last axis indexes parameters,
        # so a batch of draws gives one frozen distribution with array
        # parameters.
        f, p = self.f, np.asarray(phi, float)
        p = [p[..., i] for i in range(p.shape[-1])]
        if f == "normal":
            return stats.norm(loc=p[0], scale=np.exp(p[1]))
        if f == "logistic":
            return stats.logistic(loc=p[0], scale=np.exp(p[1]))
        if f == "gumbel":
            return stats.gumbel_r(loc=p[0], scale=np.exp(p[1]))
        if f == "exponential":
            return stats.expon(loc=0, scale=np.exp(p[0]))
        if f == "uniform":
            return stats.uniform(loc=p[0], scale=np.exp(p[1]))
        xi = (special.expit(p[2]) - 0.5) if bounded_shape else p[2]
        if f == "generalized extreme value":
            return stats.genextreme(c=-xi, loc=p[0], scale=np.exp(p[1]))
        loc = self.x1 - np.exp(p[0]) * self.l2
        if f == "generalized pareto":
            return stats.genpareto(c=xi, loc=loc, scale=np.exp(p[1]))
        if f == "lognormal":   # p = (eta, log sdlog, meanlog)
            return stats.lognorm(s=np.exp(p[1]), loc=loc, scale=np.exp(p[2]))
        if f == "gamma":       # p = (eta, log scale, log shape)
            return stats.gamma(a=np.exp(p[2]), loc=loc, scale=np.exp(p[1]))
        raise ValueError(f)

    def start(self, lm_family, lm_params, bounded_shape=False):
        """phi from the L-moment estimate (same family) or a moment guess."""
        f, x, l1, l2 = self.f, self.x, self.l1, self.l2
        if f == lm_family:
            d = _scipy_dist(f, lm_params)
        else:
            d = None
        if f in ("normal", "logistic", "gumbel"):
            if d is not None:
                loc, sc = d.kwds.get("loc", 0.0), d.kwds.get("scale", 1.0)
                return np.array([loc, np.log(sc)])
            return np.array([l1, np.log(l2)])
        if f == "exponential":
            return np.array([np.log(max(l1, 1e-9))])
        if f == "uniform":
            return np.array([x.min(), np.log(np.ptp(x) + 1e-12)])
        if f == "generalized extreme value":
            if d is not None:
                xi, loc, sc = -d.kwds["c"], d.kwds["loc"], d.kwds["scale"]
            else:
                xi, loc, sc = 0.0, l1 - 0.5772 * l2 / np.log(2), l2 / np.log(2)
            xi = np.clip(xi, -0.45, 0.45)
            s3 = special.logit(xi + 0.5) if bounded_shape else xi
            ph = np.array([loc, np.log(sc), s3])
            if not np.isfinite(self.nll(ph, bounded_shape)):
                ph = np.array([l1 - 0.5772 * l2 / np.log(2),
                               np.log(l2 / np.log(2)),
                               special.logit(0.5) if bounded_shape else 0.0])
            return ph
        # endpoint families
        if d is not None:
            loc = d.kwds.get("loc", self.x1 - 0.1 * l2)
        else:
            loc = self.x1 - 0.1 * l2
        gap = max(self.x1 - loc, 0.01 * l2)
        eta = np.log(gap / l2)
        if f == "generalized pareto":
            if d is not None:
                xi, sc = d.kwds["c"], d.kwds["scale"]
            else:
                xi, sc = 0.0, l1 - self.x1 + gap
            xi = np.clip(xi, -0.45, 0.45)
            s3 = special.logit(xi + 0.5) if bounded_shape else xi
            return np.array([eta, np.log(max(sc, 1e-6)), s3])
        if f == "lognormal":
            if d is not None:
                s, sc = d.kwds["s"], d.kwds["scale"]
            else:
                y = np.log(x - self.x1 + gap)
                s, sc = max(y.std(), 0.05), np.exp(y.mean())
            return np.array([eta, np.log(s), np.log(sc)])
        if f == "gamma":
            if d is not None:
                a, sc = d.kwds["a"], d.kwds["scale"]
            else:
                m, v = (x - self.x1 + gap).mean(), x.var() + 1e-12
                a, sc = m * m / v, v / m
            return np.array([eta, np.log(max(sc, 1e-6)), np.log(max(a, 1e-3))])
        raise ValueError(f)

    def nll(self, phi, bounded_shape=False):
        """Negative log-likelihood in closed form (numpy only: freezing a
        scipy distribution per evaluation dominated the run time).
        Agrees with scipy's logpdf to rounding; see test_core.py."""
        f, p, x = self.f, phi, self.x
        with np.errstate(all="ignore"):
            if f in ("normal", "logistic", "gumbel"):
                s = np.exp(p[1]); y = (x - p[0]) / s
                if f == "normal":
                    lp = -0.5 * y * y - 0.5 * np.log(2 * np.pi)
                elif f == "logistic":
                    lp = -y - 2 * np.log1p(np.exp(-y))
                else:
                    lp = -y - np.exp(-y)
                v = -(lp.sum() - x.size * np.log(s))
            elif f == "exponential":
                s = np.exp(p[0])
                v = x.sum() / s + x.size * np.log(s) if x.min() >= 0 else np.inf
            elif f == "uniform":
                lo, s = p[0], np.exp(p[1])
                v = x.size * np.log(s) if (x.min() >= lo and x.max() <= lo + s) else np.inf
            else:
                xi = (special.expit(p[2]) - 0.5) if bounded_shape else p[2]
                if f == "generalized extreme value":
                    s = np.exp(p[1]); y = (x - p[0]) / s
                    if abs(xi) < 1e-8:
                        lp = -y - np.exp(-y)
                    else:
                        t = 1 + xi * y
                        if t.min() <= 0:
                            return np.inf
                        lt = np.log(t)
                        lp = -(1 + 1 / xi) * lt - np.exp(-lt / xi)
                    v = -(lp.sum() - x.size * np.log(s))
                else:
                    y0 = x - (self.x1 - np.exp(p[0]) * self.l2)   # > 0
                    if f == "generalized pareto":
                        s = np.exp(p[1]); y = y0 / s
                        if abs(xi) < 1e-8:
                            lp = -y
                        else:
                            t = 1 + xi * y
                            if t.min() <= 0:
                                return np.inf
                            lp = -(1 + 1 / xi) * np.log(t)
                        v = -(lp.sum() - x.size * np.log(s))
                    elif f == "lognormal":
                        sd, m = np.exp(p[1]), p[2]
                        ly = np.log(y0)
                        lp = (-ly - np.log(sd) - 0.5 * np.log(2 * np.pi)
                              - (ly - m) ** 2 / (2 * sd * sd))
                        v = -lp.sum()
                    elif f == "gamma":
                        sc, a = np.exp(p[1]), np.exp(p[2])
                        y = y0 / sc
                        lp = (a - 1) * np.log(y) - y - special.gammaln(a) - np.log(sc)
                        v = -lp.sum()
                    else:
                        raise ValueError(f)
        return v if np.isfinite(v) else np.inf

    def neg_log_prior(self, phi):
        """Weakly informative priors (in phi, Jacobians included)."""
        f, p = self.f, phi
        lp = 0.0
        if f in ENDPOINT:
            lp += 0.5 * (p[0] / 2.0) ** 2            # eta ~ N(0, 2^2)
        if f in ("generalized extreme value", "generalized pareto"):
            u = special.expit(p[2])                   # u = xi + 0.5
            a, b = self.shape_prior
            lp -= (a - 1) * np.log(u) + (b - 1) * np.log1p(-u)
            lp -= np.log(u) + np.log1p(-u)            # Jacobian du/dphi
        if f == "gamma":
            lp += 0.5 * (p[2] / 1.5) ** 2             # log shape ~ N(0, 1.5^2)
        if f == "lognormal":
            lp += 0.5 * (p[1] / 1.5) ** 2             # log sdlog ~ N(0, 1.5^2)
        return lp

    def bounded(self):
        return self.f in ("generalized extreme value", "generalized pareto")

    def neg_log_post(self, phi):
        return self.nll(phi, self.bounded()) + self.neg_log_prior(phi)


def _minimize(fun, x0):
    best = optimize.minimize(fun, x0, method="Nelder-Mead",
                             options=dict(maxiter=4000, xatol=1e-7, fatol=1e-9))
    # one restart from the optimum guards against premature termination
    again = optimize.minimize(fun, best.x, method="Nelder-Mead",
                              options=dict(maxiter=4000, xatol=1e-8, fatol=1e-10))
    return again if again.fun <= best.fun else best


def ml_fit(x, family, lm_family, lm_params):
    m = Model(family, x)
    if family == "normal":
        return stats.norm(loc=x.mean(), scale=x.std())
    if family == "uniform":
        return stats.uniform(loc=x.min(), scale=np.ptp(x))
    if family == "exponential":
        return stats.expon(loc=0, scale=max(x.mean(), 1e-12))
    r = _minimize(m.nll, m.start(lm_family, lm_params))
    return m.dist(r.x)


def _hessian(fun, x, h=None):
    x = np.asarray(x, float)
    k = x.size
    h = 1e-3 * np.maximum(np.abs(x), 1.0) if h is None else h
    H = np.empty((k, k))
    f0 = fun(x)
    for i in range(k):
        for j in range(i, k):
            ei, ej = np.zeros(k), np.zeros(k)
            ei[i], ej[j] = h[i], h[j]
            if i == j:
                v = (fun(x + ei) - 2 * f0 + fun(x - ei)) / h[i] ** 2
            else:
                v = (fun(x + ei + ej) - fun(x + ei - ej)
                     - fun(x - ei + ej) + fun(x - ei - ej)) / (4 * h[i] * h[j])
            H[i, j] = H[j, i] = v
    return H


def bayes_fit(x, family, lm_family, lm_params, rhos, rng, draws=300):
    """MAP plug-in quantiles (GML) and Laplace posterior-predictive
    quantiles (BAYES). Uniform: flat-prior posterior is degenerate at the
    order statistics, so both return the ML fit."""
    if family == "uniform":
        d = stats.uniform(loc=x.min(), scale=np.ptp(x))
        q = d.ppf(rhos)
        return q, q
    m = Model(family, x)
    bnd = m.bounded()
    r = _minimize(m.neg_log_post, m.start(lm_family, lm_params, bnd))
    mode = r.x
    q_map = m.dist(mode, bnd).ppf(rhos)
    H = _hessian(m.neg_log_post, mode)
    if not np.all(np.isfinite(H)):
        return q_map, q_map
    w, V = np.linalg.eigh(0.5 * (H + H.T))
    w = np.maximum(w, 1e-6 * max(w.max(), 1.0))
    cov = (V / w) @ V.T
    phis = rng.multivariate_normal(mode, cov, size=draws)
    # component quantiles bracket the mixture quantile
    with np.errstate(all="ignore"):
        cq = m.dist(phis[:, None, :], bnd).ppf(rhos[None, :])   # draws x R
    ok = np.all(np.isfinite(cq), axis=1)
    if ok.sum() < 20:
        return q_map, q_map
    mix = m.dist(phis[ok][:, None, :], bnd)
    cq = cq[ok]
    lo, hi = cq.min(axis=0), cq.max(axis=0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        with np.errstate(all="ignore"):
            F = np.nanmean(mix.cdf(mid[None, :]), axis=0)
        below = F < rhos
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return q_map, 0.5 * (lo + hi)


def gml_quantiles(x, family, lm_family, lm_params, rhos, shape_prior):
    """MAP plug-in quantiles under an alternative shape prior (sensitivity)."""
    if family == "uniform":
        return stats.uniform(loc=x.min(), scale=np.ptp(x)).ppf(rhos)
    m = Model(family, x, shape_prior)
    bnd = m.bounded()
    r = _minimize(m.neg_log_post, m.start(lm_family, lm_params, bnd))
    return m.dist(r.x, bnd).ppf(rhos)


def _stoploss_from_grid(xs_sorted, csum, q):
    """pi(q) for the discrete uniform distribution on xs_sorted."""
    M = xs_sorted.size
    idx = np.searchsorted(xs_sorted, q, side="right")
    tail_sum = csum[-1] - np.concatenate([[0.0], csum])[idx]
    return (tail_sum - q * (M - idx)) / M


def os_fit(x, lm_family, lm_params, rhos, rng, B=400, M=4000):
    """Operational statistic q = l1 + alpha(rho) * l2. The rule is location-
    and scale-equivariant, so alpha depends only on the family and shape;
    it is tuned per sample by parametric bootstrap from the fitted
    L-moment distribution (the plug-in operational statistic)."""
    d = _scipy_dist(lm_family, lm_params)
    n = x.size
    xs = np.sort(d.ppf((np.arange(M) + 0.5) / M))
    csum = np.cumsum(xs)
    boot = d.ppf(rng.random((B, n)))
    boot.sort(axis=1)
    i = np.arange(n)
    b1 = boot.mean(axis=1)
    b2 = 2.0 * (boot * i).sum(axis=1) / (n * (n - 1)) - b1   # l2 = 2 b1 - b0
    l = lmom(x, 2)
    out = np.empty(len(rhos))
    for j, rho in enumerate(rhos):
        def cost(a):
            q = b1 + a * b2
            return np.mean((1 - rho) * q + _stoploss_from_grid(xs, csum, q))
        qd = d.ppf(rho)
        a0 = (qd - d.mean()) / max(np.mean(b2), 1e-12) if np.isfinite(d.mean()) else 0.0
        res = optimize.minimize_scalar(cost, bracket=(a0 - 1.0, a0 + 1.0))
        out[j] = l[0] + res.x * l[1]
    return out


def saa(x, rhos):
    xs = np.sort(x)
    n = xs.size
    idx = np.clip(np.ceil(n * rhos).astype(int) - 1, 0, n - 1)
    return xs[idx]


def harrell_davis(x, rhos):
    xs = np.sort(x)
    n = xs.size
    grid = np.arange(n + 1) / n
    out = np.empty(len(rhos))
    for j, p in enumerate(rhos):
        a, b = (n + 1) * p, (n + 1) * (1 - p)
        w = np.diff(stats.beta.cdf(grid, a, b))
        out[j] = w @ xs
    return out


def all_quantiles(x, rhos, family, rng):
    """Every method's decision q(rho) on one sample.

    family=None: parametric methods use the family identified by the
    L-moment ratio diagram (the original design). Otherwise they all use
    the named family (the known-family arm)."""
    fam, p_lm, fell = lm_fit(x, family)
    fit_fam = fam if family is None else family
    d_lm = _scipy_dist(fam, p_lm)
    q = {"LM": d_lm.ppf(rhos)}
    q["ML"] = ml_fit(x, fit_fam, fam, p_lm).ppf(rhos)
    q["GML"], q["BAYES"] = bayes_fit(x, fit_fam, fam, p_lm, rhos, rng)
    q["OS"] = os_fit(x, fam, p_lm, rhos, rng)
    q["SAA"] = saa(x, rhos)
    q["HD"] = harrell_davis(x, rhos)
    return fam, fell, q
