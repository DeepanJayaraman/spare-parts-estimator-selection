"""Analytical crossover predictions (Section 5 of the revision).

For an estimator E of the parameter vector theta, write the decision error
q_hat(rho) - q*(rho) ~ g(rho)' (theta_hat - theta), g = dQ(rho; theta)/dtheta.
With the exact regret identity R(q) = int_{q*}^{q} (F(x) - rho) dx,

    E R_E(rho) ~ (1/2) f(q*) g(rho)' M_E g(rho),   M_E = E[(theta_hat-theta)(.)'],

so the ratio of expected regrets is a ratio of two quadratic forms in g(rho)
and the crossover solves g(rho)' (M_ML - M_LM) g(rho) = 0.

M_E is predicted without simulation from two population functionals:

    M_E = Sigma_E / n + b_E b_E',
    Sigma_E = E_F[IF_E(X) IF_E(X)']                     (asymptotic covariance)
    b_E     = T_E((1-eps) F + eps delta_z) - T_E(F)       (contamination bias)

with eps = k / (n + k) and z the median of the maximum of 1e5 parent draws,
i.e. the extreme injected by the simulation design. IF_LM follows from the
influence functions of the probability-weighted moments,

    IF_{beta_r}(x) = x F(x)^r - (r+1) beta_r + r int_{y >= x} y F(y)^{r-1} dF(y),

pushed through the closed-form map from L-moments to parameters; IF_ML is
I(theta)^{-1} times the score. Only families where ML is regular are
predicted analytically: normal, logistic, Gumbel and GEV (xi = -0.1). The
three-parameter families with an endpoint-dependent support (GPD, gamma
with a = 2, three-parameter lognormal) are nonregular for ML (Smith 1985;
Hill 1963) and are handled semi-analytically in analyse.py.

    python theory.py      -> results/theory_analytic.csv
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

from core import PARENTS, RHOS, N_EXTREME_POOL
from lmomfit.parameters import parameter_estimation
from lmomfit.distributions import _scipy_dist

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results")

# quadrature in logit(u): E_F h(X) = int h(Q(u)) du
T = np.linspace(-16, 16, 64001)
U = special.expit(T)
W = U * (1 - U) * (T[1] - T[0])

ANALYTIC = ("normal", "logistic", "gumbel", "generalized extreme value")
RHO_FINE = np.concatenate([np.linspace(0.5, 0.95, 91), np.linspace(0.951, 0.998, 48)])


# ---------------------------------------------------------- parametrisation
# theta = (loc, scale) or (loc, scale, xi); scipy frozen dist from theta.

def frozen(family, th):
    if family == "normal":
        return stats.norm(loc=th[0], scale=th[1])
    if family == "logistic":
        return stats.logistic(loc=th[0], scale=th[1])
    if family == "gumbel":
        return stats.gumbel_r(loc=th[0], scale=th[1])
    if family == "generalized extreme value":
        return stats.genextreme(c=-th[2], loc=th[0], scale=th[1])
    raise ValueError(family)


def theta0(family):
    d = PARENTS[family]
    th = [d.kwds.get("loc", 0.0), d.kwds.get("scale", 1.0)]
    if family == "generalized extreme value":
        th.append(-d.kwds["c"])
    return np.array(th, float)


def lm_to_theta(family, l1, l2, t3, t4=0.0):
    p = parameter_estimation(np.zeros(3), family, l1, l2, t3, t4)
    d = _scipy_dist(family, p)
    th = [d.kwds.get("loc", 0.0), d.kwds.get("scale", 1.0)]
    if family == "generalized extreme value":
        th.append(-d.kwds["c"])
    return np.array(th, float)


def quantile_gradient(family, th, rhos, h=1e-6):
    g = np.empty((len(rhos), len(th)))
    for j in range(len(th)):
        e = np.zeros(len(th)); e[j] = h
        g[:, j] = (frozen(family, th + e).ppf(rhos)
                   - frozen(family, th - e).ppf(rhos)) / (2 * h)
    return g


# ------------------------------------------------------ L-moment functional

def pop_lmoments(qfun_u):
    """lambda_1..3 of a distribution given its quantile values on U."""
    q = qfun_u
    b = [np.sum(W * q * U ** r) for r in range(3)]
    return b[0], 2 * b[1] - b[0], 6 * b[2] - 6 * b[1] + b[0]


def contaminated_quantiles(d, eps, z):
    """Quantile function of (1-eps) F + eps delta_z on the grid U."""
    Fz = d.cdf(z)
    a, b = (1 - eps) * Fz, (1 - eps) * Fz + eps
    q = np.empty_like(U)
    lo, hi = U < a, U > b
    q[lo] = d.ppf(U[lo] / (1 - eps))
    q[hi] = d.ppf(np.clip((U[hi] - eps) / (1 - eps), 0, 1 - 1e-16))
    q[~(lo | hi)] = z
    return q


def lm_functional(family, d, eps=0.0, z=0.0):
    q = contaminated_quantiles(d, eps, z) if eps > 0 else d.ppf(U)
    l1, l2, l3 = pop_lmoments(q)
    return lm_to_theta(family, l1, l2, l3 / l2)


def lm_influence(family, d, th):
    """IF of the L-moment parameter estimator at the quadrature nodes."""
    x = d.ppf(U)
    F = U
    b = [np.sum(W * x * U ** r) for r in range(3)]
    # tail integrals int_{y >= x} y F(y)^{r-1} dF(y), r = 1, 2
    def tail(r):
        v = W * x * F ** (r - 1)
        return np.cumsum(v[::-1])[::-1]
    ifb = [x - b[0],
           x * F - 2 * b[1] + tail(1),
           x * F ** 2 - 3 * b[2] + 2 * tail(2)]
    ifl = np.vstack([ifb[0],
                     2 * ifb[1] - ifb[0],
                     6 * ifb[2] - 6 * ifb[1] + ifb[0]])            # 3 x N
    lam = np.array([b[0], 2 * b[1] - b[0], 6 * b[2] - 6 * b[1] + b[0]])

    def h(l):
        return lm_to_theta(family, l[0], l[1], l[2] / l[1])
    J = np.empty((len(th), 3))
    for j in range(3):
        e = np.zeros(3); e[j] = 1e-6
        J[:, j] = (h(lam + e) - h(lam - e)) / 2e-6
    return J @ ifl                                                   # p x N


# ---------------------------------------------------------- ML functional

def ml_functional(family, d, th0, eps=0.0, z=0.0):
    x = d.ppf(U)
    def nll(th):
        if th[1] <= 0:
            return np.inf
        fz = frozen(family, th)
        with np.errstate(all="ignore"):
            v = -(1 - eps) * np.sum(W * fz.logpdf(x))
            if eps > 0:
                v -= eps * fz.logpdf(z)
        return v if np.isfinite(v) else np.inf
    r = optimize.minimize(nll, th0, method="Nelder-Mead",
                          options=dict(xatol=1e-10, fatol=1e-12, maxiter=20000))
    return r.x


def ml_influence(family, d, th, h=1e-5):
    x = d.ppf(U)
    s = np.empty((len(th), x.size))
    for j in range(len(th)):
        e = np.zeros(len(th)); e[j] = h
        s[j] = (frozen(family, th + e).logpdf(x)
                - frozen(family, th - e).logpdf(x)) / (2 * h)
    s[:, ~np.isfinite(s).all(axis=0)] = 0.0
    I = (s * W) @ s.T
    return np.linalg.solve(I, s)


# ---------------------------------------------------------------- predict

def predict(family, n, k, rhos=RHO_FINE):
    d = PARENTS[family]
    th = theta0(family)
    g = quantile_gradient(family, th, rhos)
    out = {}
    for name, IF, T_eps in (
            ("LM", lm_influence(family, d, th),
             lambda e, z: lm_functional(family, d, e, z)),
            ("ML", ml_influence(family, d, th),
             lambda e, z: ml_functional(family, d, th, e, z))):
        Sigma = (IF * W) @ IF.T
        M = Sigma / n
        if k:
            eps = k / (n + k)
            z = d.ppf(0.5 ** (1.0 / N_EXTREME_POOL))
            b = T_eps(eps, z) - th
            M = M + np.outer(b, b)
            out[name + "_bias"] = b
        out[name + "_M"] = M
        out[name] = np.einsum("ij,jk,ik->i", g, M, g)
    ratio = out["ML"] / out["LM"]
    return ratio, out


def crossings(rhos, ratio):
    s = np.sign(ratio - 1.0)
    idx = np.where(np.diff(s) != 0)[0]
    xs = []
    for i in idx:
        r0, r1 = ratio[i] - 1, ratio[i + 1] - 1
        xs.append(rhos[i] - r0 * (rhos[i + 1] - rhos[i]) / (r1 - r0))
    return xs


def main():
    rows, curves = [], []
    for fam in ANALYTIC:
        for n in (10, 20, 50):
            for k in (0, 1, 2):
                ratio, out = predict(fam, n, k)
                xs = crossings(RHO_FINE, ratio)
                rows.append(dict(family=fam, n=n, k=k,
                                 ratio_050=ratio[0],
                                 ratio_090=np.interp(0.90, RHO_FINE, ratio),
                                 ratio_099=np.interp(0.99, RHO_FINE, ratio),
                                 crossings=";".join(f"{v:.3f}" for v in xs)))
                for r, v in zip(RHO_FINE, ratio):
                    curves.append(dict(family=fam, n=n, k=k, rho=r, ratio=v))
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "theory_analytic.csv"), index=False)
    pd.DataFrame(curves).to_csv(os.path.join(OUT, "theory_curves.csv"), index=False)


if __name__ == "__main__":
    main()
