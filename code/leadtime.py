"""End-to-end inventory experiment: does a better size distribution buy
lower inventory cost under a lead time?

Everything else in the paper scores a single quantile of demand *size*.
This experiment puts that quantile inside a periodic-review base-stock
system on the same car-parts series and measures realised holding and
backorder cost.

Model. Monthly review, lead time L, full backlogging. Demand in month t
is zero with probability 1 - p and a positive size otherwise. For a
base-stock policy the cost-minimising order-up-to level is the critical
fractile of demand over the L + 1 months of risk,

    S(rho) = Q_{L+1}(rho),      rho = b / (b + h),

with the unit backorder cost b and holding cost h normalised so
b + h = 1, which puts the cost on the same scale as the pinball loss
used elsewhere in the paper.

Design. Rolling origins in *calendar* time, because the occurrence
process matters here: a training window of TRAIN_W consecutive months,
a test period of TEST_H months and a step of STEP months. Occurrence in
this catalogue declines over the 51 months, so a single long training
window would estimate the arrival rate on stale data; a rolling window
keeps it current, and what drift remains is handled by the oracle-rate
arm below.

Estimation. On each training window:
  * the occurrence rate p is estimated as the share of positive months
    and is *identical for every method*, so the comparison isolates the
    size-distribution estimator;
  * each method fits the positive sizes in the window and is turned into
    a sampler by inverse transform on a logit-spaced quantile grid;
  * Q_{L+1} is obtained by Monte Carlo: DRAWS realisations of the sum of
    L + 1 monthly demands, each a Bernoulli(p) occurrence times a size
    drawn from the fitted distribution. S is rounded up to an integer.

Evaluation. The policy is run forward over the test months on the
series' actual demand, and the realised cost per month recorded.

The `oracle-rate` arm repeats everything with p taken from the test
months, which separates the cost of the arrival model from the cost of
the size model and absorbs the catalogue's downward drift.

    python leadtime.py            -> results/leadtime.pkl
    python leadtime.py --series 8 # smoke test
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import pickle
import time
from multiprocessing import Pool

import numpy as np

from core import all_quantiles, seed_of, METHODS
from application import load, WINDOW, HORIZON, willemain, ses_gamma

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results")

TRAIN_W, TEST_H, STEP = 24, 9, 6     # calendar months
MIN_POS_WINDOW = 8                   # positive months needed to fit
MIN_DISTINCT_WINDOW = 3              # a 3-parameter family needs more than 2
LEADS = (1, 3, 6)
RHOS_LT = np.array([0.75, 0.90, 0.95, 0.99])
GRID = 256                           # logit-spaced points for the sampler
DRAWS = 20000                        # Monte Carlo draws for Q_{L+1}
LT_METHODS = METHODS + ("WSS", "SESG")

# logit-spaced grid: dense in both tails, which is where the compound
# quantile at rho = 0.99 picks up its mass
_z = np.linspace(-1, 1, GRID)
UGRID = 1.0 / (1.0 + np.exp(-6.0 * _z))


def select(rows):
    """The paper's 153-series sample (application.select)."""
    out = []
    for name, s in rows:
        p = s[s > 0]
        if len(p) < 12 or len(np.unique(p)) < 6 or p.max() < 3 * np.median(p):
            continue
        if len(p) < WINDOW + HORIZON:
            continue
        out.append((name, s))
    return out


def calendar_origins(s):
    """(origin index, train months, test months) for one series."""
    out = []
    for t in range(TRAIN_W, len(s) - TEST_H + 1, STEP):
        train, test = s[t - TRAIN_W:t], s[t:t + TEST_H]
        pos = train[train > 0]
        if len(pos) < MIN_POS_WINDOW or (test > 0).sum() < 1:
            continue
        if len(np.unique(pos)) < MIN_DISTINCT_WINDOW:
            continue        # L2 = 0, or a shape that no closed form admits
        out.append((t, train, test))
    return out


def size_grids(train_pos, rng):
    """Each method's quantile function on UGRID (a sampler by inverse
    transform)."""
    _, _, q = all_quantiles(train_pos, UGRID, None, rng)
    q["WSS"] = willemain(train_pos, UGRID, rng)
    q["SESG"] = ses_gamma(train_pos, UGRID)
    return q


def compound_quantile(qgrid, p, lead, rhos, rng):
    """rho-quantile of total demand over lead + 1 months, by Monte Carlo."""
    g = np.asarray(qgrid, float)
    if not np.all(np.isfinite(g)):
        return np.full(len(rhos), np.nan)
    g = np.maximum(np.sort(g), 0.0)
    m = lead + 1
    occ = rng.random((DRAWS, m)) < p
    u = rng.random((DRAWS, m))
    sizes = np.interp(u, UGRID, g)
    return np.quantile((occ * sizes).sum(axis=1), rhos)


def simulate(demand, S, lead, rho):
    """Mean realised cost per month of an order-up-to-S policy with full
    backlogging, started in balance at S."""
    if not np.isfinite(S):
        return np.nan
    h, b = 1.0 - rho, rho
    oh = float(S)                       # on hand
    pipe = np.zeros(lead + 1)           # pipe[0] arrives this month
    back = 0.0
    cost = 0.0
    for d in demand:
        oh += pipe[0]
        pipe[:-1] = pipe[1:]
        pipe[-1] = 0.0
        need = d + back
        ship = min(oh, need)
        oh -= ship
        back = need - ship
        cost += h * oh + b * back
        ip = oh - back + pipe.sum()
        order = max(0.0, S - ip)
        if lead == 0:
            oh += order
        else:
            pipe[lead - 1] += order
    return cost / len(demand)


def one(item):
    name, s = item
    out = []
    for t, train, test in calendar_origins(s):
        tp = train[train > 0]
        rng = np.random.default_rng(seed_of(("leadtime", name, t)))
        rec = dict(series=name, origin=int(t), n_pos_train=int(len(tp)),
                   p_hat=float((train > 0).mean()),
                   p_true=float((test > 0).mean()))
        q = size_grids(tp, rng)
        for arm, p in (("fitted-rate", rec["p_hat"]),
                       ("oracle-rate", rec["p_true"])):
            C = np.full((len(LT_METHODS), len(LEADS), len(RHOS_LT)), np.nan)
            Slev = np.full_like(C, np.nan)
            for mi_, m in enumerate(LT_METHODS):
                for li, lead in enumerate(LEADS):
                    r2 = np.random.default_rng(
                        seed_of(("lt", name, t, m, lead, arm)))
                    S = compound_quantile(q[m], p, lead, RHOS_LT, r2)
                    for ri, rho in enumerate(RHOS_LT):
                        Sv = np.ceil(S[ri]) if np.isfinite(S[ri]) else np.nan
                        Slev[mi_, li, ri] = Sv
                        C[mi_, li, ri] = simulate(test, Sv, lead, rho)
            rec["cost_" + arm] = C
            rec["S_" + arm] = Slev
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", type=int, default=0, help="smoke test size")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 1))
    a = ap.parse_args()
    items = select(load())
    if a.series:
        items = items[: a.series]
    print(f"{len(items)} series, train {TRAIN_W} months, test {TEST_H}, "
          f"step {STEP}, leads {LEADS}", flush=True)
    t0 = time.time()
    recs = []
    with Pool(a.workers) as pool:
        for i, part in enumerate(pool.imap(one, items, chunksize=1), 1):
            recs.extend(part)
            if i % 20 == 0:
                print(f"  {i}/{len(items)} series ({time.time() - t0:.0f}s)",
                      flush=True)
    print(f"{len(items)} series, {len(recs)} series-origin pairs in "
          f"{time.time() - t0:.0f}s", flush=True)
    if not a.series:
        with open(os.path.join(OUT, "leadtime.pkl"), "wb") as fh:
            pickle.dump(dict(methods=LT_METHODS, leads=LEADS, rhos=RHOS_LT,
                             records=recs, train_w=TRAIN_W, test_h=TEST_H,
                             step=STEP, draws=DRAWS, grid=GRID), fh)


if __name__ == "__main__":
    main()
