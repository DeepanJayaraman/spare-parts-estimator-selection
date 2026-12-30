"""Spare-parts application on the public car-parts data (Hyndman 2015;
Godahewa et al. 2021), evaluated with rolling origins.

Selection: series with at least 12 positive months, at least 6 distinct
positive values and a maximum of at least 3 times the median positive
value (the 194-series pool), keeping those long enough for one origin.

Rolling-origin design, on the positive months of each series:
    training window  W = 15 consecutive positive months,
    horizon          H = 5 subsequent positive months,
    origin step      S = 2 positive months.
Each method is fitted on the window and issues a quantile forecast
q(rho); its loss is the mean pinball loss over the H holdout values,

    L(q, rho) = mean_i [ rho (x_i - q)^+ + (1 - rho) (q - x_i)^+ ],

which is the newsvendor cost with c_u + c_o = 1. Losses are stored per
(series, origin) so that tests can be run on series-level means.

Methods: the seven of core.py plus two intermittent-demand standards
applied to demand sizes (WSS: Willemain et al. jittered bootstrap;
SESG: Croston-type smoothing with a gamma size distribution).
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pickle
from multiprocessing import Pool

import numpy as np
from scipy import stats

from core import all_quantiles, seed_of, METHODS

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "car_parts_dataset_without_missing_values.tsf")
OUT = os.path.join(HERE, "..", "results")
RHOS_APP = np.array([0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.925, 0.95])
WINDOW, HORIZON, STEP = 15, 5, 2
APP_METHODS = METHODS + ("WSS", "SESG")


def load():
    rows = []
    with open(DATA) as fh:
        for line in fh:
            if line.startswith("T"):
                name, _, vals = line.strip().split(":", 2)
                rows.append((name, np.array(vals.split(",")[-51:], float)))
    return rows


def select(rows):
    """Series in the pool that support at least one origin."""
    out = []
    for name, s in rows:
        p = s[s > 0]
        if len(p) < 12 or len(np.unique(p)) < 6 or p.max() < 3 * np.median(p):
            continue
        if len(p) < WINDOW + HORIZON:
            continue
        out.append((name, p))
    return out


def origins(p):
    """(train, test) for each rolling origin of one series."""
    return [(p[j:j + WINDOW], p[j + WINDOW:j + WINDOW + HORIZON])
            for j in range(0, len(p) - WINDOW - HORIZON + 1, STEP)]


def willemain(x, rhos, rng, B=5000):
    """Jittered bootstrap of demand sizes (WSS 2004, step 3)."""
    b = rng.choice(x, size=B)
    z = rng.standard_normal(B)
    j = 1 + np.floor(b + z * np.sqrt(b))
    j = np.where(j <= 0, b, j)
    return np.quantile(j, rhos, method="inverted_cdf")


def ses_gamma(x, rhos, alpha=0.1):
    m = x[0]
    for v in x[1:]:
        m = alpha * v + (1 - alpha) * m
    var = max(x.var(ddof=1), 1e-9)
    a, sc = m * m / var, var / m
    return stats.gamma(a=a, scale=sc).ppf(rhos)


def pinball(q, test, rhos):
    """Mean pinball loss of each forecast over the holdout values."""
    d = test[None, None, :] - q[:, :, None]                # methods x rhos x H
    r = rhos[None, :, None]
    return np.mean(r * np.maximum(d, 0) + (1 - r) * np.maximum(-d, 0), axis=2)


def one(item):
    name, p = item
    out = []
    for o, (train, test) in enumerate(origins(p)):
        rng = np.random.default_rng(seed_of(("carparts", name, o)))
        fam, _, q = all_quantiles(train, RHOS_APP, None, rng)
        q["WSS"] = willemain(train, RHOS_APP, rng)
        q["SESG"] = ses_gamma(train, RHOS_APP)
        Q = np.array([q[m] for m in APP_METHODS])
        out.append(dict(series=name, origin=o, fitted=fam, q=Q,
                        loss=pinball(Q, test, RHOS_APP)))
    return out


def main():
    items = select(load())
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        recs = [r for part in pool.map(one, items) for r in part]
    print(f"{len(items)} series, {len(recs)} series-origin pairs", flush=True)
    with open(os.path.join(OUT, "app_carparts.pkl"), "wb") as fh:
        pickle.dump(dict(rhos=RHOS_APP, methods=APP_METHODS, records=recs,
                         window=WINDOW, horizon=HORIZON, step=STEP), fh)


if __name__ == "__main__":
    main()
