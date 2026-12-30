"""Implementation sensitivity of maximum likelihood: scipy's generic
`rv_continuous.fit` (all parameters free, scipy's own starting values) on
exactly the samples of the main run, fitting the identified family.

    python run_naive_ml.py   -> results/naive_ml.pkl
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pickle
import time
import warnings
from multiprocessing import Pool

import numpy as np
from scipy import stats

from core import FAMILIES, PARENTS, RHOS, seed_of, draw_sample, lm_fit

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results")
SCIPY = {"uniform": stats.uniform, "normal": stats.norm,
         "exponential": stats.expon, "gumbel": stats.gumbel_r,
         "logistic": stats.logistic,
         "generalized extreme value": stats.genextreme,
         "generalized pareto": stats.genpareto, "lognormal": stats.lognorm,
         "gamma": stats.gamma}


def one(task):
    fam, n, k, rep = task
    warnings.filterwarnings("ignore")
    x = draw_sample(PARENTS[fam], n, k,
                    np.random.default_rng(seed_of(("main", fam, n, k, rep))))
    fitted, _, _ = lm_fit(x, None)
    dist = SCIPY[fitted]
    try:
        p = dist.fit(x, floc=0) if fitted == "exponential" else dist.fit(x)
        q = dist(*p).ppf(RHOS)
    except Exception:
        q = np.full(len(RHOS), np.nan)
    return q


def main():
    tasks = [(f, n, k, r) for f in FAMILIES for n in (10, 20, 50)
             for k in (0, 1, 2) for r in range(200)]
    t0 = time.time()
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        Q = np.array(pool.map(one, tasks, chunksize=8))
    print(f"{time.time() - t0:.0f}s", flush=True)
    with open(os.path.join(OUT, "naive_ml.pkl"), "wb") as fh:
        pickle.dump(Q, fh)


if __name__ == "__main__":
    main()
