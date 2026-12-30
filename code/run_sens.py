"""Prior sensitivity for penalized ML: the shape prior recentred at zero,
(xi + 0.5) ~ Beta(6, 6), on exactly the samples of the main and known runs.

    python run_sens.py   -> results/sens_gml0.pkl
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pickle
import time
from multiprocessing import Pool

import numpy as np

from core import (FAMILIES, PARENTS, RHOS, seed_of, draw_sample, lm_fit,
                  gml_quantiles)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results")
NEUTRAL = (6.0, 6.0)


def one(task):
    run, fam, n, k, rep = task
    x = draw_sample(PARENTS[fam], n, k,
                    np.random.default_rng(seed_of(("main", fam, n, k, rep))))
    target = fam if run == "known" else None
    fitted, p_lm, _ = lm_fit(x, target)
    fit_fam = fitted if target is None else target
    return gml_quantiles(x, fit_fam, fitted, p_lm, RHOS, NEUTRAL)


def main():
    out = {}
    for run in ("main", "known"):
        tasks = [(run, f, n, k, r) for f in FAMILIES for n in (10, 20, 50)
                 for k in (0, 1, 2) for r in range(200)]
        t0 = time.time()
        with Pool(max(1, os.cpu_count() - 1)) as pool:
            out[run] = np.array(pool.map(one, tasks, chunksize=8))
        print(run, f"{time.time() - t0:.0f}s", flush=True)
    with open(os.path.join(OUT, "sens_gml0.pkl"), "wb") as fh:
        pickle.dump(out, fh)


if __name__ == "__main__":
    main()
