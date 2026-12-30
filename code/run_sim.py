"""Run the revision's simulation study.

Three runs share one design (9 parents x n in {10,20,50} x k in {0,1,2}):

    main    200 samples per cell; parametric methods use the family the
            L-moment ratio diagram identifies (the original design)
    known   the same 200 samples per cell; parametric methods fit the
            true family (isolates estimation from identification; used
            to test the crossover theory of Section 5)
    calib   100 fresh samples per cell, independent seeds, identified
            family; used only to calibrate the decision rules of
            Section 7, which are then evaluated on `main`

Each record holds every method's decision q(rho) at the 15 service levels
and, for `known`, the LM and ML parameter estimates.

    python run_sim.py            # all three runs
    python run_sim.py --reps 5   # smoke test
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

from core import (FAMILIES, PARENTS, RHOS, METHODS, seed_of, draw_sample,
                  all_quantiles, lm_fit, ml_fit)
from lmomfit.distributions import _scipy_dist

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results")
NS, KS = (10, 20, 50), (0, 1, 2)


def _params(d):
    """(loc, scale, shape) of a frozen scipy distribution; shape NaN for
    two-parameter families. GEV shape is reported as xi = -c."""
    kw = d.kwds
    loc, scale = kw.get("loc", 0.0), kw.get("scale", 1.0)
    name = d.dist.name
    if name == "genextreme":
        shape = -kw["c"]
    elif name == "genpareto":
        shape = kw["c"]
    elif name == "lognorm":
        shape = kw["s"]
    elif name == "gamma":
        shape = kw["a"]
    else:
        shape = np.nan
    return float(loc), float(scale), float(shape)


def one(task):
    run, fam, n, k, rep = task
    stream = "calib" if run == "calib" else "main"
    x = draw_sample(PARENTS[fam], n, k,
                    np.random.default_rng(seed_of((stream, fam, n, k, rep))))
    rng = np.random.default_rng(seed_of((run, "method", fam, n, k, rep)))
    target = fam if run == "known" else None
    fitted, fell, q = all_quantiles(x, RHOS, target, rng)
    rec = dict(run=run, family=fam, n=n, k=k, rep=rep, fitted=fitted,
               fell_back=fell, q=np.array([q[m] for m in METHODS]))
    if run == "known" and not fell:
        _, p_lm, _ = lm_fit(x, fam)
        rec["par_LM"] = _params(_scipy_dist(fam, p_lm))
        rec["par_ML"] = _params(ml_fit(x, fam, fam, p_lm))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--calib-reps", type=int, default=100)
    ap.add_argument("--runs", default="main,known,calib")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 1))
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for run in a.runs.split(","):
        reps = a.calib_reps if run == "calib" else a.reps
        tasks = [(run, f, n, k, r) for f in FAMILIES for n in NS
                 for k in KS for r in range(reps)]
        t0 = time.time()
        recs = []
        with Pool(a.workers) as pool:
            for i, r in enumerate(pool.imap(one, tasks, chunksize=4), 1):
                recs.append(r)
                if i % 1000 == 0:
                    print(f"{run}: {i}/{len(tasks)} ({time.time() - t0:.0f}s)",
                          flush=True)
        path = os.path.join(OUT, f"sim_{run}.pkl")
        with open(path, "wb") as fh:
            pickle.dump(dict(rhos=RHOS, methods=METHODS, records=recs), fh)
        print(f"{run}: {len(recs)} samples in {time.time() - t0:.0f}s -> {path}",
              flush=True)


if __name__ == "__main__":
    main()
