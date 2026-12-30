"""Sample-selection sensitivity for the car-parts application.

The paper's sample is defined by three filters on each series (at least 12
positive months, at least 6 distinct positive values, a maximum of at least
3 times the median positive value) and the length needed for one rolling
origin. This script fits every method on the *widest* pool those filters
are varied over,

    >= 12 positive months, >= 4 distinct positive values, no extreme
    filter, >= 20 positive months,

so that every tighter variant reported in the paper is a subset of these
records and needs no refitting. Seeds depend only on (series name, origin),
so the 153 series of the main sample reproduce bit-for-bit here.

    python run_app_sens.py      -> results/app_sens.pkl
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pickle
import time
from multiprocessing import Pool

import numpy as np

from application import (load, one, origins, RHOS_APP, APP_METHODS,
                         WINDOW, HORIZON, STEP)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results")

MIN_POS, MIN_DISTINCT = 12, 4          # widest pool the paper varies over


def select_wide(rows):
    out = []
    for name, s in rows:
        p = s[s > 0]
        if len(p) < MIN_POS or len(np.unique(p)) < MIN_DISTINCT:
            continue
        if len(p) < WINDOW + HORIZON:
            continue
        out.append((name, p))
    return out


def main():
    items = select_wide(load())
    print(f"{len(items)} series in the widest pool", flush=True)
    t0 = time.time()
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        recs = []
        for i, part in enumerate(pool.imap(one, items, chunksize=2), 1):
            recs.extend(part)
            if i % 25 == 0:
                print(f"  {i}/{len(items)} series ({time.time() - t0:.0f}s)",
                      flush=True)
    print(f"{len(items)} series, {len(recs)} series-origin pairs in "
          f"{time.time() - t0:.0f}s", flush=True)
    with open(os.path.join(OUT, "app_sens.pkl"), "wb") as fh:
        pickle.dump(dict(rhos=RHOS_APP, methods=APP_METHODS, records=recs,
                         window=WINDOW, horizon=HORIZON, step=STEP,
                         min_pos=MIN_POS, min_distinct=MIN_DISTINCT), fh)


if __name__ == "__main__":
    main()
