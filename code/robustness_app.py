"""Robustness of the car-parts application.

Three questions a referee is entitled to ask of a 153-series sample drawn
from a 2,674-series catalogue.

  1. Does the result depend on the selection thresholds? Every method is
     refitted once on the widest pool (run_app_sens.py, 509 series) and
     each variant below is a subset of those records, so the comparison is
     on identical fits and identical seeds.
  2. How precise are the reported improvements? Percentile bootstrap
     intervals over series, which are the unit of analysis.
  3. Is the improvement carried by a few series? Win rates at every
     service level, and the improvement recomputed after discarding the
     decile of series that gains most.

    python robustness_app.py  -> results/t_app_thresholds.csv
                                 results/t_app_ci.csv
"""
from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd
from scipy import stats

from analyse import RES, cv_rule, APP_RULE_SET
from application import load, WINDOW, HORIZON

REPORT = (0.50, 0.70, 0.90, 0.95)
SERIES_POS = {}            # series name -> positive demand vector


def pos_vectors():
    if not SERIES_POS:
        for name, s in load():
            SERIES_POS[name] = s[s > 0]
    return SERIES_POS


def qualifies(name, min_pos, min_distinct, extreme, min_len):
    p = pos_vectors()[name]
    if len(p) < min_pos or len(np.unique(p)) < min_distinct:
        return False
    if extreme is not None and p.max() < extreme * np.median(p):
        return False
    return len(p) >= min_len


def series_matrix(recs, methods, rhos, keep):
    """Series-level median loss, with the cross-validated rule appended."""
    sel = [r for r in recs if r["series"] in keep]
    L = np.array([r["loss"] for r in sel])
    names = np.array([r["series"] for r in sel])
    cv = cv_rule(L, methods, rhos, list(names))
    L = np.concatenate([L, cv[:, None, :]], axis=1)
    uniq = np.unique(names)
    S = np.stack([np.nanmedian(L[names == n], axis=0) for n in uniq])
    return S, list(methods) + ["SEL-cv"], uniq


def ratios(S, methods, rhos, a=None):
    a = methods.index("LM") if a is None else a
    out = {}
    for m in methods:
        k = methods.index(m)
        out[m] = [np.median(S[:, k, j]) / np.median(S[:, a, j])
                  for j in range(len(rhos))]
    return out


def boot_ci(S, methods, rhos, B=2000, seed=19):
    """Percentile interval for the median-loss ratio to the L-moment fit,
    resampling series."""
    rng = np.random.default_rng(seed)
    a = methods.index("LM")
    N = S.shape[0]
    idx = rng.integers(0, N, (B, N))
    rows = []
    for m in methods:
        k = methods.index(m)
        for j, r in enumerate(rhos):
            point = np.median(S[:, k, j]) / np.median(S[:, a, j])
            bs = np.empty(B)
            for i in range(B):
                s = S[idx[i]]
                bs[i] = np.median(s[:, k, j]) / np.median(s[:, a, j])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rows.append(dict(method=m, rho=round(float(r), 4), ratio=point,
                             lo=lo, hi=hi, se=bs.std(ddof=1),
                             beats_LM=(S[:, k, j] < S[:, a, j]).mean()))
    return pd.DataFrame(rows)


def main():
    with open(os.path.join(RES, "app_sens.pkl"), "rb") as fh:
        d = pickle.load(fh)
    with open(os.path.join(RES, "app_carparts.pkl"), "rb") as fh:
        base = pickle.load(fh)
    rhos, methods, recs = d["rhos"], list(d["methods"]), d["records"]

    # ------------------------------------------- 1. reproduction check
    key = lambda r: (r["series"], r["origin"])
    wide = {key(r): r for r in recs}
    worst, n_chk = 0.0, 0
    for r in base["records"]:
        w = wide.get(key(r))
        assert w is not None, key(r)
        worst = max(worst, np.nanmax(np.abs(np.asarray(r["loss"])
                                            - np.asarray(w["loss"]))))
        n_chk += 1
    print("reproduction: %d base origins found in the wide run, "
          "largest loss difference %.2e" % (n_chk, worst))

    VARIANTS = [
        ("base (paper): 12 pos, 6 distinct, max>=3x med, 20 pos", 12, 6, 3.0, 20),
        ("no extreme filter", 12, 6, None, 20),
        ("max >= 4x median", 12, 6, 4.0, 20),
        ("max >= 5x median", 12, 6, 5.0, 20),
        (">= 4 distinct positive values", 12, 4, None, 20),
        (">= 5 distinct positive values", 12, 5, None, 20),
        (">= 25 positive months", 12, 6, 3.0, 25),
        (">= 30 positive months", 12, 6, 3.0, 30),
    ]
    rows = []
    for label, mp, md, ex, ml in VARIANTS:
        keep = {n for n in pos_vectors() if qualifies(n, mp, md, ex, ml)}
        keep &= {r["series"] for r in recs}
        S, meth, uniq = series_matrix(recs, methods, rhos, keep)
        rat = ratios(S, meth, rhos)
        for m in meth:
            for j, r in enumerate(rhos):
                rows.append(dict(variant=label, n_series=len(uniq), method=m,
                                 rho=round(float(r), 4), ratio=rat[m][j]))
        print("  %-54s %4d series" % (label, len(uniq)))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(RES, "t_app_thresholds.csv"), index=False)

    print("\nmedian loss relative to the L-moment fit, by selection variant")
    for m in ("GML", "BAYES", "SAA", "SESG", "SEL-cv"):
        p = t[(t.method == m) & (t.rho.isin(REPORT))].pivot(
            index="variant", columns="rho", values="ratio")
        print("\n  %s" % m)
        print(p.reindex([v[0] for v in VARIANTS]).round(3).to_string())

    # ------------------------------------------- 2. bootstrap intervals
    keep = {n for n in pos_vectors() if qualifies(n, 12, 6, 3.0, 20)}
    keep &= {r["series"] for r in recs}
    S, meth, uniq = series_matrix(recs, methods, rhos, keep)
    ci = boot_ci(S, meth, rhos)
    ci.to_csv(os.path.join(RES, "t_app_ci.csv"), index=False)
    print("\n95%% percentile bootstrap intervals over %d series "
          "(ratio to L-moments)" % len(uniq))
    for m in ("GML", "BAYES", "OS", "SESG", "HD", "SEL-cv"):
        s = ci[(ci.method == m) & (ci.rho.isin(REPORT))]
        print("  %-8s " % m + "   ".join(
            "rho %.2f: %.2f [%.2f, %.2f] win %.0f%%"
            % (r.rho, r.ratio, r.lo, r.hi, 100 * r.beats_LM)
            for r in s.itertuples()))

    # ------------------------------------------- 3. concentration
    a, k = meth.index("LM"), meth.index("SEL-cv")
    print("\nis the rule's gain carried by a few series?")
    for j, r in enumerate(rhos):
        if r not in REPORT:
            continue
        gain = S[:, a, j] - S[:, k, j]                 # positive = rule better
        order = np.argsort(gain)[::-1]
        drop = order[: max(1, len(order) // 10)]
        keep_i = np.setdiff1d(np.arange(len(order)), drop)
        full = np.median(S[:, k, j]) / np.median(S[:, a, j])
        trim = (np.median(S[keep_i, k, j]) / np.median(S[keep_i, a, j]))
        print("   rho %.2f: all series %.3f, after dropping the top decile "
              "of gains %.3f, win rate %.0f%%"
              % (r, full, trim, 100 * (S[:, k, j] < S[:, a, j]).mean()))


if __name__ == "__main__":
    main()
