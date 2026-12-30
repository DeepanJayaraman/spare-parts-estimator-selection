"""Analysis of the end-to-end inventory experiment (leadtime.py).

Origins of one series overlap, so costs are first averaged within a
series by the median over its origins and the series is the unit of
analysis, as in Section 9.

Reports, for each lead time and cost ratio:
  * median realised cost per month relative to the L-moment fit, with a
    percentile bootstrap interval over series, the win rate and a paired
    Wilcoxon test with Holm's correction over all comparisons;
  * the cross-validated selection rule, calibrated on series the
    evaluation does not use;
  * a decomposition into the part of the cost attributable to the
    arrival model and the part attributable to the size estimator,
    using the oracle-rate arm.

    python leadtime_analyse.py  -> results/t_leadtime.csv
                                   results/t_leadtime_ci.csv
                                   results/t_leadtime_decomp.csv
"""
from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
RULE_SET = ("LM", "ML", "GML", "BAYES", "OS", "SAA", "HD", "SESG", "WSS")


def to_series(recs, key):
    """Series-level median over the origins of each series."""
    names = sorted({r["series"] for r in recs})
    out = []
    for n in names:
        a = np.array([r[key] for r in recs if r["series"] == n])
        out.append(np.nanmedian(a, axis=0))
    return np.array(out), names


def cv_rule(C, methods, B=500, seed=23):
    """Rule calibrated by repeated halving of the series: the method with
    the lowest mean cost on the calibration half, applied to the other."""
    rng = np.random.default_rng(seed)
    idx = [methods.index(m) for m in RULE_SET]
    n = C.shape[0]
    acc = np.zeros(C.shape[0:1] + C.shape[2:])
    cnt = np.zeros(n)
    for _ in range(B):
        cal = np.zeros(n, bool)
        cal[rng.permutation(n)[: n // 2]] = True
        with np.errstate(invalid="ignore"):
            mcal = np.nanmean(C[cal][:, idx], axis=0)       # rule x lead x rho
        pick = np.nanargmin(np.where(np.isfinite(mcal), mcal, np.inf), axis=0)
        sel = np.take_along_axis(
            C[~cal][:, idx], pick[None, None, :, :], axis=1)[:, 0]
        acc[~cal] += np.nan_to_num(sel)
        cnt[~cal] += 1
    return acc / np.maximum(cnt, 1)[:, None, None]


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    v = p[ok]
    order = np.argsort(v)
    adj = np.empty_like(v)
    run = 0.0
    for i, o in enumerate(order):
        run = max(run, min(1.0, (len(v) - i) * v[o]))
        adj[o] = run
    out[ok] = adj
    return out


def main():
    with open(os.path.join(RES, "leadtime.pkl"), "rb") as fh:
        d = pickle.load(fh)
    methods, leads, rhos = list(d["methods"]), d["leads"], d["rhos"]
    recs = d["records"]
    print("%d series-origin pairs, train %d months, test %d, step %d"
          % (len(recs), d["train_w"], d["test_h"], d["step"]))
    print("occurrence rate: window median %.3f, test median %.3f "
          "(median drift %+.3f)"
          % (np.median([r["p_hat"] for r in recs]),
             np.median([r["p_true"] for r in recs]),
             np.median([r["p_true"] - r["p_hat"] for r in recs])))
    print("positive months in the window: median %d (min %d, max %d)"
          % (np.median([r["n_pos_train"] for r in recs]),
             min(r["n_pos_train"] for r in recs),
             max(r["n_pos_train"] for r in recs)))

    rows = []
    store = {}
    for arm in ("fitted-rate", "oracle-rate"):
        C, names = to_series(recs, "cost_" + arm)       # ser x meth x L x rho
        S, _ = to_series(recs, "S_" + arm)
        cv = cv_rule(C, methods)
        C = np.concatenate([C, cv[:, None]], axis=1)
        meth = methods + ["SEL-cv"]
        store[arm] = (C, meth, S)
        a = meth.index("LM")
        for mi_, m in enumerate(meth):
            for li, lead in enumerate(leads):
                for ri, rho in enumerate(rhos):
                    x, y = C[:, mi_, li, ri], C[:, a, li, ri]
                    ok = np.isfinite(x) & np.isfinite(y)
                    dd = x[ok] - y[ok]
                    nz = dd != 0
                    p = (stats.wilcoxon(dd[nz]).pvalue
                         if m != "LM" and nz.sum() > 10 else np.nan)
                    rows.append(dict(
                        arm=arm, method=m, lead=lead, rho=rho,
                        n_series=int(ok.sum()),
                        median_cost=np.median(x[ok]),
                        ratio_to_LM=np.median(x[ok]) / np.median(y[ok]),
                        mean_ratio_to_LM=np.mean(x[ok]) / np.mean(y[ok]),
                        beats_LM=float(np.mean(x[ok] < y[ok])),
                        median_S=(np.nanmedian(S[:, mi_, li, ri])
                                  if m != "SEL-cv" else np.nan),
                        p_wilcoxon=p))
    df = pd.DataFrame(rows)
    for arm in df.arm.unique():
        m = df.arm == arm
        df.loc[m, "p_holm"] = holm(df.loc[m, "p_wilcoxon"].values)
    df.to_csv(os.path.join(RES, "t_leadtime.csv"), index=False)
    print("series in the analysis: %d" % store["fitted-rate"][0].shape[0])

    # bootstrap intervals, fitted-rate arm
    C, meth, _ = store["fitted-rate"]
    a = meth.index("LM")
    rng = np.random.default_rng(29)
    N = C.shape[0]
    bidx = rng.integers(0, N, (2000, N))
    ci = []
    for mi_, m in enumerate(meth):
        for li, lead in enumerate(leads):
            for ri, rho in enumerate(rhos):
                x, y = C[:, mi_, li, ri], C[:, a, li, ri]
                bs = np.array([np.nanmedian(x[b]) / np.nanmedian(y[b])
                               for b in bidx])
                lo, hi = np.nanpercentile(bs, [2.5, 97.5])
                ci.append(dict(method=m, lead=lead, rho=rho,
                               ratio=np.nanmedian(x) / np.nanmedian(y),
                               lo=lo, hi=hi))
    cid = pd.DataFrame(ci)
    cid.to_csv(os.path.join(RES, "t_leadtime_ci.csv"), index=False)

    print("\n== median realised cost per month, relative to the L-moment "
          "fit (fitted-rate arm)")
    for lead in leads:
        s = df[(df.arm == "fitted-rate") & (df.lead == lead)]
        print("\n  lead time L = %d" % lead)
        print(s.pivot(index="method", columns="rho", values="ratio_to_LM")
              .reindex(meth).round(3).to_string())

    print("\n== oracle-rate arm (arrival rate taken from the test months)")
    for lead in leads:
        s = df[(df.arm == "oracle-rate") & (df.lead == lead)]
        print("\n  lead time L = %d" % lead)
        print(s.pivot(index="method", columns="rho", values="ratio_to_LM")
              .reindex(meth).round(3).to_string())

    print("\n== 95% intervals and significance (* Holm p < 0.05), L = 3")
    for m in meth:
        if m == "LM":
            continue
        line = []
        for rho in rhos:
            c = cid[(cid.method == m) & (cid.lead == 3) & (cid.rho == rho)]
            r = df[(df.arm == "fitted-rate") & (df.method == m)
                   & (df.lead == 3) & (df.rho == rho)]
            ph = r.p_holm.iloc[0]
            star = "*" if np.isfinite(ph) and ph < 0.05 else " "
            line.append("%.2f: %.3f [%.3f, %.3f]%s"
                        % (rho, c.ratio.iloc[0], c.lo.iloc[0], c.hi.iloc[0],
                           star))
        print("  %-8s " % m + "  ".join(line))

    print("\n== median base-stock level S (fitted-rate arm, L = 3)")
    s = df[(df.arm == "fitted-rate") & (df.lead == 3)]
    print(s.pivot(index="method", columns="rho", values="median_S")
          .reindex(meth).round(1).to_string())

    # ---------------------------------------------------- decomposition
    Cf, meth, _ = store["fitted-rate"]
    Co, _, _ = store["oracle-rate"]
    dec = []
    for li, lead in enumerate(leads):
        for ri, rho in enumerate(rhos):
            cand = [meth.index(m) for m in RULE_SET]
            oo = np.nanmedian(Co[:, cand, li, ri], axis=0)
            best, worst = int(np.nanargmin(oo)), int(np.nanargmax(oo))
            d_est = oo[worst] - oo[best]                   # estimator spread
            d_rate = np.nanmedian(Cf[:, cand[best], li, ri]
                                  - Co[:, cand[best], li, ri])
            dec.append(dict(lead=lead, rho=rho,
                            best_method=RULE_SET[best],
                            worst_method=RULE_SET[worst],
                            cost_best=oo[best], cost_worst=oo[worst],
                            spread_estimator=d_est, penalty_rate=d_rate,
                            spread_rel=d_est / oo[best],
                            penalty_rel=d_rate / oo[best]))
    dd = pd.DataFrame(dec)
    dd.to_csv(os.path.join(RES, "t_leadtime_decomp.csv"), index=False)
    print("\n== where does the cost come from? (medians over series)")
    print(dd.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
