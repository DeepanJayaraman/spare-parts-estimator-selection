"""Tables, tests and figures for the revision, from the simulation runs,
the analytic predictions and the car-parts application.

    python analyse.py     -> results/*.csv, results/tables.tex, figures/*.pdf
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pickle

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                       # noqa: E402

from core import PARENTS, RegretTable, FAMILIES                      # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)

# reference categorical palette (dataviz skill), fixed order by method
COL = {"LM": "#2a78d6", "ML": "#eb6834", "GML": "#1baf7a", "BAYES": "#eda100",
       "OS": "#e87ba4", "SAA": "#008300", "HD": "#4a3aa7", "WSS": "#e34948",
       "SESG": "#52514e", "SEL": "#0b0b0b"}
MARK = {"LM": "o", "ML": "s", "GML": "^", "BAYES": "v", "OS": "D", "SAA": "P",
        "HD": "X", "WSS": "*", "SESG": "h", "SEL": "o"}
LABEL = {"LM": "L-moment", "ML": "Max. likelihood", "GML": "Penalized ML",
         "BAYES": "Bayes predictive", "OS": "Operational statistic",
         "SAA": "SAA (empirical)", "HD": "Harrell-Davis",
         "WSS": "Willemain bootstrap", "SESG": "SES + gamma",
         "SEL": "Service-level rule"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e4e3df", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#8a8984", "lines.linewidth": 1.6,
                     "legend.frameon": False, "pdf.fonttype": 42})

TABLES = []          # LaTeX snippets collected into results/tables.tex


def fmt(v, d=3):
    if not np.isfinite(v):
        return "$\\infty$"
    if v != 0 and (abs(v) >= 1e3 or abs(v) < 10 ** (-d)):
        m, e = f"{v:.1e}".split("e")
        return f"${m}\\times10^{{{int(e)}}}$"
    return f"{v:.{d}f}"


# ------------------------------------------------------------------ load

def load_run(run):
    with open(os.path.join(RES, f"sim_{run}.pkl"), "rb") as fh:
        d = pickle.load(fh)
    recs, rhos, methods = d["records"], d["rhos"], list(d["methods"])
    meta = pd.DataFrame([{k: r[k] for k in ("family", "n", "k", "rep", "fitted",
                                             "fell_back")} for r in recs])
    Q = np.array([r["q"] for r in recs])                     # N x M x R
    R = np.empty_like(Q)
    for fam in FAMILIES:
        idx = np.where(meta.family.values == fam)[0]
        tab = RegretTable(PARENTS[fam])
        R[idx] = tab.regret(Q[idx], rhos[None, None, :])
    qstar = np.array([PARENTS[f].ppf(rhos) for f in meta.family])
    return dict(meta=meta, Q=Q, R=R, rhos=rhos, methods=methods,
                qstar=qstar, recs=recs)


def mi(run, m):
    return run["methods"].index(m)


def crossover(rhos, ratio):
    """First rho at which ratio falls through 1, by linear interpolation."""
    for i in range(len(rhos) - 1):
        if ratio[i] >= 1 > ratio[i + 1]:
            r0, r1 = ratio[i] - 1, ratio[i + 1] - 1
            return rhos[i] - r0 * (rhos[i + 1] - rhos[i]) / (r1 - r0)
    return np.nan


def lam(R, a, b):
    """Median-regret ratio med R_b / med R_a per rho (a=LM, b=ML)."""
    return np.median(R[:, b], axis=0) / np.median(R[:, a], axis=0)


def boot_lambda(R, a, b, rhos, B=2000, seed=7):
    rng = np.random.default_rng(seed)
    N = R.shape[0]
    L, X = np.empty((B, len(rhos))), np.empty(B)
    for i in range(B):
        s = rng.integers(0, N, N)
        L[i] = lam(R[s], a, b)
        X[i] = crossover(rhos, L[i])
    return L, X


# ---------------------------------------------------------- 1. replication

def replication(run):
    R, rhos, meta = run["R"], run["rhos"], run["meta"]
    a, b = mi(run, "LM"), mi(run, "ML")
    rows = []
    subsets = {"all": np.ones(len(meta), bool),
               "scarce+extreme": ((meta.n <= 20) & (meta.k >= 1)).values,
               "clean (k=0)": (meta.k == 0).values}
    boots = {}
    for name, m in subsets.items():
        Rs = R[m]
        L = lam(Rs, a, b)
        Lb, Xb = boot_lambda(Rs, a, b, rhos)
        boots[name] = (L, Lb)
        win = (Rs[:, a] <= Rs[:, b]).mean(axis=0)
        A10 = ((Rs[:, b] > 10 * Rs[:, a]).mean(axis=0)
               - (Rs[:, a] > 10 * Rs[:, b]).mean(axis=0))
        xs = crossover(rhos, L)
        lo, hi = np.nanpercentile(Xb, [2.5, 97.5])
        for j, r in enumerate(rhos):
            rows.append(dict(subset=name, rho=r, med_LM=np.median(Rs[:, a, j]),
                             med_ML=np.median(Rs[:, b, j]), Lambda=L[j],
                             L_lo=np.percentile(Lb[:, j], 2.5),
                             L_hi=np.percentile(Lb[:, j], 97.5),
                             win_LM=win[j], A10=A10[j], rho_star=xs,
                             rho_star_lo=lo, rho_star_hi=hi,
                             rho_star_undefined=np.mean(np.isnan(Xb))))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "t_replication.csv"), index=False)
    return df, boots


# ------------------------------------------------------------- 2. benchmark

SHOW_RHO = (0.50, 0.90, 0.95, 0.99, 0.995)


def benchmark(run, tag):
    R, rhos, meta, methods = run["R"], run["rhos"], run["meta"], run["methods"]
    a = mi(run, "LM")
    js = [int(np.argmin(abs(rhos - r))) for r in SHOW_RHO]
    rows = []
    subsets = {"all": np.ones(len(meta), bool),
               "scarce+extreme": ((meta.n <= 20) & (meta.k >= 1)).values}
    for sname, m in subsets.items():
        Rs = R[m]
        ranks = stats.rankdata(Rs, axis=1)            # rank among methods
        for mth in methods:
            k = mi(run, mth)
            for j in js:
                d = Rs[:, k, j] - Rs[:, a, j]
                if mth == "LM":
                    p = np.nan
                else:
                    ok = np.isfinite(d) & (d != 0)
                    p = stats.wilcoxon(d[ok]).pvalue if ok.sum() > 10 else np.nan
                rows.append(dict(subset=sname, method=mth, rho=rhos[j],
                                 median=np.median(Rs[:, k, j]),
                                 p90=np.percentile(Rs[:, k, j], 90),
                                 p99=np.percentile(Rs[:, k, j], 99),
                                 mean_rank=ranks[:, k, j].mean(),
                                 beats_LM=(Rs[:, k, j] < Rs[:, a, j]).mean(),
                                 ratio_to_LM=np.median(Rs[:, k, j]) / np.median(Rs[:, a, j]),
                                 p_wilcoxon=p))
    df = pd.DataFrame(rows)
    # Holm correction within each subset over methods x rho
    for s in df.subset.unique():
        m = (df.subset == s) & df.p_wilcoxon.notna()
        p = df.loc[m, "p_wilcoxon"].values
        order = np.argsort(p)
        adj = np.empty_like(p)
        run_max = 0
        for i, o in enumerate(order):
            run_max = max(run_max, min(1, (len(p) - i) * p[o]))
            adj[o] = run_max
        df.loc[m, "p_holm"] = adj
    df.to_csv(os.path.join(RES, f"t_benchmark_{tag}.csv"), index=False)
    return df


def per_cell_best(run):
    """Which method has the lowest median regret in each (parent, n, k)
    cell at each rho: the 'no single winner' evidence."""
    R, rhos, meta, methods = run["R"], run["rhos"], run["meta"], run["methods"]
    rows = []
    for (f, n, k), g in meta.groupby(["family", "n", "k"]):
        med = np.median(R[g.index.values], axis=0)          # M x R
        for j, r in enumerate(rhos):
            rows.append(dict(family=f, n=n, k=k, rho=r,
                             best=methods[int(np.argmin(med[:, j]))]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "t_cell_best.csv"), index=False)
    return df


# ------------------------------------------------------------ 3. theory

def theory_check(known):
    """Analytic predictions (theory.py) against the known-family arm."""
    th = pd.read_csv(os.path.join(RES, "theory_curves.csv"))
    R, Q, rhos, meta = known["R"], known["Q"], known["rhos"], known["meta"]
    a, b = mi(known, "LM"), mi(known, "ML")
    err2 = (Q - known["qstar"][:, None, :]) ** 2
    rows = []
    for (f, n, k), g in meta.groupby(["family", "n", "k"]):
        if f not in th.family.unique():
            continue
        idx = g.index.values[~g.fell_back.values]
        pred = th[(th.family == f) & (th.n == n) & (th.k == k)]
        pr = np.interp(rhos, pred.rho, pred.ratio)
        msqe = err2[idx, b].mean(axis=0) / err2[idx, a].mean(axis=0)
        meanreg = R[idx, b].mean(axis=0) / R[idx, a].mean(axis=0)
        medreg = np.median(R[idx, b], axis=0) / np.median(R[idx, a], axis=0)
        for j, r in enumerate(rhos):
            rows.append(dict(family=f, n=n, k=k, rho=r, predicted=pr[j],
                             msqe_ratio=msqe[j], meanreg_ratio=meanreg[j],
                             medreg_ratio=medreg[j]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "t_theory_check.csv"), index=False)
    return df


def tail_parameter_check(known):
    """Proposition 3 on all nine families from parameter errors alone:
    the estimator with the lower MSE for the tail-dominant parameter
    (scale for two-parameter families, shape for three-parameter ones)
    should give the lower regret at the highest service level, and the
    one with the lower location MSE the lower regret at rho = 0.5."""
    R, rhos, meta, recs = known["R"], known["rhos"], known["meta"], known["recs"]
    a, b = mi(known, "LM"), mi(known, "ML")
    rows = []
    for (f, n, k), g in meta.groupby(["family", "n", "k"]):
        idx = [i for i in g.index.values if "par_LM" in recs[i]]
        if f in ("exponential",):
            continue
        d = PARENTS[f]
        true = [d.kwds.get("loc", 0.0), d.kwds.get("scale", 1.0)]
        tail = 1
        if f in ("generalized extreme value", "generalized pareto",
                 "lognormal", "gamma"):
            true.append({"generalized extreme value": -d.kwds.get("c", 0),
                         "generalized pareto": d.kwds.get("c", 0),
                         "lognormal": d.kwds.get("s", 0),
                         "gamma": d.kwds.get("a", 0)}[f])
            tail = 2
        PL = np.array([recs[i]["par_LM"] for i in idx])[:, :len(true)]
        PM = np.array([recs[i]["par_ML"] for i in idx])[:, :len(true)]
        eL = (PL - true) ** 2
        eM = (PM - true) ** 2
        # medians of squared error are used alongside means because the
        # ML shape estimate occasionally diverges
        for stat, fn in (("mean", np.mean), ("median", np.median)):
            pred_tail = "LM" if fn(eL[:, tail]) < fn(eM[:, tail]) else "ML"
            pred_body = "LM" if fn(eL[:, 0]) < fn(eM[:, 0]) else "ML"
            emp_tail = "LM" if fn(R[idx, a, -1]) < fn(R[idx, b, -1]) else "ML"
            emp_body = "LM" if fn(R[idx, a, 0]) < fn(R[idx, b, 0]) else "ML"
            rows.append(dict(family=f, n=n, k=k, stat=stat,
                             pred_tail=pred_tail, emp_tail=emp_tail,
                             pred_body=pred_body, emp_body=emp_body))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "t_tail_param.csv"), index=False)
    return df


# ---------------------------------------------------------- 4. selector

RULE_SET = ("LM", "ML", "GML", "BAYES", "OS", "SAA", "HD")
APP_RULE_SET = RULE_SET + ("SESG", "WSS")


def calibrate_rule(calib, by_family=True, min_n=30):
    """Lookup table: for each identified family (or pooled) and each rho,
    the method in RULE_SET with the lowest mean regret (expected cost, the
    newsvendor objective) on the calib run. Families with fewer than
    `min_n` calib samples use the pooled choice."""
    rhos, R, meta = calib["rhos"], calib["R"], calib["meta"]
    idx = [mi(calib, m) for m in RULE_SET]
    pooled = [RULE_SET[int(np.argmin(np.mean(R[:, idx, j], axis=0)))]
              for j in range(len(rhos))]
    table = {"*": pooled}
    if by_family:
        for f, g in meta.groupby("fitted"):
            if len(g) < min_n:
                continue
            Rg = R[g.index.values]
            table[f] = [RULE_SET[int(np.argmin(np.mean(Rg[:, idx, j], axis=0)))]
                        for j in range(len(rhos))]
    return table


def apply_rule(run, table, methods=None, fitted=None, R=None):
    """Regret of the rule on a run (or on arrays passed explicitly)."""
    methods = methods or run["methods"]
    fitted = fitted if fitted is not None else run["meta"].fitted.values
    R = R if R is not None else run["R"]
    out = np.empty((R.shape[0], R.shape[2]))
    for i, f in enumerate(fitted):
        row = table.get(f, table["*"])
        for j, m in enumerate(row):
            out[i, j] = R[i, methods.index(m), j]
    return out


def selector(calib, main):
    rhos = main["rhos"]
    t_pool = calibrate_rule(calib, by_family=False)
    t_fam = calibrate_rule(calib, by_family=True)
    variants = {"SEL-pooled": apply_rule(main, t_pool),
                "SEL-family": apply_rule(main, t_fam)}
    # oracle: best single method per rho chosen on the evaluation run itself
    rows = []
    for name, Rv in list(variants.items()) + [(m, main["R"][:, mi(main, m)])
                                               for m in main["methods"]]:
        for j, r in enumerate(rhos):
            rows.append(dict(method=name, rho=r, median=np.median(Rv[:, j]),
                             p90=np.percentile(Rv[:, j], 90),
                             p99=np.percentile(Rv[:, j], 99),
                             mean=np.mean(Rv[:, j])))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "t_selector.csv"), index=False)
    tab = pd.DataFrame(t_fam, index=rhos).T
    tab.to_csv(os.path.join(RES, "t_rule_table.csv"))
    info = dict(pooled=dict(zip(rhos.round(3), t_pool["*"])))
    with open(os.path.join(RES, "selector_calibration.txt"), "w") as fh:
        fh.write(repr(info) + "\n" + tab.to_string())
    return df, dict(pooled=t_pool, family=t_fam), variants


# ---------------------------------------------------------- 5. car parts

def cv_rule(L, methods, rhos, series, rule_set=APP_RULE_SET, B=500, seed=11):
    """Portfolio-calibrated rule, cross-validated over series: for each of
    B random halvings of the *series*, the method in `rule_set` with the
    lowest mean pinball loss on the calibration half at each rho is applied
    to the held-out half. All origins of a series stay on the same side of
    the split, so every reported loss is out of sample."""
    rng = np.random.default_rng(seed)
    idx = [methods.index(m) for m in rule_set]
    names = np.array(series)
    uniq = np.unique(names)
    acc, cnt = np.zeros((L.shape[0], len(rhos))), np.zeros(L.shape[0])
    for _ in range(B):
        perm = rng.permutation(len(uniq))
        cal_s = set(uniq[perm[: len(uniq) // 2]])
        cal = np.array([n in cal_s for n in names])
        pick = np.argmin(np.mean(L[cal][:, idx, :], axis=0), axis=0)
        acc[~cal] += L[~cal][:, [idx[p] for p in pick], np.arange(len(rhos))]
        cnt[~cal] += 1
    return acc / np.maximum(cnt, 1)[:, None]


def carparts(tables=None, sim_rhos=None):
    """Car-parts results with rolling origins, scored by mean pinball loss.

    `tables` are the rule lookup tables calibrated on the simulation calib
    run, applied here without refitting."""
    with open(os.path.join(RES, "app_carparts.pkl"), "rb") as fh:
        d = pickle.load(fh)
    rhos, methods, recs = d["rhos"], list(d["methods"]), d["records"]
    L = np.array([r["loss"] for r in recs])            # pairs x methods x rhos
    series = [r["series"] for r in recs]
    fitted = [r["fitted"] for r in recs]
    if tables is not None:
        pos = [int(np.argmin(abs(sim_rhos - r))) for r in rhos]
        extra = []
        for name, tab in (("SEL-pooled", tables["pooled"]),
                          ("SEL-family", tables["family"])):
            t2 = {f: [row[p] for p in pos] for f, row in tab.items()}
            extra.append(apply_rule(None, t2, methods=methods, fitted=fitted, R=L))
            methods = methods + [name]
        L = np.concatenate([L, np.stack(extra, axis=1)], axis=1)
    cv = cv_rule(L, methods, rhos, series)
    L = np.concatenate([L, cv[:, None, :]], axis=1)
    methods = methods + ["SEL-cv"]
    a = methods.index("LM")

    # Series-level medians are the unit of analysis: origins of a series
    # overlap, and a minority of windows produce unusable forecasts
    # (maximum likelihood) or extreme ones (regularised fits), which the
    # diagnostics below report separately.
    names = np.array(series)
    uniq = np.unique(names)
    S = np.stack([np.median(L[names == n], axis=0) for n in uniq])
    Q = np.array([r["q"] for r in recs])
    qa = Q[:, methods.index("LM") if "LM" in d["methods"] else 0]
    rows = []
    for m in methods:
        k = methods.index(m)
        if m in d["methods"]:
            kq = list(d["methods"]).index(m)
            fail = float((~np.isfinite(Q[:, kq])).any(axis=1).mean())
            blow = float(np.mean(Q[:, kq, -1] > 10 * qa[:, -1]))
        else:
            fail = blow = np.nan
        for j, r in enumerate(rhos):
            dd = S[:, k, j] - S[:, a, j]
            ok = np.isfinite(dd) & (dd != 0)
            p = (stats.wilcoxon(dd[ok]).pvalue
                 if (m != "LM" and ok.sum() > 10) else np.nan)
            rows.append(dict(method=m, rho=r,
                             median_loss=np.median(S[:, k, j]),
                             ratio_to_LM=np.median(S[:, k, j]) / np.median(S[:, a, j]),
                             mean_ratio_to_LM=np.mean(S[:, k, j]) / np.mean(S[:, a, j]),
                             beats_LM=(S[:, k, j] < S[:, a, j]).mean(),
                             p_wilcoxon=p, no_forecast=fail, blowup=blow))
    df = pd.DataFrame(rows)
    # Holm correction over methods x rho
    m = df.p_wilcoxon.notna()
    p = df.loc[m, "p_wilcoxon"].values
    order = np.argsort(p)
    adj, run_max = np.empty_like(p), 0.0
    for i, o in enumerate(order):
        run_max = max(run_max, min(1, (len(p) - i) * p[o]))
        adj[o] = run_max
    df.loc[m, "p_holm"] = adj
    df.to_csv(os.path.join(RES, "t_carparts.csv"), index=False)
    fam = pd.Series(fitted).value_counts()
    print(f"  car parts: {len(uniq)} series, {len(recs)} origins, "
          f"window {d['window']} horizon {d['horizon']} step {d['step']}")
    return df, fam, S, rhos, methods


# ------------------------------------------------------ 6. prior sensitivity

def prior_sensitivity(runs):
    """Penalized ML with the shape prior recentred at zero, Beta(6,6)."""
    path = os.path.join(RES, "sens_gml0.pkl")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as fh:
        sens = pickle.load(fh)
    rows = []
    for arm, run in runs.items():
        Q0 = sens[arm]
        R0 = np.empty_like(Q0)
        for fam in FAMILIES:
            idx = np.where(run["meta"].family.values == fam)[0]
            R0[idx] = RegretTable(PARENTS[fam]).regret(Q0[idx], run["rhos"][None, :])
        a, g = mi(run, "LM"), mi(run, "GML")
        for j, r in enumerate(run["rhos"]):
            base = np.median(run["R"][:, a, j])
            rows.append(dict(arm=arm, rho=r,
                             GML_ratio=np.median(run["R"][:, g, j]) / base,
                             GML0_ratio=np.median(R0[:, j]) / base,
                             GML0_p99=np.percentile(R0[:, j], 99)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "t_prior_sensitivity.csv"), index=False)
    return df


# ------------------------------------------------------------- figures

def fig_crossover(rep_boots, rhos, car):
    fig, ax = plt.subplots(1, 1, figsize=(6.2, 3.6))
    for name, c, ls in (("all", "#2a78d6", "-"), ("scarce+extreme", "#eb6834", "--"),
                        ("clean (k=0)", "#1baf7a", ":")):
        L, Lb = rep_boots[name]
        ax.fill_between(rhos, np.percentile(Lb, 2.5, axis=0),
                        np.percentile(Lb, 97.5, axis=0), color=c, alpha=0.15, lw=0)
        ax.plot(rhos, L, color=c, ls=ls, marker="o", ms=3.5,
                label={"all": "simulation, all cells",
                       "scarce+extreme": "simulation, $n\\leq20$, $k\\geq1$",
                       "clean (k=0)": "simulation, no extremes"}[name])
    if car is not None:
        cdf = car[car.method == "ML"]
        ax.plot(cdf.rho, cdf.ratio_to_LM, color="#52514e", marker="s", ms=4,
                ls="-.", label="car parts, out of sample")
    ax.axhline(1, color="#0b0b0b", lw=0.8)
    ax.set_xlabel("service level $\\rho$")
    ax.set_ylabel("$\\Lambda(\\rho)$ = median regret ML / L-moment")
    ax.text(0.995, 1.005, "L-moment preferred above 1", fontsize=7.5,
            color="#52514e", va="bottom", ha="right")
    ax.legend(fontsize=7.5, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "regret_crossover.pdf"))
    plt.close(fig)


def fig_benchmark(run):
    R, rhos, methods = run["R"], run["rhos"], run["methods"]
    meta = run["meta"]
    a = mi(run, "LM")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.7), sharey=True)
    for ax, (title, m) in zip(axes, (("all cells", np.ones(len(meta), bool)),
                                     ("$n\\leq20$, $k\\geq1$",
                                      ((meta.n <= 20) & (meta.k >= 1)).values))):
        base = np.median(R[m][:, a], axis=0)
        for mth in methods:
            k = mi(run, mth)
            ax.plot(rhos, np.median(R[m][:, k], axis=0) / base, color=COL[mth],
                    marker=MARK[mth], ms=3.5, lw=1.3, label=LABEL[mth])
        ax.axhline(1, color="#0b0b0b", lw=0.8)
        ax.set_yscale("log")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(r"service level $\rho$")
    axes[0].set_ylabel("median regret relative to L-moment")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, loc="lower center", ncol=7,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(FIG, "benchmark_median.pdf"))
    plt.close(fig)

    fig, ax = plt.subplots(1, 1, figsize=(6.2, 3.4))
    for mth in methods:
        k = mi(run, mth)
        ax.plot(rhos, np.percentile(R[:, k], 99, axis=0), color=COL[mth],
                marker=MARK[mth], ms=3.5, lw=1.3, label=LABEL[mth])
    ax.set_yscale("log")
    ax.set_xlabel(r"service level $\rho$")
    ax.set_ylabel("99th percentile of regret")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "benchmark_p99.pdf"))
    plt.close(fig)


def fig_theory(tc):
    fams = ["normal", "logistic", "gumbel", "generalized extreme value"]
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.5), sharey=False)
    th = pd.read_csv(os.path.join(RES, "theory_curves.csv"))
    for ax, f in zip(axes, fams):
        for k, c in ((1, "#2a78d6"), (2, "#eb6834")):
            p = th[(th.family == f) & (th.n == 20) & (th.k == k)]
            ax.plot(p.rho, p.ratio, color=c, lw=1.4, label=f"theory, k={k}")
            e = tc[(tc.family == f) & (tc.n == 20) & (tc.k == k)]
            ax.plot(e.rho, e.msqe_ratio, color=c, ls="none", marker="o", ms=3.5,
                    label=f"simulation, k={k}")
        ax.axhline(1, color="#0b0b0b", lw=0.8)
        ax.set_title(f.replace("generalized extreme value", "GEV"), fontsize=9)
        ax.set_xlabel("$\\rho$")
    axes[0].set_ylabel("MSE ratio ML / L-moment")
    axes[-1].legend(fontsize=6.5, loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "theory_check.pdf"))
    plt.close(fig)


def fig_selector(sel_df):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=False)
    for ax, stat, ylab in ((axes[0], "mean", "mean regret"),
                           (axes[1], "median", "median regret")):
        base = sel_df[sel_df.method == "LM"].set_index("rho")[stat]
        for m, c, mk, ls in (("GML", COL["GML"], "^", "-"),
                             ("OS", COL["OS"], "D", "-"),
                             ("SAA", COL["SAA"], "P", "-"),
                             ("SEL-pooled", "#8a8984", "o", "--"),
                             ("SEL-family", "#0b0b0b", "o", "-")):
            s = sel_df[sel_df.method == m].set_index("rho")[stat]
            ax.plot(s.index, s / base, color=c, marker=mk, ms=3.5, ls=ls,
                    lw=2.0 if m.startswith("SEL") else 1.3,
                    label={"SEL-family": "rule, by family",
                           "SEL-pooled": "rule, pooled"}.get(m, LABEL.get(m, m)))
        ax.axhline(1, color=COL["LM"], lw=1.0, label="L-moment (reference)")
        ax.set_xlabel(r"service level $\rho$")
        ax.set_ylabel(ylab + ", ratio to L-moment", fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(FIG, "selector.pdf"))
    plt.close(fig)


def fig_carparts(R, rhos, methods):
    a = methods.index("LM")
    fig, ax = plt.subplots(1, 1, figsize=(7.2, 3.3))
    base = np.median(R[:, a], axis=0)
    for m in methods:
        if m in ("SEL-pooled", "SEL-family", "ML", "WSS"):
            continue
        k = methods.index(m)
        ax.plot(rhos, np.median(R[:, k], axis=0) / base,
                color=COL.get(m, "#0b0b0b"), marker=MARK.get(m, "o"), ms=3.5,
                lw=2.0 if m.startswith("SEL") else 1.3,
                label=LABEL.get(m, "portfolio rule (cross-validated)"))
    ax.axhline(1, color="#0b0b0b", lw=0.8)
    pass
    ax.set_xlabel("quantile level $\\rho$")
    ax.set_ylabel("median pinball loss relative to L-moment")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "carparts_benchmark.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    main_run, known, calib = (load_run(r) for r in ("main", "known", "calib"))
    rep, boots = replication(main_run)
    bm = benchmark(main_run, "main")
    bk = benchmark(known, "known")
    cb = per_cell_best(main_run)
    tc = theory_check(known)
    tp = tail_parameter_check(known)
    sel, info, _ = selector(calib, main_run)
    prior_sensitivity({"main": main_run, "known": known})
    try:
        car, fam, Rc, rc, mc = carparts(info, main_run["rhos"])
    except FileNotFoundError:
        car = None
    fig_crossover(boots, main_run["rhos"], car)
    fig_benchmark(main_run)
    fig_theory(tc)
    fig_selector(sel)
    if car is not None:
        fig_carparts(Rc, rc, mc)
    print("done", info)


if __name__ == "__main__":
    main()
