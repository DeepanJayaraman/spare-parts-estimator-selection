"""Assert every quantitative claim in the new sections against the result
tables. Run after leadtime_analyse.py, robustness_app.py and
robustness_family.py.

Covers Section 9.3 (sample robustness), Section 10 (the inventory
experiment) and Appendix B (the family label). A failure means the text
and the data disagree.

    python check_new_numbers.py
"""
from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")

fails, checks = [], 0


def ck(label, ok, detail=""):
    global checks
    checks += 1
    if not ok:
        fails.append("%-62s %s" % (label, detail))
    print("  %s %-58s %s" % ("ok " if ok else "FAIL", label, detail))


def near(a, b, tol=0.005):
    return abs(a - b) <= tol


def span(vals, lo, hi, tol=0.005):
    """Claimed percentage span [lo, hi] against observed ratios."""
    pct = sorted(round(abs(1 - v) * 100, 2) for v in vals)
    return (abs(pct[0] - lo) <= tol * 100 + 0.55
            and abs(pct[-1] - hi) <= tol * 100 + 0.55), \
        "observed %.1f-%.1f, claimed %g-%g" % (pct[0], pct[-1], lo, hi)


lt = pd.read_csv(os.path.join(RES, "t_leadtime.csv"))
f = lt[lt.arm == "fitted-rate"]
o = lt[lt.arm == "oracle-rate"]


def r(df, m, lead, rho):
    v = df[(df.method == m) & (df.lead == lead) & (df.rho == rho)]
    return float(v.ratio_to_LM.iloc[0])


print("\n== Section 10: design")
with open(os.path.join(RES, "leadtime.pkl"), "rb") as fh:
    d = pickle.load(fh)
recs = d["records"]
ck("544 series-origin pairs", len(recs) == 544, "%d" % len(recs))
ck("152 series in the analysis",
   int(f[(f.method == "LM") & (f.lead == 3) & (f.rho == 0.95)].n_series.iloc[0]) == 152)
ck("window holds a median of 15 positive months",
   np.median([x["n_pos_train"] for x in recs]) == 15)
ck("median drift -0.167",
   near(np.median([x["p_true"] - x["p_hat"] for x in recs]), -0.167, 0.001))
ck("window p 0.625, test p 0.444",
   near(np.median([x["p_hat"] for x in recs]), 0.625, 0.001)
   and near(np.median([x["p_true"] for x in recs]), 0.444, 0.001))

print("\n== Section 10: spread across methods")
singles = [m for m in d["methods"]]
for rho, lo, hi in ((0.75, 1.31, 1.46), (0.90, 1.31, 1.46), (0.95, 1.31, 1.46)):
    pass
sp = {}
for lead in d["leads"]:
    for rho in d["rhos"]:
        v = [r(f, m, lead, rho) for m in singles]
        sp[(lead, rho)] = max(v) / min(v)
low = [sp[(l, rho)] for l in d["leads"] for rho in (0.75, 0.90, 0.95)]
hi99 = [sp[(l, 0.99)] for l in d["leads"]]
ck("factor 1.3-1.5 at rho <= 0.95",
   1.30 <= min(low) and max(low) <= 1.47,
   "observed %.2f-%.2f" % (min(low), max(low)))
ck("factor 1.9-2.2 at rho = 0.99",
   1.88 <= min(hi99) and max(hi99) <= 2.22,
   "observed %.2f-%.2f" % (min(hi99), max(hi99)))

print("\n== Section 10: order-up-to levels at rho = 0.99, L = 3")
S = {m: float(f[(f.method == m) & (f.lead == 3)
                & (f.rho == 0.99)].median_S.iloc[0])
     for m in singles}
for m, claim in (("SAA", 15), ("LM", 17), ("GML", 21), ("BAYES", 25),
                 ("ML", 28)):
    ck("S(%s) ~ %d" % (m, claim), abs(round(S[m]) - claim) <= 1,
       "observed %.1f" % S[m])
ck("levels differ by nearly a factor of two",
   1.7 <= max(S.values()) / min(S.values()) <= 2.0,
   "observed %.2f" % (max(S.values()) / min(S.values())))

print("\n== Section 10: the reversal")
ck("regularised ahead at rho = 0.75 by 1-11%",
   *span([r(f, m, l, 0.75) for m in ("GML", "BAYES") for l in d["leads"]],
         1, 11))
ck("GML behind at 0.95 by 9-16%",
   *span([r(f, "GML", l, 0.95) for l in d["leads"]], 9, 16))
ck("GML behind at 0.99 by 23-25%",
   *span([r(f, "GML", l, 0.99) for l in d["leads"]], 23, 25))
ck("BAYES behind at 0.95 by 14-33%",
   *span([r(f, "BAYES", l, 0.95) for l in d["leads"]], 14, 33))
ck("BAYES behind at 0.99 by 51-57%",
   *span([r(f, "BAYES", l, 0.99) for l in d["leads"]], 51, 57))
ck("SAA at L=3 moves 3% -> 18% better",
   near(r(f, "SAA", 3, 0.75), 0.969, 0.002)
   and near(r(f, "SAA", 3, 0.99), 0.821, 0.002))
ck("HD at L=3 moves 6% worse -> 14% better",
   near(r(f, "HD", 3, 0.75), 1.058, 0.002)
   and near(r(f, "HD", 3, 0.99), 0.860, 0.002))
ck("ML worst at 0.99, by 63-82%",
   *span([r(f, "ML", l, 0.99) for l in d["leads"]], 63, 82))
ck("ML is the worst method at rho = 0.99 at every lead time",
   all(r(f, "ML", l, 0.99) == max(r(f, m, l, 0.99) for m in singles)
       for l in d["leads"]))
ck("WSS worse everywhere by 11-35%",
   *span([r(f, "WSS", l, rho) for l in d["leads"] for rho in d["rhos"]],
         11, 35))

print("\n== Section 10: the rule")
cells = [(l, rho) for l in d["leads"] for rho in d["rhos"]]
ck("rule below LM in all twelve cells",
   all(r(f, "SEL-cv", l, rho) < 1 for l, rho in cells))
hi = [r(f, "SEL-cv", l, rho) for l in d["leads"] for rho in (0.90, 0.95, 0.99)]
ck("rule 3-19% better at rho >= 0.90", *span(hi, 3, 19))
wins = [float(f[(f.method == "SEL-cv") & (f.lead == 3)
                & (f.rho == rho)].beats_LM.iloc[0]) for rho in d["rhos"]]
ck("win rates at L=3: 64, 82, 93, 97%",
   [round(100 * w) for w in wins] == [64, 82, 93, 97],
   str([round(100 * w) for w in wins]))
gap = [abs(r(f, "SEL-cv", l, rho) - r(f, "SAA", l, rho))
       for l in d["leads"] for rho in (0.90, 0.95, 0.99)]
ck("rule within one and a half points of SAA at rho >= 0.90",
   max(gap) <= 0.015, "largest gap %.4f" % max(gap))

print("\n== Section 10: decomposition")
dec = pd.read_csv(os.path.join(RES, "t_leadtime_decomp.csv"))
ck("estimator spread 28-95% of the best cost",
   round(dec.spread_rel.min() * 100) == 28
   and round(dec.spread_rel.max() * 100) == 95,
   "observed %.0f-%.0f" % (dec.spread_rel.min() * 100,
                           dec.spread_rel.max() * 100))
ck("arrival-rate penalty 11-47%",
   round(dec.penalty_rel.min() * 100) == 11
   and round(dec.penalty_rel.max() * 100) == 47,
   "observed %.0f-%.0f" % (dec.penalty_rel.min() * 100,
                           dec.penalty_rel.max() * 100))
bigger = int((dec.spread_rel > dec.penalty_rel).sum())
ck("estimator larger in eleven of twelve cells", bigger == 11,
   "%d of %d" % (bigger, len(dec)))
ratio99 = (dec[dec.rho == 0.99].spread_rel
           / dec[dec.rho == 0.99].penalty_rel)
ck("four to eight times as much at rho = 0.99",
   3.9 <= ratio99.min() and ratio99.max() <= 8.1,
   "observed %.1f-%.1f" % (ratio99.min(), ratio99.max()))
ck("longest lead time, lowest rho: arrival rate the larger",
   float(dec[(dec.lead == 6) & (dec.rho == 0.75)].penalty_rel.iloc[0])
   > float(dec[(dec.lead == 6) & (dec.rho == 0.75)].spread_rel.iloc[0]))

print("\n== Section 10: oracle-rate arm")
ck("GML 6% better at 0.75 -> 23% worse at 0.99 (L=3)",
   near(r(o, "GML", 3, 0.75), 0.936, 0.003)
   and near(r(o, "GML", 3, 0.99), 1.232, 0.003))
ck("SAA 4% -> 14% better (L=3)",
   near(r(o, "SAA", 3, 0.75), 0.962, 0.003)
   and near(r(o, "SAA", 3, 0.99), 0.862, 0.003))
short = [r(o, "SEL-cv", l, rho) - min(r(o, m, l, rho) for m in singles)
         for l in d["leads"] for rho in d["rhos"]]
ck("rule within three points of the best (oracle arm)",
   max(short) <= 0.03, "largest shortfall %.4f" % max(short))
ck("rule matches the best from rho >= 0.90 (oracle arm)",
   max(r(o, "SEL-cv", l, rho) - min(r(o, m, l, rho) for m in singles)
       for l in d["leads"] for rho in (0.90, 0.95, 0.99)) <= 0.005)

print("\n== Section 9.3: thresholds")
th = pd.read_csv(os.path.join(RES, "t_app_thresholds.csv"))
ns = th.groupby("variant", sort=False).n_series.first()
ck("eight variants spanning 43 to 509 series",
   len(ns) == 8 and ns.min() == 43 and ns.max() == 509,
   "%d variants, %d-%d" % (len(ns), ns.min(), ns.max()))
base = "base (paper): 12 pos, 6 distinct, max>=3x med, 20 pos"
ck("base sample is 153 series", int(ns[base]) == 153)
ck("dropping the extreme filter adds three series",
   int(ns["no extreme filter"]) - int(ns[base]) == 3)
piv = th[th.variant.isin([base, "no extreme filter"])].pivot_table(
    index=["method", "rho"], columns="variant", values="ratio")
dif = (piv[base] - piv["no extreme filter"]).abs()
ck("no ratio changes by more than 0.05", dif.max() <= 0.05,
   "largest %.3f" % dif.max())
ck("no more than 0.03 outside SAA and ML",
   dif.drop(["SAA", "ML"], level=0).max() <= 0.03,
   "largest %.3f" % dif.drop(["SAA", "ML"], level=0).max())
g95 = th[(th.method == "GML") & (th.rho == 0.95)].ratio
ck("GML worse at 0.95 in all eight, by 3-15%",
   (g95 > 1).all(), *span(list(g95), 3, 15)[1:])
ck("  (span)", *span(list(g95), 3, 15))
b95 = th[(th.method == "BAYES") & (th.rho == 0.95)].ratio
ck("BAYES worse at 0.95 by 15-27%", *span(list(b95), 15, 27))
s95 = th[(th.rho == 0.95) & (th.method != "SEL-cv")]
bestn = s95.loc[s95.groupby("variant", sort=False).ratio.idxmin()]
ck("SES-gamma best at 0.95 in seven of eight",
   int((bestn.method == "SESG").sum()) == 7,
   "SESG best in %d" % int((bestn.method == "SESG").sum()))
sg = th[(th.method == "SESG") & (th.rho == 0.95)].ratio
ck("SES-gamma ahead by 4-12%", *span(list(sg), 4, 12))
rl = th[(th.method == "SEL-cv") & (th.rho.isin([0.50, 0.95]))].ratio
ck("rule below LM at 0.50 and 0.95 in all eight", (rl < 1).all())

print("\n== Section 9.3: intervals and concentration")
ci = pd.read_csv(os.path.join(RES, "t_app_ci.csv"))


def c_(m, rho):
    x = ci[(ci.method == m) & (ci.rho == rho)].iloc[0]
    return float(x.ratio), float(x.lo), float(x.hi), float(x.beats_LM)


for m, rho, pt, lo, hi in (("GML", 0.95, 1.15, 1.05, 1.21),
                           ("BAYES", 0.95, 1.27, 1.15, 1.34),
                           ("BAYES", 0.50, 0.92, 0.87, 0.96),
                           ("SEL-cv", 0.95, 0.95, 0.88, 1.00),
                           ("SEL-cv", 0.70, 0.94, 0.90, 1.02)):
    a, l, h, _ = c_(m, rho)
    ck("%s at %.2f: %.2f [%.2f, %.2f]" % (m, rho, pt, lo, hi),
       near(a, pt, 0.006) and near(l, lo, 0.006) and near(h, hi, 0.006),
       "observed %.3f [%.3f, %.3f]" % (a, l, h))
w = [round(100 * c_("SEL-cv", k)[3]) for k in (0.50, 0.70, 0.90, 0.95)]
ck("rule win rates 71, 61, 63, 77%", w == [71, 61, 63, 77], str(w))

print("\n== Appendix B: the family label")
fr = pd.read_csv(os.path.join(RES, "t_family_robust.csv"))


def v(variant, rho, col="mean_ratio_to_LM"):
    return float(fr[(fr.variant == variant)
                    & (abs(fr.rho - rho) < 1e-6)][col].iloc[0])


for variant, vals in (("SEL-identified", (0.961, 0.853, 0.730, 0.368)),
                      ("SEL-corrupted", (1.005, 0.889, 0.733, 0.453)),
                      ("SEL-pooled", (1.001, 0.898, 0.741, 0.453))):
    got = tuple(round(v(variant, rho), 3)
                for rho in (0.50, 0.90, 0.95, 0.995))
    ck("%s: %s" % (variant, ", ".join("%.3f" % x for x in vals)),
       all(near(a, b, 0.0015) for a, b in zip(got, vals)), str(got))
ck("oracle key 0.437 at rho = 0.995 (worse than identified 0.368)",
   near(v("SEL-oracle", 0.995), 0.437, 0.0015)
   and v("SEL-oracle", 0.995) > v("SEL-identified", 0.995))
corr = [v("SEL-corrupted", rho) for rho in (0.90, 0.95, 0.98, 0.99, 0.995)]
ck("corrupted key still cuts regret by 11-55% at rho >= 0.90",
   *span(corr, 11, 55))

conf = pd.read_csv(os.path.join(RES, "t_confusion.csv"), index_col=0)
tot = conf.values.sum()
acc = np.trace(conf.values) / tot
ck("identification accuracy 13.6%", near(acc * 100, 13.6, 0.05),
   "observed %.1f%%" % (acc * 100))
share = conf.sum(axis=0) / tot
ck("GEV selected for half of all samples", near(share["GEV"], 0.499, 0.002),
   "%.3f" % share["GEV"])
ck("GPD for a further 23%", near(share["GPD"], 0.234, 0.002),
   "%.3f" % share["GPD"])
ck("normal and exponential essentially never",
   share["Norm"] < 0.001 and share["Exp"] < 0.001)
recall = np.diag(conf.values) / conf.values.sum(axis=1)
lab = list(conf.index)
ck("GEV recall 60%", near(recall[lab.index("GEV")], 0.60, 0.01),
   "%.2f" % recall[lab.index("GEV")])
other = [recall[i] for i, L in enumerate(lab) if L != "GEV"]
ck("no other family above 24%", max(other) <= 0.245,
   "largest %.2f" % max(other))

print("\n%d checks, %d failures" % (checks, len(fails)))
if fails:
    print("\nFAILURES")
    for x in fails:
        print("  " + x)
    raise SystemExit(1)
print("all claims in the new sections agree with the result tables")
