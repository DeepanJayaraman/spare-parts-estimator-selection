"""How much does the selection rule depend on getting the family right?

The lookup table of Section 7 is indexed by the service level and the
family identified on the L-moment ratio diagram. The family is itself
estimated from the same scarce sample, so three things are reported here.

  1. The confusion matrix of the identification step: how often the
     ratio-diagram walk recovers the parent, overall and by sample size.
  2. The rule evaluated with three lookup keys on the same decisions:
       oracle       the true parent (unavailable in practice)
       identified   the family the diagram returns (what the paper uses)
       corrupted    each sample forced to the most frequent *wrong*
                    identification of its parent
     The table is calibrated on the independent calibration run in each
     case, and only the key changes between the identified and corrupted
     arms: the planner's table is right, the lookup is wrong.
  3. The pooled rule, which ignores the family label altogether, as the
     fallback available when identification cannot be trusted.

    python robustness_family.py   -> results/t_family_robust.csv
                                     results/t_confusion.csv
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from analyse import RES, RULE_SET, load_run, mi, apply_rule
from core import FAMILIES

SHORT = {"uniform": "Unif", "normal": "Norm", "exponential": "Exp",
         "gumbel": "Gum", "logistic": "Logi",
         "generalized extreme value": "GEV", "generalized pareto": "GPD",
         "lognormal": "LogN", "gamma": "Gam"}
REPORT = (0.50, 0.75, 0.90, 0.95, 0.98, 0.99, 0.995)


def calibrate_by(calib, labels, min_n=30):
    """Lookup table keyed by `labels` instead of by the identified family."""
    rhos, R = calib["rhos"], calib["R"]
    idx = [mi(calib, m) for m in RULE_SET]
    pooled = [RULE_SET[int(np.argmin(np.mean(R[:, idx, j], axis=0)))]
              for j in range(len(rhos))]
    table = {"*": pooled}
    labels = np.asarray(labels)
    for f in np.unique(labels):
        g = np.where(labels == f)[0]
        if len(g) < min_n:
            continue
        table[f] = [RULE_SET[int(np.argmin(np.mean(R[np.ix_(g, idx)][:, :, j],
                                                   axis=0)))]
                    for j in range(len(rhos))]
    return table


def main():
    main_run, calib = load_run("main"), load_run("calib")
    rhos = main_run["rhos"]
    true_m = main_run["meta"].family.values
    ident_m = main_run["meta"].fitted.values

    # ------------------------------------------------- 1. confusion matrix
    C = pd.crosstab(pd.Series(true_m, name="parent"),
                    pd.Series(ident_m, name="identified"))
    C = C.reindex(index=FAMILIES, columns=FAMILIES, fill_value=0)
    acc = float(np.mean(true_m == ident_m))
    C.rename(index=SHORT, columns=SHORT).to_csv(
        os.path.join(RES, "t_confusion.csv"))
    print("identification accuracy, pooled: %.3f" % acc)
    for n in (10, 20, 50):
        s = main_run["meta"].n.values == n
        print("   n = %2d: %.3f" % (n, np.mean(true_m[s] == ident_m[s])))
    print("\nper-parent recall")
    for f in FAMILIES:
        s = true_m == f
        top = pd.Series(ident_m[s]).value_counts()
        wrong = [k for k in top.index if k != f]
        print("   %-26s recall %.2f   most frequent error %-26s %.2f"
              % (f, np.mean(ident_m[s] == f),
                 wrong[0] if wrong else "-",
                 top[wrong[0]] / s.sum() if wrong else 0.0))

    # most frequent wrong identification of each parent -> corrupted key
    worst = {}
    for f in FAMILIES:
        top = pd.Series(ident_m[true_m == f]).value_counts()
        wrong = [k for k in top.index if k != f]
        worst[f] = wrong[0] if wrong else f
    corrupt_m = np.array([worst[f] for f in true_m])
    print("\ncorrupted key disagrees with the identified family on %.1f%% "
          "of samples" % (100 * np.mean(corrupt_m != ident_m)))

    # ------------------------------------------------- 2. the three keys
    t_ident = calibrate_by(calib, calib["meta"].fitted.values)
    t_oracle = calibrate_by(calib, calib["meta"].family.values)
    t_pool = {"*": t_ident["*"]}

    variants = {
        "LM": main_run["R"][:, mi(main_run, "LM")],
        "SEL-oracle": apply_rule(main_run, t_oracle, fitted=true_m),
        "SEL-identified": apply_rule(main_run, t_ident, fitted=ident_m),
        "SEL-corrupted": apply_rule(main_run, t_ident, fitted=corrupt_m),
        "SEL-pooled": apply_rule(main_run, t_pool, fitted=ident_m),
    }
    lm = variants["LM"]
    rows = []
    for name, Rv in variants.items():
        for j, r in enumerate(rhos):
            rows.append(dict(variant=name, rho=round(float(r), 4),
                             mean=np.mean(Rv[:, j]),
                             median=np.median(Rv[:, j]),
                             p99=np.percentile(Rv[:, j], 99),
                             mean_ratio_to_LM=np.mean(Rv[:, j]) / np.mean(lm[:, j]),
                             median_ratio_to_LM=(np.median(Rv[:, j])
                                                 / np.median(lm[:, j]))))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "t_family_robust.csv"), index=False)

    piv = df[df.rho.isin(REPORT)].pivot(index="variant", columns="rho",
                                        values="mean_ratio_to_LM")
    print("\nmean regret relative to the L-moment fit (below 1 = better)")
    print(piv.reindex(["SEL-oracle", "SEL-identified", "SEL-corrupted",
                       "SEL-pooled"]).round(3).to_string())

    # how many table rows the corrupted key actually changes
    diff = 0
    for f in np.unique(corrupt_m):
        pass
    agree = []
    for j in range(len(rhos)):
        a = [t_ident.get(f, t_ident["*"])[j] for f in ident_m]
        b = [t_ident.get(f, t_ident["*"])[j] for f in corrupt_m]
        agree.append(np.mean(np.array(a) == np.array(b)))
    print("\nshare of samples where the corrupted key selects the same "
          "method, by rho")
    print("   " + "  ".join("%.2f:%.2f" % (r, a)
                            for r, a in zip(rhos, agree) if r in REPORT))


if __name__ == "__main__":
    main()
