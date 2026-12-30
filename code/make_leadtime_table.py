"""Generate the inventory-experiment tables from results/t_leadtime.csv.
The L = 3 block (with intervals) goes into sections/leadtime.tex between
the %%LTTABLE markers; the L = 1 and L = 6 blocks go into
sections/supplement_body.tex between the %%LTTABLE_S markers.

    python make_leadtime_table.py
"""
from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
SEC = os.path.join(HERE, "..", "sections", "leadtime.tex")
SUP = os.path.join(HERE, "..", "sections", "supplement_body.tex")
MAIN_LEAD = 3

NAME = [("LM", "L-moments"), ("ML", "Maximum likelihood"),
        ("GML", "Penalised ML"), ("BAYES", "Bayesian predictive"),
        ("OS", "Operational statistic"), ("SAA", "SAA"),
        ("HD", "Harrell-Davis"), ("WSS", "Willemain bootstrap"),
        ("SESG", "SES-gamma"), ("SEL-cv", "Selection rule")]
CI_ROWS = ("ML", "GML", "BAYES", "SAA", "SEL-cv")   # intervals shown at L = 3

d = pd.read_csv(os.path.join(RES, "t_leadtime.csv"))
d = d[d.arm == "fitted-rate"]
ci = pd.read_csv(os.path.join(RES, "t_leadtime_ci.csv"))
leads = sorted(d.lead.unique())
rhos = sorted(d.rho.unique())

def block(lead_list, with_heading):
    out = []
    for lead in lead_list:
        if with_heading:
            out.append("\\multicolumn{5}{l}{\\emph{Lead time $L = %d$}} \\\\" % lead)
        for key, label in NAME:
            cells = []
            for rho in rhos:
                r = d[(d.method == key) & (d.lead == lead) & (d.rho == rho)]
                val = float(r.ratio_to_LM.iloc[0])
                p = r.p_holm.iloc[0]
                star = ("$^{*}$" if key != "LM" and np.isfinite(p) and p < 0.05
                        else "")
                cells.append("%.3f%s" % (val, star))
            out.append("%-22s & %s \\\\" % (label, " & ".join(cells)))
            if lead == MAIN_LEAD and key in CI_ROWS:
                cc = []
                for rho in rhos:
                    x = ci[(ci.method == key) & (ci.lead == lead)
                           & (ci.rho == rho)].iloc[0]
                    cc.append("[%.2f, %.2f]" % (float(x.lo), float(x.hi)))
                out.append("%-22s & %s \\\\" % ("\\quad [95\\% interval]",
                                                " & ".join(cc)))
        if lead != lead_list[-1]:
            out.append("\\midrule")
    return out


def splice(path, marker, rows):
    body = marker + "\n" + "\n".join(rows) + "\n" + marker
    s = open(path, encoding="utf-8").read()
    assert marker in s, "%s markers not found in %s" % (marker, path)
    s = re.sub(re.escape(marker) + r"\n.*?" + re.escape(marker),
               lambda _: body, s, flags=re.S)
    open(path, "w", encoding="utf-8").write(s)
    return len(rows)


n1 = splice(SEC, "%%LTTABLE", block([MAIN_LEAD], False))
n2 = splice(SUP, "%%LTTABLE_S", block([l for l in leads if l != MAIN_LEAD], True))
print("main table: %d rows; supplement table: %d rows" % (n1, n2))
