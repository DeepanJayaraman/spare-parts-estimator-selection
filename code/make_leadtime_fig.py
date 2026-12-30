"""Figure for the end-to-end inventory experiment.

    python make_leadtime_fig.py  -> ../figures/leadtime.pdf

Median realised cost per month relative to the L-moment fit, one panel per
lead time, from results/t_leadtime.csv.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402
import pandas as pd                                                # noqa: E402

from analyse import COL, MARK, LABEL, FIG, RES                     # noqa: E402

SHOW = ("ML", "GML", "BAYES", "SAA", "HD", "SESG", "WSS", "SEL-cv")

d = pd.read_csv(os.path.join(RES, "t_leadtime.csv"))
d = d[d.arm == "fitted-rate"]
leads = sorted(d.lead.unique())

fig, axes = plt.subplots(1, len(leads), figsize=(7.4, 2.9), sharey=True)
for ax, lead in zip(axes, leads):
    s = d[d.lead == lead]
    for m in SHOW:
        t = s[s.method == m].sort_values("rho")
        key = "SEL" if m.startswith("SEL") else m
        ax.plot(t.rho, t.ratio_to_LM, color=COL.get(key, "#0b0b0b"),
                marker=MARK.get(key, "o"), ms=3.5,
                lw=2.0 if m.startswith("SEL") else 1.3,
                label=LABEL.get(key, "portfolio rule (cross-validated)"))
    ax.axhline(1, color="#0b0b0b", lw=0.8)
    ax.set_title("lead time $L = %d$" % lead, fontsize=9)
    ax.set_xlabel("service level $\\rho$")
axes[0].set_ylabel("median cost relative\nto L-moment")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=7, loc="center left", bbox_to_anchor=(0.995, 0.5))
fig.tight_layout(rect=(0, 0, 0.995, 1))
fig.savefig(os.path.join(FIG, "leadtime.pdf"), bbox_inches="tight")
print("saved", os.path.join(FIG, "leadtime.pdf"))
