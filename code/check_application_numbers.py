"""Check the numbers quoted in the application section against
results/t_carparts.csv. Run after analyse.py.
"""
import os

import pandas as pd

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
c = pd.read_csv(os.path.join(RES, "t_carparts.csv"))
K = [0.50, 0.70, 0.80, 0.90, 0.95]
NAME = {"LM": "L-moments", "ML": "Maximum likelihood", "GML": "Penalised ML",
        "BAYES": "Bayesian predictive", "OS": "Operational statistic",
        "SAA": "SAA", "HD": "Harrell-Davis", "SESG": "SES-gamma",
        "WSS": "Willemain bootstrap", "SEL-family": "Rule (simulation)",
        "SEL-cv": "Rule (own series)"}

print(f"{'method':22s}" + "".join(f"{k:>16}" for k in K))
for m, label in NAME.items():
    row = ""
    for k in K:
        r = c[(c.method == m) & (c.rho == k)]
        if r.empty:
            row += f"{'-':>16}"
            continue
        row += f"{r.ratio_to_LM.iloc[0]:8.2f} ({r.beats_LM.iloc[0]*100:3.0f}%)"
    print(f"{label:22s}" + row)

d = c.groupby("method")[["no_forecast", "blowup"]].first().dropna()
print("\ndiagnostics (share of 755 windows)")
print((d * 100).round(1).to_string())
print("\nL-moment median losses:",
      c[(c.method == "LM") & c.rho.isin(K)].median_loss.round(3).tolist())
