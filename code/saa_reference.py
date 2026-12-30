"""Robustness of the benchmark to the choice of reference method:
loss of every method relative to SAA instead of L-moments, with the rank
of each method (1 = lowest loss) at each quantile level.

Simulation: median regret over the 16,200 samples of the main run.
Car parts: median pinball loss over the 153 series (rolling origins).

    python saa_reference.py -> ../results/t_saa_reference.csv
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
SIM_RHO = [0.50, 0.75, 0.90, 0.95, 0.99, 0.995]
CAR_RHO = [0.50, 0.70, 0.80, 0.90, 0.95]
ORDER = ["LM", "ML", "GML", "BAYES", "OS", "SAA", "HD", "SEL-family"]
CAR_ORDER = ["LM", "ML", "GML", "BAYES", "OS", "SAA", "HD", "SESG", "WSS", "SEL-cv"]

rows = []
sim = pd.read_csv(os.path.join(RES, "t_selector.csv"))
med = sim.pivot(index="method", columns="rho", values="median")
for rho in SIM_RHO:
    col = med[rho]
    singles = col.drop(["SEL-family", "SEL-pooled"])
    rank_saa = (singles / singles["SAA"]).rank(method="min")
    rank_lm = (singles / singles["LM"]).rank(method="min")
    assert (rank_saa == rank_lm).all()          # ranking is reference-free
    for m in ORDER:
        rows.append(dict(data="simulation", rho=rho, method=m,
                         ratio_to_SAA=col[m] / col["SAA"],
                         ratio_to_LM=col[m] / col["LM"],
                         rank=rank_saa.get(m, float("nan"))))

car = pd.read_csv(os.path.join(RES, "t_carparts.csv"))
cm = car.pivot(index="method", columns="rho", values="median_loss")
for rho in CAR_RHO:
    col = cm[rho]
    singles = col.drop([m for m in cm.index if m.startswith("SEL")])
    rank = (singles / singles["SAA"]).rank(method="min")
    for m in CAR_ORDER:
        rows.append(dict(data="car parts", rho=rho, method=m,
                         ratio_to_SAA=col[m] / col["SAA"],
                         ratio_to_LM=col[m] / col["LM"],
                         rank=rank.get(m, float("nan"))))

df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, "t_saa_reference.csv"), index=False)
pd.set_option("display.width", 200)
for d in ("simulation", "car parts"):
    x = df[df.data == d]
    print(d)
    print(x.pivot(index="method", columns="rho", values="ratio_to_SAA").round(2).to_string())
    print(x.pivot(index="method", columns="rho", values="rank").to_string())
