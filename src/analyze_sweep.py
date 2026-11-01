import numpy as np
import pandas as pd
from scipy.stats import spearmanr

d = pd.read_csv("results/ei_sweep.csv")
d["ratio"] = d["A"] / d["B"]
rng = np.random.default_rng(0)

for col, r2col, name in [("exponent", "r2", "2-20 Hz (primary)"),
                         ("exponent_wide", "r2_wide", "2-40 Hz (sensitivity)")]:
    print("\n==========", name, "==========")
    print("fits:", len(d), "| failed:", int(d[col].isna().sum()),
          "| R2 < 0.85:", int((d[r2col] < 0.85).sum()),
          "| min R2: %.2f" % d[r2col].min())
    # each grid point counts once: average over seeds
    g = d.groupby(["A", "B"]).mean(numeric_only=True).reset_index()
    rho, p = spearmanr(g["ratio"], g[col])
    boots = []
    for _ in range(2000):
        s = g.sample(len(g), replace=True, random_state=int(rng.integers(1e9)))
        boots.append(spearmanr(s["ratio"], s[col])[0])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    print(f"grid-mean rho(A/B, exponent) = {rho:.2f} (n={len(g)}), bootstrap 95% CI [{lo:.2f}, {hi:.2f}]")
    for k in ["A", "B"]:
        print(f"rho({k}, exponent) = {spearmanr(g[k], g[col])[0]:.2f}")