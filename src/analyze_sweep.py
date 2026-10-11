import pandas as pd
from scipy.stats import spearmanr

d=pd.read_csv("results/ei_sweep.csv")
d["ratio"]=d["A"]/d["B"]
ok=d[d["r2"]>=0.85]
print("total fits:",len(d),"| kept(r2>=0.85):",len(ok))
rho, pval = spearmanr(ok["ratio"],ok["exponent"])
print(f"Spearman rho (A/B vs exponent) = {rho:.2f}, p={pval:.3g}")

import numpy as np

# Primary analysis: average over seeds so each grid point counts once
g = ok.groupby(["A", "B"]).mean(numeric_only=True).reset_index()
rho_g, p_g = spearmanr(g["ratio"], g["exponent"])
print(f"Grid-mean Spearman rho = {rho_g:.2f} (n={len(g)}), p = {p_g:.3g}")

# Bootstrap 95% CI over grid points
rng = np.random.default_rng(0)
boots = []
for _ in range(2000):
    s = g.sample(len(g), replace=True, random_state=int(rng.integers(1e9)))
    boots.append(spearmanr(s["ratio"], s["exponent"])[0])
lo, hi = np.nanpercentile(boots, [2.5, 97.5])
print(f"95 percent CI: [{lo:.2f}, {hi:.2f}]")
# Which knob drives it?
for col in ["A", "B"]:
    r, _ = spearmanr(g[col], g["exponent"])
    print(f"rho({col}, exponent) = {r:.2f}")