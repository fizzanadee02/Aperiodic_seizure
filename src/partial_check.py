import numpy as np
import pandas as pd
from scipy.stats import rankdata, pearsonr

d = pd.read_csv("results/ei_sweep.csv")
g = d.groupby(["A", "B"]).mean(numeric_only=True).reset_index()
g = g.dropna(subset=["alpha_pw"])
g["ratio"] = g["A"] / g["B"]
rng = np.random.default_rng(0)


def partial_rho(x, y, z):
    """Spearman correlation of x and y after removing the linear effect of z (on ranks)."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    rx = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    ry = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    return pearsonr(rx, ry)[0]


print("grid points used:", len(g), "(points with no alpha-range peak are excluded)")
for col, name in [("exponent", "2-20 Hz"), ("exponent_wide", "2-40 Hz")]:
    est = partial_rho(g["ratio"], g[col], g["alpha_pw"])
    boots = []
    for _ in range(2000):
        s = g.sample(len(g), replace=True, random_state=int(rng.integers(1e9)))
        boots.append(partial_rho(s["ratio"], s[col], s["alpha_pw"]))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    print(f"{name}: partial rho(A/B, exponent | alpha power) = {est:.2f}, bootstrap 95% CI [{lo:.2f}, {hi:.2f}]")
print("exponents below 0 (2-20):", int((d["exponent"] < 0).sum()), "| (2-40):", int((d["exponent_wide"] < 0).sum()), "of", len(d))
