import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata, pearsonr
from common import RESULTS, log_output

N_BOOT = 2000
log_output("analyze_model")
# two streams, as in the original analyze_sweep.py and partial_check.py, so the CIs are unchanged
rng_rho = np.random.default_rng(0)
rng_partial = np.random.default_rng(0)

d = pd.read_csv(f"{RESULTS}/ei_sweep.csv")
if "has_alpha" not in d.columns:      # CSV from before the alpha fix: no peak was stored as missing
    d["alpha_pw"] = d["alpha_pw"].fillna(0.0)
d["ratio"] = d["A"] / d["B"]
g = d.groupby(["A", "B"]).mean(numeric_only=True).reset_index()   # each grid point counts once


def partial_rho(x, y, z):
    """Spearman correlation of x and y after removing the linear effect of z (on ranks)."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    rx = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    ry = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    return pearsonr(rx, ry)[0]


def boot_ci(stat, rng):
    vals = [stat(g.sample(len(g), replace=True, random_state=int(rng.integers(1e9)))) for _ in range(N_BOOT)]
    return np.nanpercentile(vals, [2.5, 97.5])


for col, r2col, name in [("exponent", "r2", "2-20 Hz (primary)"),
                         ("exponent_wide", "r2_wide", "2-40 Hz (sensitivity)")]:
    print("\n==========", name, "==========")
    print("fits:", len(d), "| failed:", int(d[col].isna().sum()),
          "| R2 < 0.85:", int((d[r2col] < 0.85).sum()), "| min R2: %.2f" % d[r2col].min(),
          "| exponent < 0:", int((d[col] < 0).sum()))
    rho = spearmanr(g["ratio"], g[col])[0]
    lo, hi = boot_ci(lambda s: spearmanr(s["ratio"], s[col])[0], rng_rho)
    print(f"grid-mean rho(A/B, exponent) = {rho:.2f} (n={len(g)}), bootstrap 95% CI [{lo:.2f}, {hi:.2f}]")
    for k in ["A", "B"]:
        print(f"rho({k}, exponent) = {spearmanr(g[k], g[col])[0]:.2f}")
    est = partial_rho(g["ratio"], g[col], g["alpha_pw"])
    lo, hi = boot_ci(lambda s: partial_rho(s["ratio"], s[col], s["alpha_pw"]), rng_partial)
    print(f"partial rho(A/B, exponent | alpha power) = {est:.2f}, bootstrap 95% CI [{lo:.2f}, {hi:.2f}]")

if "has_alpha" in d.columns:
    no = d[~d.has_alpha.astype(bool)]
    print(f"\nfits with no alpha peak (alpha power counted as 0): {len(no)} of {len(d)}",
          sorted(set(zip(no.A, no.B))) if len(no) else "")
