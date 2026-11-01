import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

os.makedirs("figures", exist_ok=True)
sz = pd.read_csv("results/seizure_level.csv")
bd = pd.read_csv("results/band_power_changes.csv")
patients = sorted(sz.patient.unique())
pos = {p: i for i, p in enumerate(patients)}
rng = np.random.default_rng(0)

# Figure A: ictal - preictal exponent change per seizure, by patient, both fit ranges
fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for ax, rname in zip(axes, sz["range"].unique()):
    s = sz[sz["range"] == rname]
    for p in patients:
        v = s[s.patient == p].ictal_minus_pre.values
        x = pos[p] + rng.uniform(-0.15, 0.15, len(v))
        ax.scatter(x, v, s=22, alpha=0.7)
        ax.hlines(v.mean(), pos[p] - 0.3, pos[p] + 0.3, color="k", lw=2)
    ax.axhline(0, color="grey", lw=0.8, ls="--")
    ax.set_xticks(range(len(patients)))
    ax.set_xticklabels(patients, rotation=45)
    ax.set_title(rname)
axes[0].set_ylabel("exponent change, ictal - preictal (same file)")
fig.tight_layout()
fig.savefig("figures/fig_exponent_change_by_patient.png", dpi=200)

# Figure B: band power change per seizure
bands = ["2-8 Hz", "8-20 Hz", "20-40 Hz"]
fig, ax = plt.subplots(figsize=(6, 4))
ax.boxplot([bd[b].values for b in bands], showfliers=False)
for i, b in enumerate(bands, start=1):
    ax.scatter(i + rng.uniform(-0.12, 0.12, len(bd)), bd[b].values, s=14, alpha=0.6)
ax.axhline(0, color="grey", lw=0.8, ls="--")
ax.set_xticks([1, 2, 3])
ax.set_xticklabels(bands)
ax.set_ylabel("log10 power change, ictal - preictal")
fig.tight_layout()
fig.savefig("figures/fig_band_power_change.png", dpi=200)

# Figure C: exponent change versus how power is redistributed across frequency
m = bd.merge(sz, on=["patient", "file"])
m20 = m[m["range"].str.startswith("2-20")].copy()
m40 = m[m["range"].str.startswith("2-40")].copy()
m20["tilt"] = m20["8-20 Hz"] - m20["2-8 Hz"]
m40["tilt"] = m40["20-40 Hz"] - m40["2-8 Hz"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, d, lab in [(axes[0], m20, "2-20 Hz exponent vs (8-20 Hz change - 2-8 Hz change)"),
                   (axes[1], m40, "2-40 Hz exponent vs (20-40 Hz change - 2-8 Hz change)")]:
    for p in patients:
        q = d[d.patient == p]
        ax.scatter(q.tilt, q.ictal_minus_pre, s=22, label=p)
    r = spearmanr(d.tilt, d.ictal_minus_pre)[0]
    ax.set_title(f"{lab}\nSpearman rho = {r:.2f}, n = {len(d)}", fontsize=9)
    ax.set_xlabel("power redistribution (log10 units)")
    ax.set_ylabel("exponent change")
    ax.axhline(0, color="grey", lw=0.8, ls="--")
    ax.axvline(0, color="grey", lw=0.8, ls="--")
axes[1].legend(fontsize=6, ncol=2)
fig.tight_layout()
fig.savefig("figures/fig_exponent_vs_redistribution.png", dpi=200)

print("saved 3 figures in figures/")
print("\nSpearman rho between the 2-20 Hz exponent change and the band changes (n = %d):" % len(m20))
for name, x in [("2-8 Hz", m20["2-8 Hz"]), ("8-20 Hz", m20["8-20 Hz"]), ("20-40 Hz", m20["20-40 Hz"]),
                ("8-20 minus 2-8", m20["tilt"])]:
    print(f"  {name:16s} {spearmanr(x, m20.ictal_minus_pre)[0]:.2f}")
print("2-40 Hz exponent change vs (20-40 minus 2-8): %.2f" % spearmanr(m40.tilt, m40.ictal_minus_pre)[0])