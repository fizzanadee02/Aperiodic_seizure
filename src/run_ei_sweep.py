import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from specparam import SpectralModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jansen_rit import simulate, psd

A_VALUES = np.round(np.linspace(2.5, 5.0, 6), 2)
B_VALUES = np.round(np.linspace(15.0, 35.0, 6), 1)
FIT_RANGE = [2, 40]
SEEDS = [0, 1, 2]
T_SEC = 20


def fit_one(A, B, seed):
    eeg, fs = simulate(A=A, B=B, T=T_SEC, seed=seed)
    f, p = psd(eeg, fs)
    row = dict(A=A, B=B, seed=seed, rms=float(eeg.std()))
    try:
        sm = SpectralModel(peak_width_limits=(1, 8), max_n_peaks=4, verbose=False)
        sm.fit(f, p, FIT_RANGE)
        offset, exponent = sm.get_params("aperiodic")
        peaks = np.atleast_2d(sm.get_params("periodic"))
        if peaks.size:
            alpha = peaks[(peaks[:, 0] >= 6) & (peaks[:, 0] <= 14)]
        else:
            alpha = peaks
        if alpha.size:
            k = np.argmax(alpha[:, 1])
            cf, pw = alpha[k, 0], alpha[k, 1]
        else:
            cf = pw = np.nan
        row.update(offset=offset, exponent=exponent, alpha_cf=cf, alpha_pw=pw,
                   fit_error=float(sm.get_metrics("error")),
                   r2=float(sm.get_metrics("gof")))
    except Exception as e:
        row.update(offset=np.nan, exponent=np.nan, alpha_cf=np.nan,
                   alpha_pw=np.nan, fit_error=np.nan, r2=np.nan, error=str(e))
    return row


def main():
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    jobs = [(a, b, s) for a in A_VALUES for b in B_VALUES for s in SEEDS]
    print(f"Running {len(jobs)} simulations...")
    rows = Parallel(n_jobs=-1, verbose=5)(delayed(fit_one)(*j) for j in jobs)
    df = pd.DataFrame(rows)
    df.to_csv("results/ei_sweep.csv", index=False)

    mean = df.groupby(["A", "B"]).mean(numeric_only=True).reset_index()
    panels = [("exponent", "Aperiodic exponent"),
              ("alpha_cf", "Alpha peak freq (Hz)"),
              ("alpha_pw", "Alpha peak power (log10)"),
              ("rms", "Signal RMS (mV)")]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for ax, (col, title) in zip(axes, panels):
        grid = mean.pivot(index="B", columns="A", values=col)
        im = ax.imshow(grid.values, origin="lower", aspect="auto", cmap="viridis",
                       extent=[A_VALUES[0], A_VALUES[-1], B_VALUES[0], B_VALUES[-1]])
        ax.set_xlabel("A (excitatory gain, mV)")
        ax.set_ylabel("B (inhibitory gain, mV)")
        ax.set_title(title)
        fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig("figures/ei_sweep_heatmaps.png", dpi=200)
    print("Saved results/ei_sweep.csv and figures/ei_sweep_heatmaps.png")
