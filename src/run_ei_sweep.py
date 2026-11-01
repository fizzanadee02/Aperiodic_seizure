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
PRIMARY = [2, 20]     # same primary range as the CHB-MIT analysis
WIDE = [2, 40]        # sensitivity range
SEEDS = [0, 1, 2]
T_SEC = 20


def fit_range(f, p, rng):
    sm = SpectralModel(peak_width_limits=(1, 8), max_n_peaks=4, verbose=False)
    sm.fit(f, p, rng)
    return sm


def fit_one(A, B, seed):
    eeg, fs = simulate(A=A, B=B, T=T_SEC, seed=seed)
    f, p = psd(eeg, fs)
    row = dict(A=A, B=B, seed=seed, rms=float(eeg.std()))
    try:
        # wide range (2-40 Hz): also used for the peak features
        sw = fit_range(f, p, WIDE)
        off_w, exp_w = sw.get_params("aperiodic")
        peaks = np.atleast_2d(sw.get_params("periodic"))
        cf = pw = top_cf = top_pw = np.nan
        if peaks.size:
            top = peaks[np.argmax(peaks[:, 1])]
            top_cf, top_pw = top[0], top[1]
            alpha = peaks[(peaks[:, 0] >= 6) & (peaks[:, 0] <= 14)]
            if alpha.size:
                k = np.argmax(alpha[:, 1])
                cf, pw = alpha[k, 0], alpha[k, 1]
        row.update(offset_wide=off_w, exponent_wide=exp_w,
                   r2_wide=float(sw.get_metrics("gof")),
                   fit_error_wide=float(sw.get_metrics("error")),
                   alpha_cf=cf, alpha_pw=pw, top_cf=top_cf, top_pw=top_pw)
        # primary range (2-20 Hz)
        sp = fit_range(f, p, PRIMARY)
        off, ex = sp.get_params("aperiodic")
        row.update(offset=off, exponent=ex, r2=float(sp.get_metrics("gof")),
                   fit_error=float(sp.get_metrics("error")))
    except Exception as e:
        row.update(error=str(e))
    return row


def main():
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    jobs = [(a, b, s) for a in A_VALUES for b in B_VALUES for s in SEEDS]
    print(f"Running {len(jobs)} simulations...", flush=True)
    rows = Parallel(n_jobs=-1, verbose=5)(delayed(fit_one)(*j) for j in jobs)
    df = pd.DataFrame(rows)
    df.to_csv("results/ei_sweep.csv", index=False)

    mean = df.groupby(["A", "B"]).mean(numeric_only=True).reset_index()
    panels = [("exponent", "Aperiodic exponent, 2-20 Hz"),
              ("exponent_wide", "Aperiodic exponent, 2-40 Hz"),
              ("alpha_cf", "Alpha peak freq (Hz)"),
              ("alpha_pw", "Alpha peak power (log10)"),
              ("rms", "Signal RMS (mV)")]
    fig, axes = plt.subplots(1, 5, figsize=(22, 4))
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


if __name__ == "__main__":
    main()