import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from common import (DATA, RESULTS, FIGURES, BANDS, RANGE_NAME, PRIMARY, WIDE, WIN_S, tilt, log_output,
                    load_eeg, window_spectrum, fit_spectrum)

rng = np.random.default_rng(0)    # jitter in the scatter plots


def save(fig, name, dpi=200):
    fig.tight_layout()
    fig.savefig(f"{FIGURES}/{name}", dpi=dpi)
    plt.close(fig)
    print("saved", f"{FIGURES}/{name}")


#model
def fig_sweep_heatmaps():
    from simulate import A_VALUES, B_VALUES
    mean = pd.read_csv(f"{RESULTS}/ei_sweep.csv").groupby(["A", "B"]).mean(numeric_only=True).reset_index()
    panels = [("exponent", "Aperiodic exponent, 2-20 Hz"), ("exponent_wide", "Aperiodic exponent, 2-40 Hz"),
              ("alpha_cf", "Alpha peak freq (Hz)"), ("alpha_pw", "Alpha peak power (log10)"),
              ("rms", "Signal RMS (mV)")]
    dA, dB = A_VALUES[1] - A_VALUES[0], B_VALUES[1] - B_VALUES[0]
    fig, axes = plt.subplots(1, 5, figsize=(22, 4))
    for ax, (col, title) in zip(axes, panels):
        grid = mean.pivot(index="B", columns="A", values=col)
        # half a step outward so each cell is centred on its grid value
        im = ax.imshow(grid.values, origin="lower", aspect="auto", cmap="viridis",
                       extent=[A_VALUES[0] - dA / 2, A_VALUES[-1] + dA / 2, B_VALUES[0] - dB / 2, B_VALUES[-1] + dB / 2])
        ax.set_xticks(A_VALUES)
        ax.set_yticks(B_VALUES)
        ax.set_xlabel("A (excitatory gain, mV)")
        ax.set_ylabel("B (inhibitory gain, mV)")
        ax.set_title(title)
        fig.colorbar(im, ax=ax)
    save(fig, "ei_sweep_heatmaps.png")


def fig_example_traces():
    from simulate import simulate, psd
    settings = [("Baseline (A=3.25, B=22)", 3.25, 22.0), ("Low inhibition (A=3.25, B=15)", 3.25, 15.0),
                ("High inhibition (A=3.25, B=30)", 3.25, 30.0)]
    fig, axes = plt.subplots(2, 3, figsize=(14, 6))
    for col, (title, A, B) in enumerate(settings):
        eeg, fs = simulate(A=A, B=B, T=12, seed=1)
        f, p = psd(eeg, fs)
        n = int(2 * fs)
        axes[0, col].plot(np.arange(n) / fs, eeg[:n], lw=0.8)
        axes[0, col].set(title=title, xlabel="Time (s)", ylabel="mV")
        m = (f >= 1) & (f <= 40)
        axes[1, col].loglog(f[m], p[m])
        axes[1, col].set(xlim=(1, 40), xlabel="Frequency (Hz)", ylabel="Power")
    save(fig, "example_traces.png", dpi=150)


#data
def load_data_results():
    keep = pd.read_csv(f"{RESULTS}/included_patients.csv").patient.tolist()
    sz = pd.read_csv(f"{RESULTS}/seizure_level.csv")
    bd = pd.read_csv(f"{RESULTS}/band_power_changes.csv")
    return sz[sz.patient.isin(keep)], bd[bd.patient.isin(keep)]


def fig_exponent_change_by_patient(sz):
    patients = sorted(sz.patient.unique())
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
    for ax, rname in zip(axes, RANGE_NAME.values()):
        s = sz[sz["range"] == rname]
        for i, p in enumerate(patients):
            v = s[s.patient == p].ictal_minus_pre.values
            if len(v) == 0:
                continue
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=22, alpha=0.7)
            ax.hlines(v.mean(), i - 0.3, i + 0.3, color="k", lw=2)
        ax.axhline(0, color="grey", lw=0.8, ls="--")
        ax.set_xticks(range(len(patients)))
        ax.set_xticklabels(patients, rotation=45)
        ax.set_title(rname)
    axes[0].set_ylabel("exponent change per seizure, ictal - preictal")
    save(fig, "fig_exponent_change_by_patient.png")


def fig_band_power_change(bd):
    bands = list(BANDS)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([bd[b].values for b in bands], showfliers=False)
    for i, b in enumerate(bands, start=1):
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(bd)), bd[b].values, s=14, alpha=0.6)
    ax.axhline(0, color="grey", lw=0.8, ls="--")
    ax.set_xticks(range(1, len(bands) + 1))
    ax.set_xticklabels(bands)
    ax.set_ylabel("log10 power change, ictal - preictal")
    save(fig, "fig_band_power_change.png")


def fig_exponent_vs_redistribution(sz, bd):
    m = bd.merge(sz, on=["patient", "file", "seizure"])
    patients = sorted(m.patient.unique())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col in zip(axes, RANGE_NAME):
        d = m[m["range"] == RANGE_NAME[col]].copy()
        d["tilt"] = tilt(d, col)
        for p in patients:
            q = d[d.patient == p]
            ax.scatter(q.tilt, q.ictal_minus_pre, s=22, label=p)
        r = spearmanr(d.tilt, d.ictal_minus_pre)[0]
        hi, lo = ("8-20 Hz", "2-8 Hz") if col == "exponent" else ("20-40 Hz", "2-8 Hz")
        ax.set_title(f"{RANGE_NAME[col].split()[0]} Hz exponent vs ({hi} change - {lo} change)\n"
                     f"Spearman rho = {r:.2f}, n = {len(d)}", fontsize=9)
        ax.set_xlabel("power redistribution (log10 units)")
        ax.set_ylabel("exponent change")
        ax.axhline(0, color="grey", lw=0.8, ls="--")
        ax.axvline(0, color="grey", lw=0.8, ls="--")
    axes[1].legend(fontsize=6, ncol=2)
    save(fig, "fig_exponent_vs_redistribution.png")


def fig_rhythm(r):
    """Each seizure's dominant rhythm against its exponent change, one colour per patient."""
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for i, (p, q) in enumerate(r.groupby("patient")):
        ax.scatter(q.rhythm_hz, q.ictal_minus_pre, s=26, label=p, color=plt.cm.tab20(i % 20))   # 20 distinct colours
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16, 32], ["2", "4", "8", "16", "32"])
    ax.axhline(0, color="grey", lw=0.8, ls="--")
    h = r.iloc[0]
    ax.set(xlabel="dominant ictal rhythm (Hz)", ylabel="exponent change, ictal - preictal (2-20 Hz)",
           title=f"REAL DATA: {h.slope:+.2f} per doubling of frequency [{h.slope_ci_low:+.2f}, {h.slope_ci_high:+.2f}]")
    ax.legend(fontsize=6, ncol=2, frameon=False)
    save(fig, "fig_rhythm_vs_exponent.png")


#diagnostics (read EDF files)
FIT_EXAMPLE = ("chb02", "chb02_01.edf", 600)
RANGE_CHECK_FILES = [("chb01", "chb01_01.edf"), ("chb02", "chb02_01.edf"), ("chb03", "chb03_01.edf")]
RANGE_CHECK_STEP_S = 120


def fig_fit_example():
    pid, name, t0 = FIT_EXAMPLE
    data, fs, _ = load_eeg(f"{DATA}/{pid}/{name}")
    f, p = window_spectrum(data[:, int(t0 * fs):int((t0 + WIN_S) * fs)], fs)
    r = fit_spectrum(f, p, WIDE)
    m = (f >= WIDE[0]) & (f <= WIDE[1])
    fig, ax = plt.subplots()
    ax.plot(f[m], np.log10(p[m]), label="data")
    ax.plot(f[m], r["offset"] - r["exponent"] * np.log10(f[m]), "--", label="aperiodic fit")
    ax.set(xlabel="Frequency (Hz)", ylabel="log10 power",
           title=f"{name[:-4]}, {t0} s: exponent={r['exponent']:.2f}, R2={r['r2']:.2f}")
    ax.legend()
    save(fig, "check_fit.png", dpi=150)


def table_fit_ranges():
    """Fit error, R2 and exponent for three fit settings on windows every 2 min (justifies the 2-20 Hz range)."""
    settings = {"fixed 2-40": ("fixed", WIDE), "fixed 2-20": ("fixed", PRIMARY), "knee 2-40": ("knee", WIDE)}
    rows = []
    for pid, name in RANGE_CHECK_FILES:
        data, fs, _ = load_eeg(f"{DATA}/{pid}/{name}")
        for t0 in range(0, int(data.shape[1] / fs) - WIN_S, RANGE_CHECK_STEP_S):
            f, p = window_spectrum(data[:, int(t0 * fs):int((t0 + WIN_S) * fs)], fs)
            for label, (mode, frange) in settings.items():
                r = fit_spectrum(f, p, frange, mode)
                if r is not None:
                    rows.append(dict(setting=label, file=name, t0=t0, error=r["error"], r2=r["r2"],
                                     exponent=r["exponent"]))
    t = pd.DataFrame(rows)
    t.to_csv(f"{RESULTS}/fit_range_check.csv", index=False)
    print("\nFIT RANGE CHECK (mean over windows)")
    print(t.groupby("setting", sort=False).agg(n=("error", "size"), mean_error=("error", "mean"),
                                                mean_r2=("r2", "mean"), mean_exponent=("exponent", "mean"))
          .round(3).to_string())


if __name__ == "__main__":
    log_output("figures")
    groups = [a for a in sys.argv[1:] if a in ("model", "data", "diagnostics")] or ["model", "data", "diagnostics"]
    os.makedirs(FIGURES, exist_ok=True)
    needs = {"model": [f"{RESULTS}/ei_sweep.csv"],
             "data": [f"{RESULTS}/{f}.csv" for f in ("included_patients", "seizure_level", "band_power_changes")],
             "diagnostics": [f"{DATA}/{pid}/{name}" for pid, name in [FIT_EXAMPLE[:2], *RANGE_CHECK_FILES]]}
    for group in groups:
        missing = [p for p in needs[group] if not os.path.exists(p)]
        if missing:
            print(f"skipping '{group}' figures, missing {missing}")
        elif group == "model":
            fig_sweep_heatmaps()
            fig_example_traces()
        elif group == "data":
            sz, bd = load_data_results()
            fig_exponent_change_by_patient(sz)
            fig_band_power_change(bd)
            fig_exponent_vs_redistribution(sz, bd)
            if os.path.exists(f"{RESULTS}/rhythm.csv"):
                fig_rhythm(pd.read_csv(f"{RESULTS}/rhythm.csv"))
        else:
            fig_fit_example()
            table_fit_ranges()