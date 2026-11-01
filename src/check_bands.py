import os
import numpy as np
import pandas as pd
import mne
from scipy.signal import welch
from scipy.stats import spearmanr
from joblib import Parallel, delayed
from labels import parse_summary
from extract_features import COMMON, PATIENTS, WIN_S, label_window

mne.set_log_level("ERROR")
BANDS = {"2-8 Hz": (2, 8), "8-20 Hz": (8, 20), "20-40 Hz": (20, 40)}


def band_powers(f, p):
    return {n: np.log10(p[(f >= lo) & (f < hi)].mean()) for n, (lo, hi) in BANDS.items()}


def task(pid, name, seizures):
    raw = mne.io.read_raw_edf(f"data/chb-mit/{pid}/{name}", preload=True, verbose=False)
    raw.rename_channels(lambda n: n[:-2] if n.endswith("-0") else n)
    picks = [c for c in COMMON if c in raw.ch_names]
    if len(picks) < len(COMMON):
        return []
    raw.pick(picks)
    raw.filter(1.0, 45.0, verbose=False)
    fs = raw.info["sfreq"]
    data = raw.get_data()
    if any(e > data.shape[1] / fs for s, e in seizures):
        return []
    rows = []
    for k in range(int(data.shape[1] // (WIN_S * fs))):
        t0, t1 = k * WIN_S, (k + 1) * WIN_S
        lab = label_window(t0, t1, seizures)
        if lab not in ("ictal", "preictal"):
            continue
        seg = data[:, int(t0 * fs):int(t1 * fs)]
        f, p = welch(seg, fs=fs, nperseg=int(4 * fs), axis=-1)
        row = dict(patient=pid, file=name, label=lab)
        row.update(band_powers(f, p.mean(axis=0)))
        rows.append(row)
    return rows


jobs = []
for pid in PATIENTS:
    summ = parse_summary(f"data/chb-mit/{pid}/{pid}-summary.txt")
    for name in sorted(summ["file"].unique()):
        if os.path.exists(f"data/chb-mit/{pid}/{name}"):
            jobs.append((pid, name, [(r.start_s, r.end_s) for r in summ[summ.file == name].itertuples()]))
print(len(jobs), "seizure files to process", flush=True)
results = Parallel(n_jobs=2, verbose=5)(delayed(task)(*j) for j in jobs)
d = pd.DataFrame([r for rows in results for r in rows])

med = d.groupby(["patient", "file", "label"])[list(BANDS)].median().unstack()
out = pd.DataFrame({b: med[(b, "ictal")] - med[(b, "preictal")] for b in BANDS}).dropna()
os.makedirs("results", exist_ok=True)
out.to_csv("results/band_power_changes.csv")

print("\nictal - preictal, log10 power (positive = more power in the seizure), seizure files:", len(out))
print("seizure files with MORE power in the seizure:")
for b in BANDS:
    print(f"  {b}: {int((out[b] > 0).sum())} of {len(out)}")
per = out.groupby("patient").mean()
print("\nper-patient mean change:")
print(per.round(2).to_string())
print("patients with more power in the seizure:",
      {b: int((per[b] > 0).sum()) for b in BANDS}, "of", len(per))

# does the exponent change follow the redistribution of power across frequency?
if os.path.exists("results/seizure_level.csv"):
    s = pd.read_csv("results/seizure_level.csv")
    s = s[s["range"].str.startswith("2-20")][["patient", "file", "ictal_minus_pre"]]
    m = out.reset_index().merge(s, on=["patient", "file"])
    m["tilt"] = m["20-40 Hz"] - m["2-8 Hz"]
    if len(m) >= 5:
        r, p = spearmanr(m["tilt"], m["ictal_minus_pre"])
        print(f"\nexponent change (2-20 Hz) vs high-minus-low power change: rho = {r:.2f} (n = {len(m)} seizures)")