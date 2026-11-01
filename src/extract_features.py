import os
import numpy as np
import pandas as pd
import mne
from scipy.signal import welch
from specparam import SpectralModel
from joblib import Parallel, delayed
from labels import parse_summary

mne.set_log_level("ERROR")

WIN_S = 10
PRE_S = 30 * 60
MIN_ICTAL_OVERLAP = 0.5   # a window is ictal only if at least half of it is inside a seizure
PATIENTS = ["chb01", "chb02", "chb03", "chb04", "chb05", "chb06", "chb07", "chb08", "chb09", "chb10"]
COMMON = ["FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3",
          "P3-O1", "FP2-F4", "F4-C4", "C4-P4", "P4-O2", "FP2-F8", "F8-T8",
          "T8-P8", "P8-O2", "FZ-CZ", "CZ-PZ"]
SKIPPED = []


def overlap_frac(t0, t1, seizures):
    ov = sum(max(0.0, min(t1, e) - max(t0, s)) for s, e in seizures)
    return min(1.0, ov / (t1 - t0))


def label_window(t0, t1, seizures):
    ov = overlap_frac(t0, t1, seizures)
    if ov >= MIN_ICTAL_OVERLAP:
        return "ictal"
    if ov > 0:
        return "other"
    for s, e in seizures:
        if s - PRE_S <= t0 and t1 <= s:
            return "preictal"
    return "interictal" if not seizures else "other"


def fit_window(f, p):
    out = {}
    try:
        sm = SpectralModel(peak_width_limits=(1, 8), max_n_peaks=4, verbose=False)
        sm.fit(f, p, [2, 20])
        offset, exponent = sm.get_params("aperiodic")
        out.update(offset=offset, exponent=exponent,
                   r2=float(sm.get_metrics("gof")),
                   fit_error=float(sm.get_metrics("error")))
        sw = SpectralModel(peak_width_limits=(1, 8), max_n_peaks=4, verbose=False)
        sw.fit(f, p, [2, 40])
        out.update(exponent_wide=sw.get_params("aperiodic")[1],
                   r2_wide=float(sw.get_metrics("gof")))
    except Exception:
        out.update(offset=np.nan, exponent=np.nan, r2=np.nan, fit_error=np.nan,
                   exponent_wide=np.nan, r2_wide=np.nan)
    return out


def process_file(edf_path, seizures, skipped=None):
    skipped = SKIPPED if skipped is None else skipped
    name = os.path.basename(edf_path)
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    raw.rename_channels(lambda n: n[:-2] if n.endswith("-0") else n)
    picks = [c for c in COMMON if c in raw.ch_names]
    if len(picks) < len(COMMON):
        print("skip (missing channels):", name)
        skipped.append((name, "missing channels"))
        return []
    start = raw.info["meas_date"]
    file_start = start.isoformat() if start is not None else ""
    raw.pick(picks)
    raw.filter(1.0, 45.0, verbose=False)
    fs = raw.info["sfreq"]
    data = raw.get_data()
    dur = data.shape[1] / fs
    if any(e > dur for s, e in seizures):
        print(f"skip (file is {dur:.0f} s, shorter than a seizure end, truncated?):", name)
        skipped.append((name, f"truncated, {dur:.0f} s"))
        return []
    n_win = int(data.shape[1] // (WIN_S * fs))
    rows = []
    for k in range(n_win):
        t0, t1 = k * WIN_S, (k + 1) * WIN_S
        label = label_window(t0, t1, seizures)
        if label == "other":
            continue
        seg = data[:, int(t0 * fs):int(t1 * fs)]
        f, p = welch(seg, fs=fs, nperseg=int(4 * fs), axis=-1)
        p = p.mean(axis=0)
        row = dict(file=name, file_start=file_start, t0=t0, label=label,
                   overlap=overlap_frac(t0, t1, seizures))
        row.update(fit_window(f, p))
        rows.append(row)
    return rows


def task(pid, name, seizures):
    skipped = []
    rows = process_file(f"data/chb-mit/{pid}/{name}", seizures, skipped)
    for r in rows:
        r["patient"] = pid
    return rows, skipped


if __name__ == "__main__":
    jobs = []
    for pid in PATIENTS:
        folder = f"data/chb-mit/{pid}"
        summ = parse_summary(f"{folder}/{pid}-summary.txt")
        for name in sorted(os.listdir(folder)):
            if name.endswith(".edf"):
                seizures = [(r.start_s, r.end_s) for r in summ[summ.file == name].itertuples()]
                jobs.append((pid, name, seizures))
    print(len(jobs), "files to process", flush=True)
    results = Parallel(n_jobs=2, verbose=10)(delayed(task)(*j) for j in jobs)
    all_rows = [r for rows, _ in results for r in rows]
    skipped = [s for _, sk in results for s in sk]
    df = pd.DataFrame(all_rows)
    if df.empty:
        raise SystemExit("No windows were produced. Check the skipped files.")
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/chbmit_features.csv", index=False)
    print("\nSkipped files:", skipped if skipped else "none")
    print("Windows with failed fits:", int(df["exponent"].isna().sum()), "of", len(df))
    print(df.groupby(["patient", "label"])[["exponent", "exponent_wide", "r2"]]
          .agg(["count", "mean"]).round(2))