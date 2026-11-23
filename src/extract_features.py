import os
import sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from common import (log_output, DATA, RESULTS, PATIENTS, WIN_S, PRIMARY, WIDE, BANDS, QC_BANDS, parse_summary,
                    summary_path, seizures_in, load_eeg, window_spectrum, band_powers, fit_spectrum, overlap_frac,
                    label_window_id, features_path, hf_slope)

N_JOBS = 2      # each job holds one EDF in memory


def fit_columns(f, p):
    """2-20 Hz and 2-40 Hz fits, done independently so one failing does not discard the other."""
    out = {}
    for rng, sfx in [(PRIMARY, ""), (WIDE, "_wide")]:
        r = fit_spectrum(f, p, rng)
        out.update({f"offset{sfx}": np.nan, f"exponent{sfx}": np.nan, f"r2{sfx}": np.nan,
                    f"fit_error{sfx}": np.nan, f"n_peaks{sfx}": np.nan} if r is None else
                   {f"offset{sfx}": r["offset"], f"exponent{sfx}": r["exponent"], f"r2{sfx}": r["r2"],
                    f"fit_error{sfx}": r["error"], f"n_peaks{sfx}": r["n_peaks"]})
    return out


def process_file(pid, name, seizures, method="welch"):
    """Returns (rows, skip reason or None)."""
    try:
        data, fs, file_start = load_eeg(f"{DATA}/{pid}/{name}")
    except ValueError as e:
        return [], str(e)
    dur = data.shape[1] / fs
    if any(e > dur for s, e in seizures):
        return [], f"file is {dur:.0f} s, shorter than a seizure end (truncated?)"
    rows = []
    for k in range(int(data.shape[1] // (WIN_S * fs))):
        t0, t1 = k * WIN_S, (k + 1) * WIN_S
        label, seizure = label_window_id(t0, t1, seizures)
        if label == "other":
            continue
        f, p = window_spectrum(data[:, int(t0 * fs):int(t1 * fs)], fs, method)
        row = dict(patient=pid, file=name, file_start=file_start, t0=t0, label=label, seizure=seizure,
                   overlap=overlap_frac(t0, t1, seizures))
        row.update(fit_columns(f, p))
        row.update(band_powers(f, p))
        row.update(band_powers(f, p, QC_BANDS))
        row["hf_slope"] = hf_slope(f, p)
        rows.append(row)
    return rows, None


if __name__ == "__main__":
    method = "multitaper" if "--multitaper" in sys.argv else "welch"
    log_output("extract_features" + ("" if method == "welch" else f"_{method}"))
    print("spectrum:", method)
    jobs = []
    for pid in PATIENTS:
        summ = parse_summary(summary_path(pid))
        for name in sorted(os.listdir(f"{DATA}/{pid}")):
            if name.endswith(".edf"):
                jobs.append((pid, name, seizures_in(summ, name), method))
    print(len(jobs), "files to process", flush=True)
    results = Parallel(n_jobs=N_JOBS, verbose=10)(delayed(process_file)(*j) for j in jobs)
    df = pd.DataFrame([r for rows, _ in results for r in rows])
    skipped = [(j[1], why) for j, (_, why) in zip(jobs, results) if why]
    if df.empty:
        raise SystemExit("No windows were produced. Skipped files: " + str(skipped))
    os.makedirs(RESULTS, exist_ok=True)
    df.to_csv(features_path(method), index=False)
    print("saved", features_path(method))
    print("\nSkipped files:", skipped if skipped else "none")
    for col in ["exponent", "exponent_wide"]:
        print(f"windows with failed {col} fits:", int(df[col].isna().sum()), "of", len(df))
    print(df.groupby(["patient", "label"])[["exponent", "exponent_wide", "r2", *BANDS]]
          .agg(["count", "median"]).round(2).to_string())
