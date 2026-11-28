import os
import sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from common import (log_output, DATA, RESULTS, PATIENTS, LIU_PATIENTS, LIU_RESULTS, WIN_S, PRIMARY, WIDE, BANDS,
                    QC_BANDS, COMMON, REGIONS, REGION_INTERICTAL_EVERY, parse_summary, summary_path, seizures_in,
                    selected_files, load_eeg, window_spectrum, band_powers, fit_spectrum, overlap_frac,
                    label_window_id, features_path, regions_path, parse_variant, variant_tag, hf_slope)

N_JOBS = int(os.environ.get("N_JOBS", 2))      # each job holds one EDF in memory
PRE_STEP_S = 10 * 60                            # overlap variant keeps preictal windows this close to onset


def fit_columns(f, p, max_peaks=None):
    """2-20 Hz and 2-40 Hz fits, done independently so one failing does not discard the other."""
    out = {}
    for rng, sfx in [(PRIMARY, ""), (WIDE, "_wide")]:
        r = fit_spectrum(f, p, rng, max_peaks=max_peaks)
        out.update({f"offset{sfx}": np.nan, f"exponent{sfx}": np.nan, f"r2{sfx}": np.nan,
                    f"fit_error{sfx}": np.nan, f"n_peaks{sfx}": np.nan} if r is None else
                   {f"offset{sfx}": r["offset"], f"exponent{sfx}": r["exponent"], f"r2{sfx}": r["r2"],
                    f"fit_error{sfx}": r["error"], f"n_peaks{sfx}": r["n_peaks"]})
    return out


def process_file(pid, name, seizures, method="welch", max_peaks=None, regions=False, step=WIN_S):
    """Returns (rows, skip reason or None)."""
    try:
        data, fs, file_start = load_eeg(f"{DATA}/{pid}/{name}")
    except ValueError as e:
        return [], str(e)
    dur = data.shape[1] / fs
    if any(e > dur for s, e in seizures):
        return [], f"file is {dur:.0f} s, shorter than a seizure end (truncated?)"
    region_idx = {r: [COMMON.index(c) for c in chans] for r, chans in REGIONS.items()}
    rows = []
    if step != WIN_S and not seizures:
        return [], None                       # overlap variant: seizure files only
    for k in range(int((dur - WIN_S) // step) + 1):
        t0, t1 = k * step, k * step + WIN_S
        label, seizure = label_window_id(t0, t1, seizures)
        if label == "other":
            continue
        if step != WIN_S and (label == "interictal" or
                              (label == "preictal" and t0 < sorted(seizures)[seizure - 1][0] - PRE_STEP_S)):
            continue                          # overlap variant: only what the detection check uses
        seg = data[:, int(t0 * fs):int(t1 * fs)]
        base = dict(patient=pid, file=name, file_start=file_start, t0=t0, label=label, seizure=seizure)
        if regions:
            if label == "interictal" and k % REGION_INTERICTAL_EVERY:
                continue
            for r, idx in region_idx.items():
                f, p = window_spectrum(seg[idx], fs, method)
                fit = fit_spectrum(f, p, PRIMARY, max_peaks=max_peaks)
                rows.append(dict(base, region=r,
                                 exponent=np.nan if fit is None else fit["exponent"],
                                 offset=np.nan if fit is None else fit["offset"],
                                 r2=np.nan if fit is None else fit["r2"]))
            continue
        f, p = window_spectrum(seg, fs, method)
        row = dict(base, overlap=overlap_frac(t0, t1, seizures))
        row.update(fit_columns(f, p, max_peaks))
        row.update(band_powers(f, p))
        row.update(band_powers(f, p, QC_BANDS))
        row["hf_slope"] = hf_slope(f, p)
        rows.append(row)
    return rows, None


if __name__ == "__main__":
    method, max_peaks = parse_variant(sys.argv)
    regions, liu = "--regions" in sys.argv, "--liu" in sys.argv
    step = int(sys.argv[sys.argv.index("--step") + 1]) if "--step" in sys.argv else WIN_S
    out = regions_path() if regions else features_path(method, max_peaks, liu, step)
    name = "regions" if regions else "features" + variant_tag(method, max_peaks) + (f"_step{step}" if step != WIN_S else "")
    log_output("extract_" + name, LIU_RESULTS if liu else RESULTS)
    print("spectrum:", method, "| max peaks:", max_peaks or "default", "| regions:" if regions else "",
          list(REGIONS) if regions else "")
    jobs = []
    for pid in LIU_PATIENTS if liu else PATIENTS:
        summ = parse_summary(summary_path(pid))
        for name in sorted(f for f in selected_files(pid, liu) if os.path.exists(f"{DATA}/{pid}/{f}")):
            jobs.append((pid, name, seizures_in(summ, name), method, max_peaks, regions, step))
    print(len(jobs), "files to process", flush=True)
    results = Parallel(n_jobs=N_JOBS, verbose=10)(delayed(process_file)(*j) for j in jobs)
    df = pd.DataFrame([r for rows, _ in results for r in rows])
    skipped = [(j[1], why) for j, (_, why) in zip(jobs, results) if why]
    if df.empty:
        raise SystemExit("No windows were produced. Skipped files: " + str(skipped))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    print("saved", out)
    print("\nSkipped files:", skipped if skipped else "none")
    if regions:
        print("failed fits:", int(df.exponent.isna().sum()), "of", len(df))
        print(df.groupby(["region", "label"]).exponent.agg(["count", "median"]).round(2).to_string())
    else:
        for col in ["exponent", "exponent_wide"]:
            print(f"windows with failed {col} fits:", int(df[col].isna().sum()), "of", len(df))
        print(df.groupby(["patient", "label"])[["exponent", "exponent_wide", "r2", *BANDS]]
              .agg(["count", "median"]).round(2).to_string())
