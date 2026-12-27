"""One pass over every EDF: label 10 s windows, fit both ranges, band powers and the dominant rhythm.

python src/extract_features.py                       -> <results>/chbmit_features.csv
python src/extract_features.py --multitaper          sensitivity variants: --multitaper, --max-peaks 8, or both
python src/extract_features.py --regions             2-20 Hz fit per scalp region -> <results>/chbmit_regions.csv
Set COHORT=replication to run the same on chb11-chb24 (results in results/replication/)."""
import os
import sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from common import (log_output, DATA, RESULTS, PATIENTS, WIN_S, PRIMARY, WIDE, BANDS, QC_BANDS, COMMON, REGIONS,
                    REGION_INTERICTAL_EVERY, parse_summary, summary_path, seizures_in, selected_files, load_eeg,
                    window_spectrum, band_powers, fit_spectrum, overlap_frac, label_window_id, features_path,
                    regions_path, parse_variant, variant_tag, hf_slope)

N_JOBS = int(os.environ.get("N_JOBS", 2))      # each job holds one EDF in memory


def fit_columns(f, p, max_peaks=None):
    """2-20 Hz and 2-40 Hz fits, done independently so one failing does not discard the other, plus the
    dominant rhythm: frequency and power of the strongest peak of the 2-40 Hz fit (NaN / 0 if no peak)."""
    out = {}
    for rng, sfx in [(PRIMARY, ""), (WIDE, "_wide")]:
        r = fit_spectrum(f, p, rng, max_peaks=max_peaks)
        for k in ["offset", "exponent", "r2", "error", "n_peaks"]:
            out[f"{'fit_error' if k == 'error' else k}{sfx}"] = np.nan if r is None else r[k]
        if sfx and r is not None:
            pk = r["peaks"][np.argmax(r["peaks"][:, 1])] if len(r["peaks"]) else (np.nan, 0.0)
            out["peak_freq"], out["peak_power"] = float(pk[0]), float(pk[1])
    return out


def process_file(pid, name, seizures, method="welch", max_peaks=None, regions=False):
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
    for k in range(int(dur // WIN_S)):
        t0, t1 = k * WIN_S, (k + 1) * WIN_S
        label, seizure = label_window_id(t0, t1, seizures)
        if label == "other" or (regions and label == "interictal" and k % REGION_INTERICTAL_EVERY):
            continue
        seg = data[:, int(t0 * fs):int(t1 * fs)]
        base = dict(patient=pid, file=name, file_start=file_start, t0=t0, label=label, seizure=seizure)
        if regions:
            for r, idx in region_idx.items():
                fit = fit_spectrum(*window_spectrum(seg[idx], fs, method), PRIMARY, max_peaks=max_peaks) or {}
                rows.append(dict(base, region=r, exponent=fit.get("exponent", np.nan), offset=fit.get("offset", np.nan),
                                 r2=fit.get("r2", np.nan)))
            continue
        f, p = window_spectrum(seg, fs, method)
        rows.append(dict(base, overlap=overlap_frac(t0, t1, seizures), **fit_columns(f, p, max_peaks),
                         **band_powers(f, p), **band_powers(f, p, QC_BANDS), hf_slope=hf_slope(f, p)))
    return rows, None


if __name__ == "__main__":
    method, max_peaks = parse_variant(sys.argv)
    regions = "--regions" in sys.argv
    out = regions_path() if regions else features_path(method, max_peaks)
    log_output("extract_" + ("regions" if regions else "features" + variant_tag(method, max_peaks)))
    jobs = []
    for pid in PATIENTS:
        summ = parse_summary(summary_path(pid))
        for name in sorted(f for f in selected_files(pid) if os.path.exists(f"{DATA}/{pid}/{f}")):
            jobs.append((pid, name, seizures_in(summ, name), method, max_peaks, regions))
    print(len(jobs), "files to process | spectrum:", method, "| max peaks:", max_peaks or "default", flush=True)
    results = Parallel(n_jobs=N_JOBS, verbose=10)(delayed(process_file)(*j) for j in jobs)
    df = pd.DataFrame([r for rows, _ in results for r in rows])
    skipped = [(j[1], why) for j, (_, why) in zip(jobs, results) if why]
    if df.empty:
        raise SystemExit("No windows were produced. Skipped files: " + str(skipped))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    print("saved", out, "\nSkipped files:", skipped if skipped else "none")
    print("failed fits:", int(df.exponent.isna().sum()), "of", len(df))
    print(df.groupby(["patient", "label"]).exponent.agg(["count", "median"]).round(2).to_string())
