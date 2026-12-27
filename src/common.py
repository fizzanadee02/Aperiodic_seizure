import os
import re
import numpy as np
import pandas as pd

#paths and patients
DATA = os.environ.get("CHBMIT_DIR", "data/chb-mit")
RESULTS = "results"
FIGURES = "figures"
PATIENTS = ["chb01", "chb02", "chb03", "chb04", "chb05", "chb06", "chb07", "chb08", "chb09", "chb10"]
N_SEIZURE_FREE_FILES = 3          # seizure-free recordings downloaded per patient
# detection check against Liu et al. (2023): all 24 cases, outputs in their own folder
LIU_PATIENTS = [f"chb{i:02d}" for i in range(1, 25)]
LIU_RESULTS = f"{RESULTS}/liu"
# chb21 is the same child as chb01, recorded 1.5 years later: 24 cases are 23 individuals
SAME_CHILD = {"chb21": "chb01"}

# EEG preprocessing
COMMON = ["FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3",
          "P3-O1", "FP2-F4", "F4-C4", "C4-P4", "P4-O2", "FP2-F8", "F8-T8",
          "T8-P8", "P8-O2", "FZ-CZ", "CZ-PZ"]
BANDPASS = (1.0, 45.0)
WELCH_SEG_S = 4                   # Welch segment length (s)

#window labels
WIN_S = 10                        # window length (s)
PRE_S = 30 * 60                   # preictal = up to this long before onset, same file
POSTICTAL_S = 10 * 60             # windows this soon after an earlier seizure are never preictal
MIN_ICTAL_OVERLAP = 0.5           # ictal = at least this fraction of the window inside a seizure
GAP_S = 3600                      # seizure-free windows must be this far from any seizure

#spectral parameterization
PRIMARY = (2, 20)
WIDE = (2, 40)
FIT_SETTINGS = dict(peak_width_limits=(1, 8), max_n_peaks=4, verbose=False)
BANDS = {"2-8 Hz": (2, 8), "8-20 Hz": (8, 20), "20-40 Hz": (20, 40)}
RANGE_NAME = {"exponent": "2-20 Hz (primary)", "exponent_wide": "2-40 Hz (sensitivity)"}
# power redistribution compared with each exponent: both bands lie INSIDE that fit range.
# The exponent is itself a slope of log power over frequency, so this relation is expected by construction.
TILT = {"exponent": ("8-20 Hz", "2-8 Hz"), "exponent_wide": ("20-40 Hz", "2-8 Hz")}
# bands used only for quality checks: muscle artefact (high frequencies) and a sleep proxy (delta/beta)
QC_BANDS = {"delta 1-4 Hz": (1, 4), "beta 13-30 Hz": (13, 30), "hf 30-45 Hz": (30, 45)}

#sensitivity analyses
MIN_R2 = 0.8                      # fit-quality threshold for the R2 sensitivity analysis
# muscle (EMG) is broadband: it flattens the 30-45 Hz spectrum, whereas brain activity falls off steeply there.
# A window is flagged when its 30-45 Hz log-log slope is flatter than this percentile of the patient's own
# seizure-free windows. Judging SHAPE, not power, avoids flagging seizures merely because they raise power.
ARTIFACT_PCT = 97.5

# The fitted offset is log10 power at 1 Hz, BELOW the fit ranges, so it moves whenever the slope rotates
# (offset and exponent changes are correlated). Aperiodic power evaluated INSIDE the fit range does not have
# this problem: log10 P_aperiodic(f) = offset - exponent * log10(f).
AP_FREQ = 10                      # Hz


def add_ap_power(d):
    """Adds ap10 (2-20 Hz fit) and ap10_wide (2-40 Hz fit): fitted aperiodic log10 power at AP_FREQ."""
    d = d.copy()
    for sfx in ["", "_wide"]:
        if f"offset{sfx}" in d and f"exponent{sfx}" in d:
            d[f"ap{AP_FREQ}{sfx}"] = d[f"offset{sfx}"] - d[f"exponent{sfx}"] * np.log10(AP_FREQ)
    return d


def variant_tag(method="welch", max_peaks=None):
    """'' for the main analysis; '_multitaper', '_peaks8', ... for sensitivity variants."""
    tag = "" if method == "welch" else f"_{method}"
    if max_peaks and max_peaks != FIT_SETTINGS["max_n_peaks"]:
        tag += f"_peaks{max_peaks}"
    return tag


def parse_variant(argv):
    """--multitaper and --max-peaks N from the command line."""
    method = "multitaper" if "--multitaper" in argv else "welch"
    max_peaks = int(argv[argv.index("--max-peaks") + 1]) if "--max-peaks" in argv else None
    return method, max_peaks


def features_path(method="welch", max_peaks=None, liu=False, step=WIN_S):
    """results/chbmit_features<variant>.csv; for the Liu check results/liu/chbmit_features[_step<N>].csv."""
    if liu:
        return f"{LIU_RESULTS}/chbmit_features{'' if step == WIN_S else f'_step{step}'}.csv"
    return f"{RESULTS}/chbmit_features{variant_tag(method, max_peaks)}.csv"


#regional analysis (comparison with region-wise studies)
REGIONS = {"frontal": ["FP1-F7", "FP1-F3", "FP2-F4", "FP2-F8"],
           "central": ["F3-C3", "C3-P3", "F4-C4", "C4-P4", "FZ-CZ", "CZ-PZ"],
           "left temporal": ["F7-T7", "T7-P7"],
           "right temporal": ["F8-T8", "T8-P8"],
           "occipital": ["P7-O1", "P3-O1", "P4-O2", "P8-O2"]}
REGION_INTERICTAL_EVERY = 6       # regional fits use every 6th seizure-free window (one per minute) to save time


def regions_path():
    return f"{RESULTS}/chbmit_regions.csv"


def log_output(name, folder=RESULTS):
    """Print to the screen AND to <folder>/logs/<name>.log, so every run leaves a record."""
    import sys
    os.makedirs(f"{folder}/logs", exist_ok=True)
    log = open(f"{folder}/logs/{name}.log", "w", encoding="utf-8")

    class Tee:
        def write(self, s):
            sys.__stdout__.write(s)
            log.write(s)

        def flush(self):
            sys.__stdout__.flush()
            log.flush()

    sys.stdout = Tee()


def tilt(df, col):
    hi, lo = TILT[col]
    return df[hi] - df[lo]


# CHB-MIT summary files
def _blocks(path):
    text = open(path, encoding="utf-8", errors="ignore").read()
    for block in re.split(r"(?=File Name:)", text):
        m = re.search(r"File Name:\s*(\S+\.edf)", block)
        if m:
            yield m.group(1), block


def parse_summary(path):
    """One row per seizure: file, start_s, end_s."""
    rows = []
    for fname, block in _blocks(path):
        starts = re.findall(r"Seizure\s*\d*\s*Start Time:\s*(\d+)", block)
        ends = re.findall(r"Seizure\s*\d*\s*End Time:\s*(\d+)", block)
        rows += [dict(file=fname, start_s=int(s), end_s=int(e)) for s, e in zip(starts, ends)]
    return pd.DataFrame(rows, columns=["file", "start_s", "end_s"])


def list_recordings(path):
    """Every recording in a summary file with its number of seizures."""
    rows = []
    for fname, block in _blocks(path):
        n = re.search(r"Number of Seizures in File:\s*(\d+)", block)
        rows.append(dict(file=fname, n_seizures=int(n.group(1)) if n else 0))
    return pd.DataFrame(rows, columns=["file", "n_seizures"])


def summary_path(pid):
    return f"{DATA}/{pid}/{pid}-summary.txt"


def selected_files(pid, liu=False):
    """Recordings used for a patient: every seizure file and the first N_SEIZURE_FREE_FILES seizure-free ones.
    The Liu check (liu=True) also takes the recording just before each seizure file, so that the hour before
    onset can be followed across files."""
    rec = list_recordings(summary_path(pid))
    files, seiz = rec.file.tolist(), rec[rec.n_seizures > 0].file.tolist()
    before = [files[files.index(f) - 1] for f in seiz if files.index(f) > 0] if liu else []
    return list(dict.fromkeys(seiz + before + rec[rec.n_seizures == 0].file.tolist()[:N_SEIZURE_FREE_FILES]))


def seizures_in(summ, fname):
    return [(r.start_s, r.end_s) for r in summ[summ.file == fname].itertuples()]


# EDF integrity
def expected_size(path):
    """Size an EDF file should have, computed from its own header. None if the header is unreadable."""
    try:
        with open(path, "rb") as f:
            h = f.read(256)
            header_bytes = int(h[184:192])
            n_records = int(h[236:244])
            ns = int(h[252:256])
            f.seek(256 + ns * 216)
            samples = [int(f.read(8)) for _ in range(ns)]
    except (ValueError, OSError):
        return None
    if n_records < 0:
        return None
    return header_bytes + n_records * sum(samples) * 2


def file_complete(path):
    if not os.path.exists(path):
        return False
    want = expected_size(path)
    return want is not None and os.path.getsize(path) >= want


# EEG loading and spectra
def load_eeg(path):
    """Read, keep the 18 common bipolar channels, band-pass. Returns (data, fs, start) or raises ValueError."""
    import warnings
    import mne
    mne.set_log_level("ERROR")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Channel names are not unique")
        raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
    # MNE renames duplicated channel names (e.g. T8-P8 -> T8-P8-0, T8-P8-1); keep the first copy
    raw.rename_channels(lambda n: n[:-2] if n.endswith("-0") else n)
    missing = [c for c in COMMON if c not in raw.ch_names]
    if missing:
        raise ValueError(f"missing channels {missing}")
    start = raw.info["meas_date"]
    raw.pick(COMMON)
    raw.filter(*BANDPASS, verbose=False)
    return raw.get_data(), raw.info["sfreq"], (start.isoformat() if start is not None else "")


def window_spectrum(seg, fs, method="welch"):
    """Channel-averaged power spectrum of one window (channels x samples)."""
    if method == "multitaper":
        from mne.time_frequency import psd_array_multitaper
        p, f = psd_array_multitaper(seg, fs, fmax=BANDPASS[1] + 5, verbose=False)
    else:
        from scipy.signal import welch
        f, p = welch(seg, fs=fs, nperseg=int(WELCH_SEG_S * fs), axis=-1)
    return f, p.mean(axis=0)


def band_powers(f, p, bands=None):
    return {n: np.log10(p[(f >= lo) & (f < hi)].mean()) for n, (lo, hi) in (bands or BANDS).items()}


def hf_slope(f, p, lo=30, hi=45):
    """Log-log slope of the spectrum between lo and hi Hz (muscle-artefact marker: flatter = more EMG-like)."""
    m = (f >= lo) & (f <= hi) & (p > 0)
    return float(np.polyfit(np.log10(f[m]), np.log10(p[m]), 1)[0])


def fit_spectrum(f, p, freq_range, mode="fixed", max_peaks=None):
    """specparam fit. Returns dict(offset, exponent, r2, error, n_peaks, peaks), or None if the fit fails."""
    from specparam import SpectralModel
    settings = dict(FIT_SETTINGS, **({"max_n_peaks": max_peaks} if max_peaks else {}))
    try:
        sm = SpectralModel(aperiodic_mode=mode, **settings)
        sm.fit(f, p, list(freq_range))
        ap = sm.get_params("aperiodic")
        peaks = np.atleast_2d(sm.get_params("periodic"))
        peaks = peaks[~np.isnan(peaks).any(axis=1)] if peaks.size else np.empty((0, 3))
        return dict(offset=float(ap[0]), exponent=float(ap[-1]),
                    r2=float(sm.get_metrics("gof")), error=float(sm.get_metrics("error")),
                    n_peaks=len(peaks), peaks=peaks)
    except Exception:
        return None


# window labels
def overlap_frac(t0, t1, seizures):
    ov = sum(max(0.0, min(t1, e) - max(t0, s)) for s, e in seizures)
    return min(1.0, ov / (t1 - t0))


def label_window_id(t0, t1, seizures):
    """(label, seizure number): the seizure (1, 2, ... in time order within the file) that an ictal window
    belongs to or a preictal window precedes; 0 for interictal and other windows."""
    order = sorted(seizures)
    ov = overlap_frac(t0, t1, order)
    if ov >= MIN_ICTAL_OVERLAP:
        k = max(range(len(order)), key=lambda i: overlap_frac(t0, t1, [order[i]]))
        return "ictal", k + 1
    if ov > 0:
        return "other", 0
    for k, (s, e) in enumerate(order):
        if s - PRE_S <= t0 and t1 <= s:
            # a window shortly after an earlier seizure in the same file is post-ictal, not preictal
            if any(e2 <= t0 < e2 + POSTICTAL_S for _, e2 in order):
                return "other", 0
            return "preictal", k + 1
    return ("interictal" if not seizures else "other"), 0


#inclusion and baseline rules
def included_patients(d, verbose=True):
    """A patient is included if every seizure file listed in its summary is on disk, complete
    according to its EDF header, and was processed (has rows in the features CSV).
    Seizures that produced no ictal window are reported but do not exclude the patient."""
    keep = []
    for pid in sorted(d.patient.unique()):
        expected = sorted(set(parse_summary(summary_path(pid)).file))
        processed = set(d[d.patient == pid].file)
        bad = [f for f in expected if not file_complete(f"{DATA}/{pid}/{f}") or f not in processed]
        no_ictal = sorted(set(expected) - set(d[(d.patient == pid) & (d.label == "ictal")].file) - set(bad))
        if verbose:
            msg = "-> included" if not bad else f"-> EXCLUDED, missing/incomplete/unprocessed {bad}"
            print(f"  {pid}: {len(expected) - len(bad)} of {len(expected)} seizure files usable {msg}")
            if no_ictal:
                print(f"      note: no window >= 50% ictal in {no_ictal} (seizure too short or split)")
        if not bad:
            keep.append(pid)
    return keep


def add_abs_time(d):
    d = d.copy()
    d["abs_s"] = (pd.to_datetime(d["file_start"], utc=True)
                  - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds() + d["t0"]
    return d


def check_time_order(d):
    """Warn if EDF start times cannot be right (recordings overlapping in time).
    The seizure-free rule (GAP_S) is only valid if this prints no warnings."""
    ok = True
    for pid, g in d.groupby("patient"):
        f = g.groupby("file").agg(start=("abs_s", "min"), end=("abs_s", "max")).sort_values("start")  # time order, not name order
        start, end = f["start"].values, f["end"].values + WIN_S
        for i in np.where(start[1:] < end[:-1])[0]:
            ok = False
            print(f"  WARNING {pid}: {f.index[i + 1]} starts before {f.index[i]} ends "
                  f"-> EDF dates/times unreliable for this patient")
    if ok:
        print("  file start times are in order and do not overlap")
    return ok


def seizure_free_mask(d):
    """True for interictal windows at least GAP_S from every ictal window of the same patient."""
    keep = np.zeros(len(d), dtype=bool)
    for pid, g in d.groupby("patient"):
        ict = g.loc[g.label == "ictal", "abs_s"].values
        q = g[g.label == "interictal"]
        if len(ict) == 0 or len(q) == 0:
            continue
        far = np.abs(q.abs_s.values[:, None] - ict[None, :]).min(axis=1) >= GAP_S
        keep[d.index.get_indexer(q.index[far])] = True
    return keep


def load_analysis_windows(path=None, verbose=True):
    """Features of included patients, with interictal windows closer than GAP_S to a seizure removed."""
    d = add_ap_power(pd.read_csv(path or features_path()))
    need = {"file_start", "overlap", "exponent", "exponent_wide", "patient", "file", "label", "t0", "seizure",
            "hf_slope", *BANDS, *QC_BANDS}
    if need - set(d.columns):
        raise SystemExit(f"CSV is from an older extraction, missing {sorted(need - set(d.columns))}. "
                         "Rerun extract_features.py.")
    if verbose:
        print("INCLUSION")
    keep = included_patients(d, verbose)
    d = add_abs_time(d[d.patient.isin(keep)]).reset_index(drop=True)
    if verbose:
        print("included patients:", len(keep), keep)
        print("\nTIME CHECK")
        check_time_order(d)
    sf = seizure_free_mask(d)
    drop = (d.label == "interictal").values & ~sf
    if verbose:
        print("\nBASELINE RULE (interictal windows kept / total)")
        for pid in keep:
            m = ((d.patient == pid) & (d.label == "interictal")).values
            print(f"  {pid}: {int((m & sf).sum())} of {int(m.sum())}")
    return d[~drop].reset_index(drop=True), keep
