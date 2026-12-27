import os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import (DATA, LIU_RESULTS as RESULTS, FIGURES, LIU_PATIENTS, WIN_S, parse_summary, summary_path,
                    selected_files, load_eeg, window_spectrum, features_path, load_analysis_windows, log_output,
                    file_complete, add_ap_power)
from extract_features import fit_columns

HOUR_S = 3600
LEAD_S = HOUR_S + 600       # no earlier seizure ending within this long before onset
CONTROL_GAP_S = 2 * HOUR_S  # control hours lie at least this far from any seizure
MIN_COVER = 0.8
BIN_S = 300                 # 5-min bins for the plot
FIT_COLS = ["exponent", "offset", "exponent_wide", "offset_wide"]
FEATS = ["exponent", "ap10", "exponent_wide", "ap10_wide"]   # ap10 = aperiodic power at 10 Hz
N_JOBS = int(os.environ.get("N_JOBS", 2))


def edf_times(pid):
    """Start (s since epoch) and duration of every recording of the Liu check on disk, from the EDF headers."""
    import mne
    rows = []
    for name in sorted(selected_files(pid, liu=True)):
        p = f"{DATA}/{pid}/{name}"
        if not file_complete(p):
            continue
        raw = mne.io.read_raw_edf(p, preload=False, verbose=False)
        rows.append(dict(file=name, start=raw.info["meas_date"].timestamp(), dur=raw.n_times / raw.info["sfreq"]))
    return pd.DataFrame(rows).sort_values("start").reset_index(drop=True)


def fit_windows(pid, name, t_list):
    """Fits for 10 s windows starting at file times t_list. Returns list of dicts (t0 + features)."""
    try:
        data, fs, _ = load_eeg(f"{DATA}/{pid}/{name}")
    except ValueError:
        return []
    out = []
    for t0 in t_list:
        a, b = int(round(t0 * fs)), int(round((t0 + WIN_S) * fs))
        if a < 0 or b > data.shape[1]:
            continue
        fits = fit_columns(*window_spectrum(data[:, a:b], fs))
        out.append(dict(t0=t0, **{c: fits[c] for c in FIT_COLS}))
    return out


def seizure_jobs(pid):
    """(pid, seizure id, onset, list of (file, file-time windows, time-to-onset)) for each usable lead seizure."""
    summ = parse_summary(summary_path(pid))
    times = edf_times(pid)
    if times.empty:
        return [], []
    tmap = times.set_index("file")
    sz = []
    for r in summ.itertuples():
        if r.file in tmap.index:
            s0 = tmap.loc[r.file, "start"]
            sz.append((r.file, s0 + r.start_s, s0 + r.end_s))
    sz.sort(key=lambda x: x[1])
    jobs, skipped = [], []
    for i, (fname, on, _) in enumerate(sz):
        sid = f"{pid}:{fname}@{int(on - tmap.loc[fname, 'start'])}s"
        if any(on - LEAD_S < e2 <= on for _, _, e2 in sz[:i]):
            skipped.append((sid, "earlier seizure within the preceding 70 min"))
            continue
        offsets = np.arange(-HOUR_S, 0, WIN_S, dtype=float)        # window start relative to onset
        parts, covered = [], 0
        for f in times.itertuples():
            t_file = on + offsets - f.start                         # window start in this file's time
            m = (t_file >= 0) & (t_file + WIN_S <= f.dur)
            if m.any():
                parts.append((f.file, t_file[m].tolist(), offsets[m].tolist()))
                covered += int(m.sum())
        if covered < MIN_COVER * len(offsets):
            skipped.append((sid, f"only {covered * WIN_S / 60:.0f} of 60 min recorded"))
            continue
        jobs.append((pid, sid, parts))
    return jobs, skipped


def run_seizure(pid, sid, parts):
    rows = []
    for fname, t_list, rel in parts:
        rel_of = dict(zip(t_list, rel))
        for r in fit_windows(pid, fname, t_list):
            rows.append(dict(r, patient=pid, event=sid, kind="seizure", rel_s=rel_of[r["t0"]], file=fname))
    return rows


def control_rows(d):
    """Seizure-free recordings used as pseudo-onsets: their last hour, kept only if every window of it is at
    least CONTROL_GAP_S from any seizure (the files just before seizure files would otherwise give 'control'
    hours that are really 1-2 h before a seizure)."""
    q = d[d.label == "interictal"].copy()
    ictal = d[d.label == "ictal"].groupby("patient").abs_s.apply(np.sort)
    rows = []
    for (pid, fname), g in q.groupby(["patient", "file"]):
        end = g.t0.max() + WIN_S
        g = g[g.t0 >= end - HOUR_S]
        near = np.abs(g.abs_s.values[:, None] - ictal.get(pid, np.array([np.inf]))[None, :]).min() < CONTROL_GAP_S
        if len(g) < MIN_COVER * HOUR_S / WIN_S or near:
            continue
        rows.append(g.assign(event=f"{pid}:{fname}@end", kind="control", rel_s=g.t0 - end)[
            ["patient", "event", "kind", "rel_s", "file", "t0", *FEATS]])
    return pd.concat(rows) if rows else pd.DataFrame()


def zscore(traj, base):
    st = base.groupby("patient")[FEATS].agg(["mean", "std"])
    traj = traj[traj.patient.isin(st.index)].copy()
    for c in FEATS:
        traj[f"z_{c}"] = (traj[c] - traj.patient.map(st[(c, "mean")])) / traj.patient.map(st[(c, "std")])
    return traj


def trends(traj):
    """Per event: Spearman correlation of each z-feature with time, and last 10 min minus first 10 min."""
    from scipy.stats import spearmanr
    rows = []
    for (pid, ev, kind), g in traj.groupby(["patient", "event", "kind"]):
        row = dict(patient=pid, event=ev, kind=kind, windows=len(g))
        for c in FEATS:
            z = g[f"z_{c}"]
            ok = z.notna()
            row[f"rho_{c}"] = spearmanr(g.rel_s[ok], z[ok]).statistic if ok.sum() > 10 else np.nan
            row[f"delta_{c}"] = z[g.rel_s >= -600].mean() - z[g.rel_s < -HOUR_S + 600].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def compare(tr):
    """Seizure vs control: per-patient mean of each trend measure, Wilcoxon on paired patients
    (seizure hours vs control hours of the same patient) and one-sample Wilcoxon of the seizure hours alone."""
    from scipy.stats import wilcoxon
    out = []
    for c in FEATS:
        for m in ["rho", "delta"]:
            col = f"{m}_{c}"
            pp = tr.groupby(["patient", "kind"])[col].mean().unstack()
            s = tr[tr.kind == "seizure"][col].dropna()
            both = pp.dropna()
            out.append(dict(feature=c, measure=m, seizures=len(s), patients=int(pp["seizure"].notna().sum()),
                            seizure_mean=s.mean(),
                            control_mean=tr[tr.kind == "control"][col].mean(),
                            p_seizure_vs_zero=wilcoxon(pp["seizure"].dropna()).pvalue
                            if pp["seizure"].notna().sum() >= 5 else np.nan,
                            paired_patients=len(both),
                            p_seizure_vs_control=wilcoxon(both["seizure"] - both["control"]).pvalue
                            if len(both) >= 5 else np.nan))
    return pd.DataFrame(out)


def plot(traj, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    traj = traj.assign(bin=(np.floor(traj.rel_s / BIN_S) * BIN_S + BIN_S / 2) / 60)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    titles = {"exponent": "Exponent (slope), 2-20 Hz", "ap10": "Aperiodic power at 10 Hz, 2-20 Hz fit",
              "exponent_wide": "Exponent (slope), 2-40 Hz", "ap10_wide": "Aperiodic power at 10 Hz, 2-40 Hz fit"}
    colours = {"seizure": "#c2410c", "control": "#64748b"}
    for ax, c in zip(axes.flat, FEATS):
        for kind, col in colours.items():
            # one value per event per bin, then mean and 95% CI across events
            e = traj[traj.kind == kind].groupby(["event", "bin"])[f"z_{c}"].mean().unstack("event")
            if e.empty:
                continue
            m, n = e.mean(axis=1), e.notna().sum(axis=1)
            ci = 1.96 * e.std(axis=1) / np.sqrt(n)
            lab = f"before seizure (n={e.shape[1]})" if kind == "seizure" else f"seizure-free control (n={e.shape[1]})"
            ax.plot(m.index, m, color=col, label=lab, lw=2)
            ax.fill_between(m.index, m - ci, m + ci, color=col, alpha=0.2, lw=0)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(titles[c])
        ax.set_ylabel("z vs patient's seizure-free baseline")
    for ax in axes[1]:
        ax.set_xlabel("minutes before onset (control: before end of recording)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("REAL CHB-MIT DATA: aperiodic parameters in the hour before seizure onset (mean ± 95% CI)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    log_output("preictal_trajectory", RESULTS)
    d, keep = load_analysis_windows(features_path(liu=True), verbose=False)
    print("patients with a seizure-free baseline:", sorted(d[d.label == "interictal"].patient.unique()))
    jobs, skipped = [], []
    for pid in LIU_PATIENTS:
        if os.path.isdir(f"{DATA}/{pid}"):
            j, s = seizure_jobs(pid)
            jobs += j
            skipped += s
    print(len(jobs), "lead seizures with >= 80% of the preceding hour recorded;", len(skipped), "skipped")
    for sid, why in skipped:
        print("  skipped", sid, "-", why)
    res = Parallel(n_jobs=N_JOBS, verbose=5)(delayed(run_seizure)(*j) for j in jobs)
    traj = pd.concat([add_ap_power(pd.DataFrame([r for rows in res for r in rows])), control_rows(d)], ignore_index=True)
    base = d[d.label == "interictal"]
    traj = zscore(traj, base)
    tr = trends(traj)
    cmp = compare(tr)
    os.makedirs(RESULTS, exist_ok=True)
    traj.to_csv(f"{RESULTS}/preictal_trajectory.csv", index=False)
    tr.to_csv(f"{RESULTS}/preictal_trend.csv", index=False)
    cmp.to_csv(f"{RESULTS}/preictal_summary.csv", index=False)
    print("\n========== PRE-SEIZURE TREND (REAL DATA) ==========")
    print("rho = Spearman correlation with time to onset (>0 = rises towards onset);"
          " delta = last 10 min minus first 10 min, in baseline SDs")
    print(cmp.round(3).to_string(index=False))
    plot(traj, f"{FIGURES}/preictal_trajectory.png")
    print("saved", f"{RESULTS}/preictal_trajectory.csv, preictal_trend.csv, preictal_summary.csv,"
          f" {FIGURES}/preictal_trajectory.png")
