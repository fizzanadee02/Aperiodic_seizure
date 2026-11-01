import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from labels import parse_summary

GAP_S = 3600     # seizure-free windows must be at least this far from any seizure
d = pd.read_csv("results/chbmit_features.csv")
need = {"file_start", "overlap", "exponent", "exponent_wide", "patient", "file", "label", "t0"}
if need - set(d.columns):
    raise SystemExit(f"CSV is from an older extraction, missing {sorted(need - set(d.columns))}. Rerun extract_features.py.")

# 1) inclusion rule: every seizure file in the summary must have contributed ictal windows
print("INCLUSION")
keep = []
for pid in sorted(d.patient.unique()):
    summ = parse_summary(f"data/chb-mit/{pid}/{pid}-summary.txt")
    expected = set(summ.file)
    got = set(d[(d.patient == pid) & (d.label == "ictal")].file)
    miss = sorted(expected - got)
    print(f"  {pid}: {len(got)} of {len(expected)} seizure files present", "-> included" if not miss else f"-> EXCLUDED, missing {miss}")
    if not miss:
        keep.append(pid)
d = d[d.patient.isin(keep)].copy()
print("included patients:", len(keep), keep)

# 2) baseline rule: drop seizure-free windows closer than GAP_S to any ictal window
d["abs_s"] = (pd.to_datetime(d["file_start"], utc=True) - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds() + d["t0"]
drop = np.zeros(len(d), dtype=bool)
print("\nBASELINE RULE (interictal windows kept / total)")
for pid in keep:
    ict = np.sort(d[(d.patient == pid) & (d.label == "ictal")].abs_s.values)
    m = ((d.patient == pid) & (d.label == "interictal")).values
    t = d.abs_s.values[m]
    idx = np.searchsorted(ict, t)
    left = np.where(idx > 0, t - ict[np.clip(idx - 1, 0, len(ict) - 1)], np.inf)
    right = np.where(idx < len(ict), ict[np.clip(idx, 0, len(ict) - 1)] - t, np.inf)
    far = np.minimum(left, right) >= GAP_S
    drop[np.where(m)[0][~far]] = True
    print(f"  {pid}: {int(far.sum())} of {len(far)}")
d = d[~drop]

out_rows, seiz_rows = [], []
for col, name in [("exponent", "2-20 Hz (primary)"), ("exponent_wide", "2-40 Hz (sensitivity)")]:
    print("\n==========", name, "==========")
    med = d.groupby(["patient", "label"])[col].median().unstack()
    n = d.groupby(["patient", "label"]).size().unstack()
    print(med.round(2).to_string())
    for state in ["ictal", "preictal"]:
        diff = (med[state] - med["interictal"]).dropna()
        p = wilcoxon(diff).pvalue if len(diff) >= 5 else float("nan")
        print(f"{state} - interictal per patient:", diff.round(2).to_dict())
        print(f"   positive in {int((diff > 0).sum())} of {len(diff)} patients | median {diff.median():.2f} | Wilcoxon p = {p:.3f}")
    # within-file contrast
    fm = d.groupby(["patient", "file", "label"])[col].median().unstack().dropna(subset=["ictal", "preictal"])
    fm["ictal_minus_pre"] = fm["ictal"] - fm["preictal"]
    per = fm.groupby("patient")["ictal_minus_pre"].mean()
    p = wilcoxon(per).pvalue if len(per) >= 5 else float("nan")
    print(f"within-file ictal - preictal: {len(fm)} seizure files | steeper in {int((fm.ictal_minus_pre > 0).sum())}")
    print("   per-patient mean:", per.round(2).to_dict())
    print(f"   patients with positive mean: {int((per > 0).sum())} of {len(per)} | median {per.median():.2f} | Wilcoxon p = {p:.3f}")
    fm["range"] = name
    seiz_rows.append(fm.reset_index())
    mm = med.reset_index()
    mm["range"] = name
    out_rows.append(mm)

pd.concat(out_rows).to_csv("results/patient_level.csv", index=False)
pd.concat(seiz_rows).to_csv("results/seizure_level.csv", index=False)
print("\nSaved results/patient_level.csv and results/seizure_level.csv")