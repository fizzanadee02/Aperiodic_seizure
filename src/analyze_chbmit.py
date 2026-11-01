import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

d = pd.read_csv("results/chbmit_features.csv")
print("all windows:", len(d))
ok = d[d["r2"] >= 0.85]
print("kept (r2 >= 0.85):", len(ok), "| dropped:", len(d) - len(ok))

# one number per patient per state: the median exponent
med = ok.groupby(["patient", "label"])["exponent"].median().unstack()
print(med.round(2))

for state in ["ictal", "preictal"]:
    diff = (med[state] - med["interictal"]).dropna()
    print(f"\n{state} - interictal, per patient:")
    print(diff.round(2))
    print("patients with exponent change > 0:", int((diff > 0).sum()), "of", len(diff))
    if len(diff) >= 6:
        print("Wilcoxon p =", wilcoxon(diff).pvalue)
    else:
        print("n < 6 patients: no test is meaningful yet")
print("\nShare of windows dropped by the R2 filter:")
d["kept"] = d["r2"] >= 0.85
print((1 - d.groupby(["patient", "label"])["kept"].mean()).round(2))
print("\nSensitivity: all windows, no R2 filter")
med_all = d.groupby(["patient", "label"])["exponent"].median().unstack()
print(med_all.round(2))
for state in ["ictal", "preictal"]:
    diff = (med_all[state] - med_all["interictal"]).dropna()
    print(state, "- interictal:", diff.round(2).to_dict())
import numpy as np
import pandas as pd

d = pd.read_csv("results/chbmit_features.csv")
print("windows:", len(d), "| patients:", d["patient"].nunique())

for col, name in [("exponent", "2-20 Hz (primary)"), ("exponent_wide", "2-40 Hz (sensitivity)")]:
    print("\n==============", name, "==============")

    # 1) per-patient medians and differences from interictal
    med = d.groupby(["patient", "label"])[col].median().unstack()
    print(med.round(2))
    for state in ["ictal", "preictal"]:
        diff = (med[state] - med["interictal"]).dropna()
        print(f"{state} - interictal:", diff.round(2).to_dict())

    # 2) within-file contrast: ictal vs preictal in the SAME recording
    fm = d.groupby(["patient", "file", "label"])[col].median().unstack()
    fm = fm.dropna(subset=["ictal", "preictal"])
    fm["ictal_minus_pre"] = fm["ictal"] - fm["preictal"]
    print(f"\nwithin-file ictal - preictal, {len(fm)} seizure files:")
    print(fm["ictal_minus_pre"].round(2).to_string())
    print("files with ictal steeper (>0):", int((fm["ictal_minus_pre"] > 0).sum()),
          "of", len(fm))
    pat = fm.groupby("patient")["ictal_minus_pre"].mean()
    print("per-patient mean:", pat.round(2).to_dict())