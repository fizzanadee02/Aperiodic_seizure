import pandas as pd

d = pd.read_csv("results/chbmit_features.csv")
print("columns:", list(d.columns))
print("has 'overlap' column:", "overlap" in d.columns, "| has 'file_start' column:", "file_start" in d.columns)
print("patients:", sorted(d.patient.unique()), "| windows:", len(d))

t = d.groupby(["patient", "label"]).agg(
    windows=("exponent", "size"),
    exp_2_20=("exponent", "median"),
    exp_2_40=("exponent_wide", "median"),
    r2=("r2", "median")).round(2)
print("\nmedians per patient and state:")
print(t.to_string())

ictal_files = d[d.label == "ictal"].groupby("patient").file.nunique()
all_files = d.groupby("patient").file.nunique()
print("\nfiles per patient (with ictal windows / all):")
print(pd.DataFrame({"seizure_files": ictal_files, "all_files": all_files}).fillna(0).astype(int).to_string())
print("\nfailed fits:", int(d["exponent"].isna().sum()), "of", len(d))