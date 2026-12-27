"""Detection check against Liu et al. (2023): does random 10-fold CV overstate seizure detection from aperiodic
features? Per-patient classifiers, random 10-fold vs leave-one-seizure-out, without and with Liu's 90% window
overlap. Needs extract_features.py --liu (and --liu --step 1). Outputs in results/liu/."""
import os
from common import FIGURES, LIU_RESULTS, features_path, load_analysis_windows, log_output
from analyze import detection_table, detection_summary

SETTINGS = {"": "10 s windows, no overlap", "_step1": "10 s windows, 90% overlap (as Liu et al.)"}


def report(t):
    print("\n========== DETECTION CHECK: random 10-fold vs leave-one-seizure-out (balanced accuracy) ==========")
    if t.empty:
        print("not enough seizures per patient")
        return
    print(detection_summary(t).round(3).to_string(index=False))
    print("\nper patient (exponent + offset):")
    print(t[t.features == "exponent + offset"].drop(columns="features").round(3).to_string(index=False))


def plot(runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(runs), 2, figsize=(9, 4.3 * len(runs)), squeeze=False)
    for row, (tag, t) in zip(axes, runs.items()):
        for ax, clf in zip(row, ["linear SVM", "3-NN"]):
            g = t[(t.classifier == clf) & (t.features == "exponent + offset")]
            ax.plot([0.3, 1], [0.3, 1], color="k", lw=0.7, ls="--")
            ax.scatter(g.random_10fold, g.leave_one_seizure_out, color="#c2410c", s=30)
            for r in g.itertuples():
                ax.annotate(r.patient[3:], (r.random_10fold, r.leave_one_seizure_out), fontsize=7, xytext=(3, 2),
                            textcoords="offset points")
            ax.set(xlim=(0.3, 1.01), ylim=(0.3, 1.01), xlabel="random 10-fold balanced accuracy", ylabel="leave-one-seizure-out",
                   title=f"{clf}, exponent + offset\n{SETTINGS[tag]} (mean gap {(g.random_10fold - g.leave_one_seizure_out).mean():+.3f})")
    fig.suptitle("REAL CHB-MIT DATA: below the diagonal = random folds overestimate", fontsize=10)
    fig.tight_layout()
    os.makedirs(FIGURES, exist_ok=True)
    fig.savefig(f"{FIGURES}/detection_leakage.png", dpi=150)


if __name__ == "__main__":
    runs = {}
    for tag in SETTINGS:
        path = features_path(liu=True, step=1 if tag else 10)
        if not os.path.exists(path):
            print(f"skipping {path}: run extract_features.py --liu{' --step 1' if tag else ''}")
            continue
        log_output("evaluate" + tag, LIU_RESULTS)
        t = runs[tag] = detection_table(load_analysis_windows(path)[0])
        report(t)
        t.to_csv(f"{LIU_RESULTS}/detection_check{tag}.csv", index=False)
        detection_summary(t).to_csv(f"{LIU_RESULTS}/detection_summary{tag}.csv", index=False)
    if runs:
        plot(runs)
