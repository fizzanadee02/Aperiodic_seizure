import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from common import FIGURES, LIU_RESULTS, features_path, load_analysis_windows, log_output
from analyze import detection_table

SETTINGS = {"": "10 s windows, no overlap", "_step1": "10 s windows, 90% overlap (as Liu et al.)"}


def summarise(t):
    """Mean over patients for each classifier x feature set, with a Wilcoxon test of random vs LOSO."""
    rows = []
    for (cname, fname), g in t.groupby(["classifier", "features"], sort=False):
        diff = g.random_10fold - g.leave_one_seizure_out
        p = wilcoxon(diff).pvalue if len(diff) >= 5 and not np.allclose(diff, 0) else float("nan")
        rows.append(dict(classifier=cname, features=fname, patients=len(g),
                         random_10fold=g.random_10fold.mean(), leave_one_seizure_out=g.leave_one_seizure_out.mean(),
                         gap=diff.mean(), random_higher_in=int((diff > 0).sum()), wilcoxon_p=p))
    return pd.DataFrame(rows)


def report(t):
    print("\n========== DETECTION CHECK: random 10-fold vs leave-one-seizure-out (balanced accuracy) ==========")
    if t.empty:
        print("not enough seizures per patient")
        return
    print(summarise(t).round(3).to_string(index=False))
    print("\nper patient (exponent + offset):")
    print(t[t.features == "exponent + offset"].drop(columns="features").round(3).to_string(index=False))
    print("\nRandom folds put windows of the same seizure in training and test; leave-one-seizure-out is the honest "
          "estimate for new seizures. Compare the no-overlap and --step 1 (90% overlap, as in "
          "Liu et al.) runs to see how much overlap adds.")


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
                ax.annotate(r.patient[3:], (r.random_10fold, r.leave_one_seizure_out), fontsize=7,
                            xytext=(3, 2), textcoords="offset points")
            ax.set_xlim(0.3, 1.01)
            ax.set_ylim(0.3, 1.01)
            ax.set_title(f"{clf}, exponent + offset\n{SETTINGS[tag]}  (mean gap "
                         f"{(g.random_10fold - g.leave_one_seizure_out).mean():+.3f}, n={len(g)})", fontsize=9)
            ax.set_xlabel("random 10-fold balanced accuracy")
            ax.set_ylabel("leave-one-seizure-out")
    fig.suptitle("REAL CHB-MIT DATA: below the diagonal = random folds overestimate", fontsize=10)
    fig.tight_layout()
    os.makedirs(FIGURES, exist_ok=True)
    fig.savefig(f"{FIGURES}/detection_leakage.png", dpi=150)
    print("saved", f"{FIGURES}/detection_leakage.png")


if __name__ == "__main__":
    runs = {}
    for tag in SETTINGS:
        path = features_path(liu=True, step=1 if tag else 10)
        if not os.path.exists(path):
            print(f"skipping {path}: run extract_features.py --liu{' --step 1' if tag else ''}")
            continue
        log_output("evaluate" + tag, LIU_RESULTS)
        print("features:", path)
        t = runs[tag] = detection_table(load_analysis_windows(path)[0])
        report(t)
        t.to_csv(f"{LIU_RESULTS}/detection_check{tag}.csv", index=False)
        if not t.empty:
            summarise(t).to_csv(f"{LIU_RESULTS}/detection_summary{tag}.csv", index=False)
        print("saved", f"{LIU_RESULTS}/detection_check{tag}.csv")
        sys.stdout = sys.__stdout__
    if runs:
        plot(runs)