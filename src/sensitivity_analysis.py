import itertools
import os
import sys
import warnings
import numpy as np
import pandas as pd
from common import RESULTS, FIGURES, MIN_R2, load_analysis_windows, features_path, log_output
import analyze
from analyze import mixed_model, artifact_flags, KEYS, header

OUT = f"{RESULTS}/sensitivity_analysis"
FORKS = {"spectrum": ["welch", "multitaper"], "range": ["2-20", "2-40"], "peaks": [4, 8],
         "baseline": ["preictal", "seizure-free"], "r2": ["all", f">={MIN_R2}"], "muscle": ["keep", "drop"],
         "aggregate": ["median", "mean"]}
FORK_LABEL = {"spectrum": "Spectrum: multitaper", "range": "Fit range: 2-40 Hz", "peaks": "Peak limit: 8",
              "baseline": "Baseline: seizure-free", "r2": f"R2 >= {MIN_R2} only", "muscle": "Muscle windows dropped",
              "aggregate": "Aggregate: mean"}
MEASURE_COL = {"exponent": {"2-20": ("exponent", "r2"), "2-40": ("exponent_wide", "r2_wide")},
               "offset": {"2-20": ("offset", "r2"), "2-40": ("offset_wide", "r2_wide")}}
DEFAULT = dict(spectrum="welch", range="2-20", peaks=4, baseline="preictal", r2="all", muscle="keep",
               aggregate="median")          # = the main analysis in analyze.py
# colours (validated reference palette): diverging blue / orange around a neutral grey
POS, NEG, MID, INK, INK2, GRID = "#257de0", "#f47230", "#efefef", "#191919", "#666666", "#e7e7e7"


#data
def load_all():
    data = {}
    for spec, peaks in itertools.product(FORKS["spectrum"], FORKS["peaks"]):
        path = features_path(spec, peaks if peaks != 4 else None)
        if not os.path.exists(path):
            raise SystemExit(f"missing {path}; run extract_features.py"
                             + (" --multitaper" if spec == "multitaper" else "") + (" --max-peaks 8" if peaks == 8 else ""))
        d, keep = load_analysis_windows(path, verbose=False)
        d["muscle"] = artifact_flags(d).values
        data[(spec, peaks)] = d
        print(f"{path}: {len(d)} windows, {len(keep)} patients | windows at the {peaks}-peak cap: "
              f"{100 * (d.n_peaks == peaks).mean():.0f}% (2-20 Hz), {100 * (d.n_peaks_wide == peaks).mean():.0f}% (2-40 Hz)")
    return data


def seizure_changes(d, col, r2col, baseline, r2, muscle, aggregate):
    """analyze.seizure_changes after the R2 and muscle forks; the baseline column is called 'base' here."""
    d = d[~d.muscle] if muscle == "drop" else d
    d = d.assign(v=d[col].where(d[r2col] >= MIN_R2) if r2 != "all" else d[col])
    s = analyze.seizure_changes(d, "v", baseline, aggregate)
    return s.rename(columns={"preictal": "base"})[KEYS + ["ictal", "base", "ictal_minus_pre"]]


def run_sensitivity_analysis(data):
    specs, seiz = [], []
    names = list(FORKS)
    for i, combo in enumerate(itertools.product(*FORKS.values())):
        f = dict(zip(names, combo))
        d = data[(f["spectrum"], f["peaks"])]
        for measure, cols in MEASURE_COL.items():
            col, r2col = cols[f["range"]]
            s = seizure_changes(d, col, r2col, f["baseline"], f["r2"], f["muscle"], f["aggregate"])
            r = mixed_model(s)
            pm = s.groupby("patient").ictal_minus_pre.mean()
            specs.append(dict(spec=i, measure=measure, **f, seizures=r["seizures"], patients=r["patients"],
                              mean=r.get("mean"), ci_low=r.get("ci_low"), ci_high=r.get("ci_high"),
                              p_mean=r.get("p_mean"), icc=r.get("icc"), p_patient_effect=r.get("p_patient_effect"),
                              sd_between=r.get("sd_between"), sd_within=r.get("sd_within"),
                              seizures_up=int((s.ictal_minus_pre > 0).sum()), patients_up=int((pm > 0).sum()),
                              is_main=all(f[k] == v for k, v in DEFAULT.items())))
            seiz.append(s.assign(spec=i, measure=measure))
    return pd.DataFrame(specs), pd.concat(seiz, ignore_index=True)


#statistics
def patient_matrix(seiz, measure):
    """patients x specs matrix of per-patient mean change."""
    return seiz[seiz.measure == measure].groupby(["patient", "spec"]).ictal_minus_pre.mean().unstack()


def sign_flip(seiz, specs, measure):
    """Exact sign-flip permutation test with the PATIENT as the unit (2^n_patients flips).
    Per analysis: is the mean of patient means different from 0?
    Joint (the same flip applied to every analysis, so the dependence between analyses is kept):
      (a) the median over analyses of the mean of patient means, and
      (b) the number of analyses significant at p < 0.05, compared with their flip distributions."""
    M = patient_matrix(seiz, measure)
    M = M.dropna()                                          # patients present in every analysis
    n = len(M)
    flips = np.array(list(itertools.product([1, -1], repeat=n)))          # 2^n x n
    stat = flips @ M.values / n                                           # flips x specs (mean of patient means)
    obs = stat[0]                                                         # all +1 = observed
    p_spec = (np.abs(stat) >= np.abs(obs) - 1e-12).mean(axis=0)
    crit = np.quantile(np.abs(stat), 0.95, axis=0)                        # per-analysis 5% critical value
    n_sig = (np.abs(stat) > crit).sum(axis=1)
    med = np.median(stat, axis=1)
    p_med = (np.abs(med) >= abs(med[0]) - 1e-12).mean()
    p_nsig = (n_sig >= n_sig[0]).mean()
    per = pd.DataFrame({"spec": M.columns, "mean_of_patient_means": obs, "p_signflip": p_spec})
    joint = dict(measure=measure, patients=n, flips=len(flips), analyses=M.shape[1],
                 median_effect=med[0], p_median_effect=p_med,
                 analyses_significant=int(n_sig[0]), expected_under_null=float(n_sig.mean()),
                 p_analyses_significant=p_nsig,
                 analyses_positive=int((obs > 0).sum()))
    return per, joint


def variance_by_fork(specs, seiz, measure):
    """(a) group-level estimate across the 128 analyses: share of its variance from each fork (main effects,
    balanced design so the sums of squares add up) and from all interactions together;
    (b) per-patient estimates (patients x analyses): share from patient, from each fork, from
    patient x fork interactions, and the rest."""
    s = specs[specs.measure == measure]
    y = s["mean"].values
    tot = ((y - y.mean()) ** 2).sum()
    rows = []
    main = 0.0
    for k in FORKS:
        ss = s.groupby(k)["mean"].apply(lambda g: len(g) * (g.mean() - y.mean()) ** 2).sum()
        main += ss
        rows.append(dict(level="group estimate", source=k, share=ss / tot))
    rows.append(dict(level="group estimate", source="interactions", share=1 - main / tot))
    M = patient_matrix(seiz, measure).dropna()
    long = M.stack().rename("y").reset_index().merge(s[["spec", *FORKS]], on="spec")
    g = long.y.mean()
    tot = ((long.y - g) ** 2).sum()
    ss_pat = long.groupby("patient").y.apply(lambda q: len(q) * (q.mean() - g) ** 2).sum()
    rows.append(dict(level="per-patient estimate", source="patient", share=ss_pat / tot))
    used = ss_pat
    for k in FORKS:
        ss_k = long.groupby(k).y.apply(lambda q: len(q) * (q.mean() - g) ** 2).sum()
        cell = long.groupby(["patient", k]).y.transform("mean")
        pm = long.groupby("patient").y.transform("mean")
        km = long.groupby(k).y.transform("mean")
        ss_int = ((cell - pm - km + g) ** 2).sum()
        rows.append(dict(level="per-patient estimate", source=k, share=ss_k / tot))
        rows.append(dict(level="per-patient estimate", source=f"patient x {k}", share=ss_int / tot))
        used += ss_k + ss_int
    rows.append(dict(level="per-patient estimate", source="higher-order rest", share=1 - used / tot))
    return pd.DataFrame(rows).assign(measure=measure)


# detection mini-sensitivity_analysis
def detection_sensitivity_analysis(data):
    """Ictal vs preictal classifiers per patient (as analyze.detection_check) over spectrum x peak limit x
    features x classifier = 24 analyses, each scored with random 10-fold and leave-one-seizure-out CV."""
    t = pd.concat([analyze.detection_table(d).assign(spectrum=spec, peaks=peaks) for (spec, peaks), d in data.items()],
                  ignore_index=True)
    t["gap"] = t.random_10fold - t.leave_one_seizure_out
    return t


#figures
def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_spec_curve(specs, measure, ylabel, fname, plt):
    s = specs[specs.measure == measure].sort_values("mean").reset_index(drop=True)
    x = np.arange(len(s))
    fig, (ax, axi) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1.6]))
    style(ax)
    sig = s.ci_low.gt(0) | s.ci_high.lt(0)
    col = np.where(~sig, "#9c9c9c", np.where(s["mean"] > 0, POS, NEG))
    ax.vlines(x, s.ci_low, s.ci_high, color=col, lw=1, alpha=0.6)
    ax.scatter(x, s["mean"], c=col, s=12, zorder=3, edgecolors="white", linewidths=0.4)
    main = s.index[s.is_main][0]
    ax.scatter([main], [s.loc[main, "mean"]], s=70, facecolors="none", edgecolors=INK, lw=1.2, zorder=4)
    ax.annotate("main analysis", (main, s.loc[main, "mean"]), xytext=(6, 10), textcoords="offset points",
                fontsize=8, color=INK)
    ax.axhline(0, color=INK2, lw=0.8, ls="--")
    ax.set_ylabel(ylabel, fontsize=9, color=INK)
    n_pos, n_sig_pos, n_sig_neg = int((s["mean"] > 0).sum()), int((sig & (s["mean"] > 0)).sum()), int((sig & (s["mean"] < 0)).sum())
    ax.set_title(f"REAL DATA (CHB-MIT, 10 patients): {measure} change, ictal - baseline, 128 analyses. "
                 f"Positive in {n_pos}; 95% CI excludes 0: {n_sig_pos} up (blue), {n_sig_neg} down (orange)",
                 fontsize=9, loc="left", color=INK)
    for j, k in enumerate(FORKS):
        on = (s[k] == FORKS[k][1]).values
        axi.scatter(x[on], np.full(on.sum(), j), s=7, color=INK, marker="s")
        axi.scatter(x[~on], np.full((~on).sum(), j), s=7, color="#d9d9d9", marker="s")
    axi.set_yticks(range(len(FORKS)))
    axi.set_yticklabels([FORK_LABEL[k] for k in FORKS], fontsize=8, color=INK)
    axi.invert_yaxis()
    for side in ("top", "right", "left"):
        axi.spines[side].set_visible(False)
    axi.tick_params(colors=INK2, labelsize=8, left=False)
    axi.set_xlabel("analyses, sorted by estimate (black square = alternative choice; grey = main-analysis choice)",
                   fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(f"{FIGURES}/{fname}", dpi=200)
    plt.close(fig)
    print("saved", f"{FIGURES}/{fname}")


def fig_stability(seiz, specs, plt):
    from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", [NEG, MID, POS])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw=dict(width_ratios=[1, 1]))
    for ax, measure in zip(axes, ["exponent", "offset"]):
        M = patient_matrix(seiz, measure)
        order_specs = specs[specs.measure == measure].set_index("spec")["mean"].sort_values().index
        M = M[order_specs]
        frac = (M > 0).mean(axis=1)
        M = M.loc[frac.sort_values().index]
        lim = np.nanpercentile(np.abs(M.values), 98)
        im = ax.imshow(M.values, aspect="auto", cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), interpolation="nearest")
        ax.set_yticks(range(len(M)))
        ax.set_yticklabels([f"{p}  ({100 * frac[p]:.0f}% up)" for p in M.index], fontsize=8, color=INK)
        ax.set_xticks([])
        ax.set_xlabel("128 analyses, sorted by group estimate", fontsize=8, color=INK2)
        ax.set_title(f"REAL DATA: per-patient mean {measure} change", fontsize=9, loc="left", color=INK)
        for side in ax.spines.values():
            side.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.ax.tick_params(labelsize=7, colors=INK2)
        cb.set_label("ictal - baseline (blue = up, orange = down)", fontsize=7, color=INK2)
    fig.tight_layout()
    fig.savefig(f"{FIGURES}/sensitivity_analysis_patient_stability.png", dpi=200)
    plt.close(fig)
    print("saved", f"{FIGURES}/sensitivity_analysis_patient_stability.png")


def fig_variance(var, plt):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, measure in zip(axes, ["exponent", "offset"]):
        sh = var[(var.measure == measure) & (var.level == "per-patient estimate")].set_index("source").share
        # one bar per fork: its main effect and its interaction with patient, plus patient and the rest
        labels = ["patient", *FORKS, "rest"]
        main = [sh["patient"], *(sh[k] for k in FORKS), sh["higher-order rest"]]
        inter = [0.0, *(sh[f"patient x {k}"] for k in FORKS), 0.0]
        y = np.arange(len(labels))
        ax.barh(y, 100 * np.array(main), color=POS, height=0.6, label="main effect")
        ax.barh(y, 100 * np.array(inter), left=100 * np.array(main), color=NEG, height=0.6,
                label="x patient (changes who goes up or down)", edgecolor="white", linewidth=1)
        for yi, (m, i) in enumerate(zip(main, inter)):
            ax.text(100 * (m + i) + 0.8, yi, f"{100 * (m + i):.0f}%", va="center", fontsize=8, color=INK)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8, color=INK)
        ax.invert_yaxis()
        style(ax)
        ax.yaxis.grid(False)
        ax.xaxis.grid(True, color=GRID, lw=0.6)
        ax.set_xlabel("% of variance in per-patient estimates (patients x 128 analyses)", fontsize=8, color=INK2)
        ax.set_title(f"REAL DATA: {measure}. What moves each patient's estimate across the 128 analyses",
                     fontsize=9, loc="left", color=INK)
        ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{FIGURES}/sensitivity_analysis_variance_by_fork.png", dpi=200)
    plt.close(fig)
    print("saved", f"{FIGURES}/sensitivity_analysis_variance_by_fork.png")


def fig_detection(det, plt):
    s = det.groupby(["spectrum", "peaks", "features", "classifier"]).agg(
        random=("random_10fold", "mean"), loso=("leave_one_seizure_out", "mean")).reset_index()
    s = s.sort_values("loso").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    style(ax)
    x = np.arange(len(s))
    ax.vlines(x, s.loso, s.random, color="#c2c2c2", lw=2)
    ax.scatter(x, s.random, color=NEG, s=30, zorder=3, label="random 10-fold", edgecolors="white", lw=0.6)
    ax.scatter(x, s.loso, color=POS, s=30, zorder=3, label="leave-one-seizure-out", edgecolors="white", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{dict(welch='Welch', multitaper='MT')[r.spectrum]}/{r.peaks}pk/{r.features}/{r.classifier}" for r in s.itertuples()],
                       rotation=70, ha="right", fontsize=6.5, color=INK)
    ax.set_ylabel("balanced accuracy, mean of patients", fontsize=9, color=INK)
    gap = s.random - s.loso
    ax.set_title(f"REAL DATA: detection mini-sensitivity_analysis (24 analyses). Random CV higher in {int((gap > 0).sum())} "
                 f"of 24; gap {gap.min():+.3f} to {gap.max():+.3f}", fontsize=9, loc="left", color=INK)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{FIGURES}/sensitivity_analysis_detection.png", dpi=200)
    plt.close(fig)
    print("saved", f"{FIGURES}/sensitivity_analysis_detection.png")


#main
if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    warnings.simplefilter("ignore")
    log_output("sensitivity_analysis")
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIGURES, exist_ok=True)
    pd.set_option("display.width", 220)
    header("SENSITIVITY ANALYSIS: 7 forks, 128 analyses (REAL DATA, CHB-MIT)")
    data = load_all()
    specs, seiz = run_sensitivity_analysis(data)
    specs.to_csv(f"{OUT}/sensitivity_analysis_specs.csv", index=False)
    seiz.to_csv(f"{OUT}/sensitivity_analysis_seizures.csv", index=False)

    joints = []
    for measure in ["exponent", "offset"]:
        s = specs[specs.measure == measure]
        header(f"{measure.upper()}: summary over 128 analyses")
        sig = s.ci_low.gt(0) | s.ci_high.lt(0)
        print(f"group estimate: median {s['mean'].median():+.3f} (range {s['mean'].min():+.3f} to {s['mean'].max():+.3f}); "
              f"positive in {int((s['mean'] > 0).sum())} of {len(s)}; CI excludes 0 in {int(sig.sum())} "
              f"({int((sig & (s['mean'] > 0)).sum())} up, {int((sig & (s['mean'] < 0)).sum())} down)")
        print(f"ICC: median {s.icc.median():.2f} (range {s.icc.min():.2f}-{s.icc.max():.2f}); patient effect "
              f"p < 0.05 in {int((s.p_patient_effect < 0.05).sum())} of {len(s)}")
        print(f"SD of the group estimate across analyses {s['mean'].std():.3f} | seizures up: median {s.seizures_up.median():.0f} of {s.seizures.median():.0f}; "
              f"patients up: median {s.patients_up.median():.0f} of {s.patients.median():.0f}")
        print("main analysis row:")
        print(s[s.is_main][["mean", "ci_low", "ci_high", "icc", "p_patient_effect", "seizures", "seizures_up"]]
              .round(3).to_string(index=False))
        print("mean estimate by fork choice:")
        for k in FORKS:
            g = s.groupby(k)["mean"].median()
            print(f"  {k:9s}: " + " | ".join(f"{lvl}: {v:+.3f}" for lvl, v in g.items()))
        per, joint = sign_flip(seiz, specs, measure)
        specs.loc[specs.measure == measure, "p_signflip"] = specs[specs.measure == measure].spec.map(
            per.set_index("spec").p_signflip).values
        joints.append(joint)
        print(f"sign-flip test (patient = unit, {joint['flips']} exact flips, {joint['patients']} patients): "
              f"median effect {joint['median_effect']:+.3f}, p = {joint['p_median_effect']:.3f} | "
              f"analyses with p < 0.05: {joint['analyses_significant']} of {joint['analyses']} "
              f"(null expectation {joint['expected_under_null']:.1f}), p = {joint['p_analyses_significant']:.3f}")
        M = patient_matrix(seiz, measure)
        frac = (M > 0).mean(axis=1)
        print("patient stability (share of the 128 analyses in which the patient's mean change is positive):")
        print("  " + " | ".join(f"{p} {100 * v:.0f}%" for p, v in frac.sort_values().items()))
        stable = int(((frac >= 0.9) | (frac <= 0.1)).sum())
        print(f"  patients with the same direction in >= 90% of analyses: {stable} of {len(frac)} "
              f"(up: {int((frac >= 0.9).sum())}, down: {int((frac <= 0.1).sum())})")
        frac.rename("share_positive").to_csv(f"{OUT}/patient_stability_{measure}.csv")
    specs.to_csv(f"{OUT}/sensitivity_analysis_specs.csv", index=False)
    pd.DataFrame(joints).to_csv(f"{OUT}/signflip_joint.csv", index=False)

    var = pd.concat([variance_by_fork(specs, seiz, m) for m in ["exponent", "offset"]])
    var.to_csv(f"{OUT}/variance_by_fork.csv", index=False)
    header("VARIANCE BY FORK (share of variance; balanced design)")
    print(var.pivot_table(index=["level", "source"], columns="measure", values="share", sort=False)
          .mul(100).round(1).to_string())

    fig_spec_curve(specs, "exponent", "exponent change (ictal - baseline)\nmixed-model mean, 95% CI",
                   "sensitivity_analysis_spec_curve_exponent.png", plt)
    fig_spec_curve(specs, "offset", "offset change (log10 power)\nmixed-model mean, 95% CI",
                   "sensitivity_analysis_spec_curve_offset.png", plt)
    fig_stability(seiz, specs, plt)
    fig_variance(var, plt)

    if "--no-detection" not in sys.argv:
        header("DETECTION MINI-sensitivity_analysis (spectrum x peaks x features x classifier = 24; random 10-fold vs LOSO)")
        det = detection_sensitivity_analysis(data)
        det.to_csv(f"{OUT}/detection_sensitivity_analysis.csv", index=False)
        s = det.groupby(["spectrum", "peaks", "features", "classifier"]).agg(
            random_10fold=("random_10fold", "mean"), loso=("leave_one_seizure_out", "mean"),
            patients_random_higher=("gap", lambda g: int((g > 0).sum())), patients=("gap", "size")).reset_index()
        s["gap"] = s.random_10fold - s.loso
        print(s.round(3).to_string(index=False))
        print(f"random CV higher than leave-one-seizure-out in {int((s.gap > 0).sum())} of {len(s)} analyses; "
              f"gap median {s.gap.median():+.3f} (range {s.gap.min():+.3f} to {s.gap.max():+.3f})")
        s.to_csv(f"{OUT}/detection_sensitivity_analysis_summary.csv", index=False)
        fig_detection(det, plt)
    print("\nNot run (limitation): knee fork (aperiodic_mode='knee'), which would double the sensitivity_analysis to 256.")