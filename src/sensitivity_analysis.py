"""Sensitivity analysis: the main contrast over every combination of 7 analysis choices (2^7 = 128 analyses).

python src/sensitivity_analysis.py   needs the four feature tables (extract_features.py, --multitaper,
                                     --max-peaks 8, and both); outputs in results/sensitivity_analysis/"""
import itertools
import os
import warnings
import numpy as np
import pandas as pd
from common import RESULTS, FIGURES, MIN_R2, AP_FREQ, load_analysis_windows, features_path, log_output
import analyze
from analyze import mixed_model, artifact_flags, KEYS, header

OUT = f"{RESULTS}/sensitivity_analysis"
FORKS = {"spectrum": ["welch", "multitaper"], "range": ["2-20", "2-40"], "peaks": [4, 8],
         "baseline": ["preictal", "seizure-free"], "r2": ["all", f">={MIN_R2}"], "muscle": ["keep", "drop"],
         "aggregate": ["median", "mean"]}
FORK_LABEL = {"spectrum": "Spectrum: multitaper", "range": "Fit range: 2-40 Hz", "peaks": "Peak limit: 8",
              "baseline": "Baseline: seizure-free", "r2": f"R2 >= {MIN_R2} only", "muscle": "Muscle windows dropped",
              "aggregate": "Aggregate: mean"}
AP = f"ap{AP_FREQ}"
MEASURE_COL = {"exponent": {"2-20": ("exponent", "r2"), "2-40": ("exponent_wide", "r2_wide")},
               "aperiodic power": {"2-20": (AP, "r2"), "2-40": (f"{AP}_wide", "r2_wide")},
               "offset": {"2-20": ("offset", "r2"), "2-40": ("offset_wide", "r2_wide")}}
DEFAULT = dict(spectrum="welch", range="2-20", peaks=4, baseline="preictal", r2="all", muscle="keep", aggregate="median")
POS, NEG, MID, INK, INK2, GRID = "#257de0", "#f47230", "#efefef", "#191919", "#666666", "#e7e7e7"


def load_all():
    data = {}
    for spec, peaks in itertools.product(FORKS["spectrum"], FORKS["peaks"]):
        path = features_path(spec, peaks if peaks != 4 else None)
        if not os.path.exists(path):
            raise SystemExit(f"missing {path}: run extract_features.py"
                             + (" --multitaper" if spec == "multitaper" else "") + (" --max-peaks 8" if peaks == 8 else ""))
        d = load_analysis_windows(path, verbose=False)[0]
        data[(spec, peaks)] = d.assign(muscle=artifact_flags(d).values)
        print(f"{path}: {len(d)} windows | at the {peaks}-peak cap: {100 * (d.n_peaks == peaks).mean():.0f}%")
    return data


def run(data):
    specs, seiz = [], []
    for i, combo in enumerate(itertools.product(*FORKS.values())):
        f = dict(zip(FORKS, combo))
        d = data[(f["spectrum"], f["peaks"])]
        d = d[~d.muscle] if f["muscle"] == "drop" else d
        for measure, cols in MEASURE_COL.items():
            col, r2col = cols[f["range"]]
            v = d[col].where(d[r2col] >= MIN_R2) if f["r2"] != "all" else d[col]
            s = analyze.seizure_changes(d.assign(v=v), "v", f["baseline"], f["aggregate"])
            r, pm = mixed_model(s), s.groupby("patient").ictal_minus_pre.mean()
            specs.append(dict(spec=i, measure=measure, **f, **{k: r.get(k) for k in
                              ["seizures", "patients", "mean", "ci_low", "ci_high", "p_mean", "icc", "p_patient_effect"]},
                              seizures_up=int((s.ictal_minus_pre > 0).sum()), patients_up=int((pm > 0).sum()),
                              is_main=f == DEFAULT))
            seiz.append(s.assign(spec=i, measure=measure))
    return pd.DataFrame(specs), pd.concat(seiz, ignore_index=True)


def patient_matrix(seiz, measure):
    """patients x analyses: per-patient mean change."""
    return seiz[seiz.measure == measure].groupby(["patient", "spec"]).ictal_minus_pre.mean().unstack()


def sign_flip(seiz, measure):
    """Exact sign-flip test, patient = unit (2^n flips), the same flip applied to every analysis so their
    dependence is kept: per analysis p, and the number of analyses significant vs its null distribution."""
    M = patient_matrix(seiz, measure).dropna()
    flips = np.array(list(itertools.product([1, -1], repeat=len(M))))
    stat = flips @ M.values / len(M)                        # flips x analyses; row 0 = observed
    n_sig = (np.abs(stat) > np.quantile(np.abs(stat), 0.95, axis=0)).sum(axis=1)
    p = (np.abs(stat) >= np.abs(stat[0]) - 1e-12).mean(axis=0)
    return p, dict(measure=measure, patients=len(M), analyses=M.shape[1], significant=int(n_sig[0]),
                   expected_under_null=float(n_sig.mean()), p_count=float((n_sig >= n_sig[0]).mean()))


def variance_by_fork(specs, seiz, measure):
    """Share of the variance of per-patient estimates (patients x 128) from patient, each fork, each
    patient x fork interaction, and the rest (balanced design: sums of squares add up)."""
    long = patient_matrix(seiz, measure).dropna().stack().rename("y").reset_index().merge(
        specs[specs.measure == measure][["spec", *FORKS]], on="spec")
    g, tot = long.y.mean(), ((long.y - long.y.mean()) ** 2).sum()
    ss = lambda keys: (long.groupby(keys).y.transform("mean") - g).pow(2).sum()
    rows = {"patient": ss("patient")}
    for k in FORKS:
        rows[k] = ss(k)
        rows[f"patient x {k}"] = ss(["patient", k]) - rows["patient"] - rows[k]
    rows["rest"] = tot - sum(rows.values())
    return pd.DataFrame({"source": list(rows), "share": np.array(list(rows.values())) / tot, "measure": measure})


# ---------------------------------------------------------------- figures
def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_spec_curve(specs, measure, plt):
    s = specs[specs.measure == measure].sort_values("mean").reset_index(drop=True)
    x, sig = np.arange(len(s)), s.ci_low.gt(0) | s.ci_high.lt(0)
    col = np.where(~sig, "#9c9c9c", np.where(s["mean"] > 0, POS, NEG))
    fig, (ax, axi) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1.6]))
    style(ax)
    ax.vlines(x, s.ci_low, s.ci_high, color=col, lw=1, alpha=0.6)
    ax.scatter(x, s["mean"], c=col, s=12, zorder=3)
    main = s.index[s.is_main][0]
    ax.scatter([main], [s.loc[main, "mean"]], s=70, facecolors="none", edgecolors=INK, lw=1.2, zorder=4)
    ax.annotate("main analysis", (main, s.loc[main, "mean"]), xytext=(6, 10), textcoords="offset points", fontsize=8)
    ax.axhline(0, color=INK2, lw=0.8, ls="--")
    ax.set_ylabel(f"{measure} change (ictal - baseline)\nmixed-model mean, 95% CI", fontsize=9)
    ax.set_title(f"REAL DATA (CHB-MIT, 10 patients), {len(s)} analyses: CI above 0 in {int((sig & (s['mean'] > 0)).sum())}, "
                 f"below 0 in {int((sig & (s['mean'] < 0)).sum())}", fontsize=9, loc="left")
    for j, k in enumerate(FORKS):
        on = (s[k] == FORKS[k][1]).values
        axi.scatter(x, np.full(len(x), j), s=7, marker="s", color=np.where(on, INK, "#d9d9d9"))
    axi.set_yticks(range(len(FORKS)), [FORK_LABEL[k] for k in FORKS], fontsize=8)
    axi.invert_yaxis()
    for side in ("top", "right", "left"):
        axi.spines[side].set_visible(False)
    axi.set_xlabel("analyses sorted by estimate (black = alternative choice)", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(f"{FIGURES}/sensitivity_spec_curve_{measure.replace(' ', '_')}.png", dpi=200)
    plt.close(fig)


def fig_stability(seiz, specs, plt):
    from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
    measures = list(MEASURE_COL)
    fig, axes = plt.subplots(1, len(measures), figsize=(6 * len(measures), 4.4))
    for ax, measure in zip(axes, measures):
        M = patient_matrix(seiz, measure)[specs[specs.measure == measure].set_index("spec")["mean"].sort_values().index]
        frac = (M > 0).mean(axis=1).sort_values()
        lim = np.nanpercentile(np.abs(M.values), 98)
        im = ax.imshow(M.loc[frac.index].values, aspect="auto", interpolation="nearest", norm=TwoSlopeNorm(0, -lim, lim),
                       cmap=LinearSegmentedColormap.from_list("div", [NEG, MID, POS]))
        ax.set_yticks(range(len(frac)), [f"{p}  ({100 * v:.0f}% up)" for p, v in frac.items()], fontsize=8)
        ax.set_xticks([])
        ax.set_xlabel("128 analyses, sorted by group estimate", fontsize=8, color=INK2)
        ax.set_title(f"REAL DATA: per-patient {measure} change", fontsize=9, loc="left")
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).set_label("blue = up, orange = down", fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{FIGURES}/sensitivity_patient_stability.png", dpi=200)
    plt.close(fig)


def fig_variance(var, plt):
    measures = list(MEASURE_COL)
    fig, axes = plt.subplots(1, len(measures), figsize=(5.5 * len(measures), 4.2))
    for ax, measure in zip(axes, measures):
        sh = var[var.measure == measure].set_index("source").share
        labels = ["patient", *FORKS, "rest"]
        main = np.array([sh["patient"], *(sh[k] for k in FORKS), sh["rest"]])
        inter = np.array([0, *(sh[f"patient x {k}"] for k in FORKS), 0])
        y = np.arange(len(labels))
        ax.barh(y, 100 * main, color=POS, height=0.6, label="main effect")
        ax.barh(y, 100 * inter, left=100 * main, color=NEG, height=0.6, label="x patient")
        for yi, v in enumerate(main + inter):
            ax.text(100 * v + 0.8, yi, f"{100 * v:.0f}%", va="center", fontsize=8)
        ax.set_yticks(y, labels, fontsize=8)
        ax.invert_yaxis()
        style(ax)
        ax.set_xlabel("% of variance in per-patient estimates", fontsize=8, color=INK2)
        ax.set_title(f"REAL DATA: {measure}", fontsize=9, loc="left")
        ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{FIGURES}/sensitivity_variance_by_fork.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    warnings.simplefilter("ignore")
    log_output("sensitivity_analysis")
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIGURES, exist_ok=True)
    header("SENSITIVITY ANALYSIS: 7 choices, 128 analyses (REAL DATA, CHB-MIT)")
    specs, seiz = run(load_all())
    joints, var = [], []
    for measure in MEASURE_COL:
        s = specs[specs.measure == measure]
        sig = s.ci_low.gt(0) | s.ci_high.lt(0)
        p, joint = sign_flip(seiz, measure)
        specs.loc[s.index, "p_signflip"] = p
        frac = (patient_matrix(seiz, measure) > 0).mean(axis=1)
        header(measure.upper())
        print(f"group estimate: median {s['mean'].median():+.3f} (range {s['mean'].min():+.3f} to {s['mean'].max():+.3f}); "
              f"CI above 0 in {int((sig & (s['mean'] > 0)).sum())}, below 0 in {int((sig & (s['mean'] < 0)).sum())} of {len(s)}")
        print(f"patient effect p < 0.05 in {int((s.p_patient_effect < 0.05).sum())} of {len(s)}; ICC median {s.icc.median():.2f}")
        print(f"sign-flip: {joint['significant']} analyses significant ({joint['expected_under_null']:.1f} expected), p = {joint['p_count']:.3f}")
        print("share of analyses with the patient's change positive: " +
              " | ".join(f"{k} {100 * v:.0f}%" for k, v in frac.sort_values().items()))
        print(f"patients with one direction in >= 90% of analyses: {int(((frac >= 0.9) | (frac <= 0.1)).sum())} of {len(frac)}")
        print("median estimate per choice: " + " | ".join(
            f"{k} " + "/".join(f"{v:+.2f}" for v in s.groupby(k)["mean"].median()) for k in FORKS))
        joints.append(joint)
        var.append(variance_by_fork(specs, seiz, measure))
        frac.rename("share_positive").to_csv(f"{OUT}/patient_stability_{measure.replace(' ', '_')}.csv")
        fig_spec_curve(specs, measure, plt)
    var = pd.concat(var)
    header("VARIANCE OF PER-PATIENT ESTIMATES BY SOURCE (%)")
    print(var.pivot(index="source", columns="measure", values="share").mul(100).round(1).to_string())
    specs.to_csv(f"{OUT}/specs.csv", index=False)
    pd.DataFrame(joints).to_csv(f"{OUT}/signflip.csv", index=False)
    var.to_csv(f"{OUT}/variance_by_fork.csv", index=False)
    fig_stability(seiz, specs, plt)
    fig_variance(var, plt)
    print(f"\nsaved {OUT}/ (specs, signflip, variance_by_fork, patient_stability_*) and {FIGURES}/sensitivity_*.png")
    print("Not run (limitation): the knee aperiodic mode, which would double the analyses to 256.")
