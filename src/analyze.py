import os
import sys
import warnings
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, spearmanr, pearsonr, chi2, t as t_dist
from common import (RESULTS, WIN_S, BANDS, RANGE_NAME, TILT, MIN_R2, ARTIFACT_PCT, FIT_SETTINGS, tilt,
                    load_analysis_windows, features_path, regions_path, log_output)

N_POOL, N_PAT = 10000, 3000      # null contrast: pooled draws, and replicates per patient
OFFSET_NAME = "offset, 2-20 Hz fit"
MEASURES = {"exponent": RANGE_NAME["exponent"], "exponent_wide": RANGE_NAME["exponent_wide"], "offset": OFFSET_NAME}
R2_OF = {"exponent": "r2", "exponent_wide": "r2_wide", "offset": "r2"}
KEYS = ["patient", "file", "seizure"]


def header(title):
    print(f"\n{'=' * 10} {title} {'=' * 10}")


#1. overview
def overview(path):
    d = pd.read_csv(path)
    header("OVERVIEW")
    print("patients:", sorted(d.patient.unique()), "| windows:", len(d))
    t = d.groupby(["patient", "label"]).agg(windows=("exponent", "size"), exp_2_20=("exponent", "median"),
                                            exp_2_40=("exponent_wide", "median"), r2=("r2", "median")).round(2)
    print(t.to_string())
    files = pd.DataFrame({"seizure_files": d[d.label == "ictal"].groupby("patient").file.nunique(),
                          "seizures": d[d.label == "ictal"].groupby("patient").apply(
                              lambda g: g[["file", "seizure"]].drop_duplicates().shape[0]),
                          "all_files": d.groupby("patient").file.nunique()}).fillna(0).astype(int)
    print("\nper patient (seizure files / seizures with ictal windows / all files):\n" + files.to_string())
    print("failed fits: 2-20 Hz", int(d["exponent"].isna().sum()), "| 2-40 Hz",
          int(d["exponent_wide"].isna().sum()), "of", len(d))


#2. fit quality (R2 check 1)
def fit_quality(d):
    header(f"FIT QUALITY BY STATE (R2 check 1; threshold {MIN_R2})")
    cap = FIT_SETTINGS["max_n_peaks"]
    rows = []
    for lab, g in d.groupby("label"):
        rows.append({"state": lab, "windows": len(g),
                     "median R2 2-20": g.r2.median(), f"% R2<{MIN_R2} 2-20": 100 * (g.r2 < MIN_R2).mean(),
                     "median R2 2-40": g.r2_wide.median(), f"% R2<{MIN_R2} 2-40": 100 * (g.r2_wide < MIN_R2).mean(),
                     f"% at {cap}-peak cap 2-20": 100 * (g.n_peaks == cap).mean(),
                     f"% at {cap}-peak cap 2-40": 100 * (g.n_peaks_wide == cap).mean()})
    print(pd.DataFrame(rows).set_index("state").round(2).to_string())
    per = d[d.label.isin(["ictal", "preictal"])].groupby(["patient", "label"]).r2.median().unstack()
    per["ictal - preictal"] = per["ictal"] - per["preictal"]
    print("\nmedian R2 (2-20 Hz) per patient:\n" + per.round(2).to_string())
    print("if ictal fits are much worse than preictal fits, part of an 'exponent change' may be fitting failure")


#helpers: seizure contrasts and statistics
def seizure_changes(d, col, baseline="preictal", agg="median"):
    """One row per seizure: agg of col over its ictal windows minus agg over its baseline windows, which are
    either the preictal windows before it (same file) or all of the patient's seizure-free windows."""
    sz = d[d.seizure > 0]
    ict = sz[sz.label == "ictal"].groupby(KEYS)[col]
    out = pd.DataFrame({"ictal": ict.agg(agg), "n_ictal": ict.size()})
    if baseline == "preictal":
        pre = sz[sz.label == "preictal"].groupby(KEYS)[col]
        out = out.join(pd.DataFrame({"preictal": pre.agg(agg), "n_pre": pre.size()}), how="inner")
    else:                                            # the baseline is the patient's seizure-free median
        out["preictal"] = out.index.get_level_values("patient").map(
            d[d.label == "interictal"].groupby("patient")[col].agg(agg))
        out["n_pre"] = 0
    out = out.dropna(subset=["ictal", "preictal"])
    out["ictal_minus_pre"] = out.ictal - out.preictal
    return out.reset_index()[KEYS + ["ictal", "preictal", "ictal_minus_pre", "n_ictal", "n_pre"]]


def mixed_model(s, y="ictal_minus_pre"):
    """y ~ 1 + (1 | patient). Returns the mean change with its CI, the between- and within-patient SDs,
    the share of variance between patients (ICC), and a likelihood-ratio test for the patient effect."""
    import statsmodels.formula.api as smf
    s = s.dropna(subset=[y])
    res = dict(seizures=len(s), patients=s.patient.nunique())
    if len(s) < 5 or s.patient.nunique() < 3:
        return res
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            md = smf.mixedlm(f"{y} ~ 1", s, groups=s["patient"])
            m = md.fit(reml=True)
            ml = md.fit(reml=False)
            ols = smf.ols(f"{y} ~ 1", s).fit()
        except Exception as e:
            res["error"] = str(e)
            return res
    var_b, var_w = float(m.cov_re.iloc[0, 0]), float(m.scale)
    lr = max(0.0, 2 * (ml.llf - ols.llf))
    lo, hi = m.conf_int().loc["Intercept"]
    res.update(mean=m.fe_params["Intercept"], ci_low=lo, ci_high=hi, p_mean=m.pvalues["Intercept"],
               sd_between=np.sqrt(var_b), sd_within=np.sqrt(var_w), icc=var_b / (var_b + var_w),
               p_patient_effect=0.5 * chi2.sf(lr, 1))      # boundary-corrected LRT
    return res


def describe_model(r):
    if "mean" not in r:
        return f"{r['seizures']} seizures, {r['patients']} patients: model not estimable {r.get('error', '')}".strip()
    return (f"{r['seizures']} seizures, {r['patients']} patients | mean change {r['mean']:+.2f} "
            f"[95% CI {r['ci_low']:+.2f}, {r['ci_high']:+.2f}], p = {r['p_mean']:.3f} | "
            f"between-patient SD {r['sd_between']:.2f}, within SD {r['sd_within']:.2f}, "
            f"ICC {r['icc']:.2f}, patient effect p = {r['p_patient_effect']:.3g}")


def rm_corr(df, x, y, group="patient"):
    """Repeated-measures correlation (within-patient association, Bakdash & Marusich 2017)."""
    g = df.groupby(group).filter(lambda q: len(q) >= 2)
    if g[group].nunique() < 2:
        return np.nan, np.nan, 0
    xc = g[x] - g.groupby(group)[x].transform("mean")
    yc = g[y] - g.groupby(group)[y].transform("mean")
    r = pearsonr(xc, yc)[0]
    dof = len(g) - g[group].nunique() - 1
    p = 2 * t_dist.sf(abs(r) * np.sqrt(dof / max(1e-12, 1 - r * r)), dof)
    return r, p, dof


#3. main contrasts
def contrasts(d):
    out_rows, seiz_rows = [], []
    for col, name in MEASURES.items():
        header(name)
        med = d.groupby(["patient", "label"])[col].median().unstack()
        print(med.round(2).to_string())
        for state in ["ictal", "preictal"]:
            diff = (med[state] - med["interictal"]).dropna()
            p = wilcoxon(diff).pvalue if len(diff) >= 5 else float("nan")
            print(f"{state} - seizure-free, per patient: positive in {int((diff > 0).sum())} of {len(diff)} | "
                  f"median {diff.median():+.2f} | Wilcoxon p = {p:.3f}")
        s = seizure_changes(d, col)
        per = s.groupby("patient").ictal_minus_pre.agg(["mean", "median", "size",
                                                        lambda v: int((v > 0).sum())])
        per.columns = ["mean", "median", "seizures", "seizures_up"]
        print(f"ictal - preictal, per seizure: {len(s)} seizures, up in {int((s.ictal_minus_pre > 0).sum())}")
        print("per patient:\n" + per.round(2).to_string())
        print("mixed model:", describe_model(mixed_model(s)))
        s["range"] = name
        seiz_rows.append(s)
        mm = med.reset_index()
        mm["range"] = name
        out_rows.append(mm)
    sl = pd.concat(seiz_rows, ignore_index=True)
    return pd.concat(out_rows), sl


#4. sensitivity analyses
def artifact_flags(d):
    """Muscle-artefact flag: 30-45 Hz spectrum flatter than ARTIFACT_PCT % of the patient's seizure-free windows."""
    lim = d[d.label == "interictal"].groupby("patient").hf_slope.quantile(ARTIFACT_PCT / 100)
    return d.hf_slope > d.patient.map(lim)


def sensitivity(d, main_sl):
    header("SENSITIVITY: do the results survive? (R2 checks 2 and 3, muscle artefact)")
    flags = artifact_flags(d)
    print(f"windows flagged as muscle artefact (30-45 Hz spectrum flatter than {ARTIFACT_PCT}% of the patient's "
          "seizure-free windows; about 2.5% of seizure-free windows by construction):")
    print("  " + " | ".join(f"{lab}: {100 * flags[d.label == lab].mean():.1f}%" for lab in ["ictal", "preictal", "interictal"]))
    variants = {"main": (d, "preictal"), "no muscle-flagged windows": (d[~flags], "preictal")}
    for (m, mp), label in {("multitaper", None): "multitaper spectra", ("welch", 8): "up to 8 peaks per fit"}.items():
        if os.path.exists(features_path(m, mp)):
            variants[label] = (load_analysis_windows(features_path(m, mp), verbose=False)[0], "preictal")
        else:
            print(f"  ({label}: not found; run extract_features.py {'--multitaper' if mp is None else '--max-peaks 8'})")
    rows = []
    for col, name in MEASURES.items():
        main_dir = np.sign(main_sl[main_sl["range"] == name].groupby("patient").ictal_minus_pre.mean())
        runs = dict(variants)
        q = d.copy()
        q.loc[q[R2_OF[col]] < MIN_R2, col] = np.nan
        runs[f"R2 >= {MIN_R2} only"] = (q, "preictal")
        runs["vs seizure-free baseline (not preictal)"] = (d, "seizure-free")
        for vname, (dv, baseline) in runs.items():
            s = seizure_changes(dv, col, baseline)
            r = mixed_model(s)
            pm = s.groupby("patient").ictal_minus_pre.mean()
            common_p = pm.index.intersection(main_dir.index)
            same = int((np.sign(pm[common_p]) == main_dir[common_p]).sum())
            rows.append(dict(measure=name, analysis=vname, seizures=r["seizures"], patients=r["patients"],
                             mean=r.get("mean"), ci_low=r.get("ci_low"), ci_high=r.get("ci_high"),
                             icc=r.get("icc"), p_patient_effect=r.get("p_patient_effect"),
                             patients_same_direction=f"{same} of {len(common_p)}"))
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(t.round(3).to_string(index=False))
    print("read: the claim holds if, in every row, the patient effect stays clear (high ICC, small p) and most "
          "patients keep the direction they have in the main analysis")
    # which baseline drives each patient's direction?
    db = d.assign(db=d["delta 1-4 Hz"] - d["beta 13-30 Hz"]).groupby(["patient", "label"]).db.median().unstack()
    per = pd.DataFrame({
        "vs preictal": seizure_changes(d, "exponent").groupby("patient").ictal_minus_pre.mean(),
        "vs seizure-free": seizure_changes(d, "exponent", "seizure-free").groupby("patient").ictal_minus_pre.mean(),
        "preictal - seizure-free, delta/beta": db["preictal"] - db["interictal"]})
    print("\nexponent change (2-20 Hz) per patient by baseline, and how the two baselines differ in state:")
    print(per.round(2).to_string())
    print("a patient whose direction changes with the baseline, and whose baselines differ in state, has a "
          "baseline-driven 'direction'")
    return t


#5. band power and redistribution
def band_changes(d, sl):
    bc = {b: seizure_changes(d, b).set_index(KEYS)["ictal_minus_pre"] for b in BANDS}
    out = pd.DataFrame(bc).dropna()
    header("BAND POWER, ictal - preictal (log10; positive = more power in the seizure)")
    print("seizures with MORE power in the seizure:",
          " | ".join(f"{b}: {int((out[b] > 0).sum())} of {len(out)}" for b in BANDS))
    per = out.groupby("patient").mean()
    print("per-patient mean change:\n" + per.round(2).to_string())
    header("EXPONENT CHANGE vs POWER REDISTRIBUTION (expected by construction; describes, does not explain)")
    for col, (hi, lo) in TILT.items():
        m = out.reset_index().merge(sl[sl["range"] == RANGE_NAME[col]][KEYS + ["ictal_minus_pre"]], on=KEYS)
        if len(m) < 5:
            continue
        m["tilt"] = tilt(m, col)
        pooled = spearmanr(m.tilt, m.ictal_minus_pre)[0]
        rw, pw, dof = rm_corr(m, "tilt", "ictal_minus_pre")
        pmeans = m.groupby("patient")[["tilt", "ictal_minus_pre"]].mean()
        rb = spearmanr(pmeans.tilt, pmeans.ictal_minus_pre)[0] if len(pmeans) >= 4 else np.nan
        print(f"{RANGE_NAME[col]} vs ({hi} - {lo}): pooled rho {pooled:.2f} (n={len(m)}) | "
              f"within-patient r {rw:.2f} (df={dof}, p={pw:.3g}) | between-patient rho {rb:.2f} (n={len(pmeans)})")
    return out


#6. sleep proxy
NIGHT, DAY = (0, 6), (9, 18)     # clock hours


def sleep_check(d):
    header("TIME OF DAY (validation that does not rely on the spectrum): night 00-06 h vs day 09-18 h")
    hour = (pd.to_datetime(d.file_start, utc=True) + pd.to_timedelta(d.t0, unit="s")).dt.hour
    sf = d.assign(hour=hour)[d.label == "interictal"]
    rows = []
    for pid, g in sf.groupby("patient"):
        night = g[(g.hour >= NIGHT[0]) & (g.hour < NIGHT[1])].exponent
        day = g[(g.hour >= DAY[0]) & (g.hour < DAY[1])].exponent
        if len(night) >= 30 and len(day) >= 30:
            rows.append(dict(patient=pid, night=night.median(), day=day.median(), n_night=len(night), n_day=len(day)))
    if rows:
        t = pd.DataFrame(rows).set_index("patient")
        t["night - day"] = t["night"] - t["day"]
        print(t.round(2).to_string())
        diff = t["night - day"]
        p = wilcoxon(diff).pvalue if len(diff) >= 5 else float("nan")
        print(f"exponent steeper at night in {int((diff > 0).sum())} of {len(diff)} patients | median {diff.median():+.2f} "
              f"| Wilcoxon p = {p:.3f}")
        print("expected if the exponent tracks sleep. Only valid if the EDF clock times are real local times.")
    else:
        print("not enough seizure-free windows both at night and in the day (needs >= 30 each per patient)")
    header("SLEEP PROXY (log10 delta 1-4 Hz minus log10 beta 13-30 Hz; higher = more sleep-like)")
    print("descriptive only: this proxy is itself a spectral contrast, so it cannot validate the exponent")
    d = d.assign(db=d["delta 1-4 Hz"] - d["beta 13-30 Hz"])
    st = d.groupby(["patient", "label"]).db.median().unstack()
    st["preictal - seizure-free"] = st["preictal"] - st["interictal"]
    print("sleep proxy by state (median):\n" + st.round(2).to_string())
    print("a large preictal - seizure-free difference means the baselines differ in sleep state")


#7. regional analysis
def regional(d):
    if not os.path.exists(regions_path()):
        print(f"\n(regional analysis skipped: run extract_features.py --regions to create {regions_path()})")
        return None
    header("REGIONAL ANALYSIS (2-20 Hz fit per scalp region)")
    r = pd.read_csv(regions_path())
    # keep only windows that survived inclusion and the seizure-free rule in the main analysis
    r = r.merge(d[["patient", "file", "t0"]], on=["patient", "file", "t0"])
    from statsmodels.stats.multitest import multipletests
    rows = []
    for reg, g in r.groupby("region", sort=False):
        s = seizure_changes(g, "exponent")
        m = mixed_model(s)
        med = g.groupby(["patient", "label"]).exponent.median().unstack()
        pre_free = (med["preictal"] - med["interictal"]).dropna()
        rows.append(dict(region=reg, seizures=m["seizures"], ictal_pre_mean=m.get("mean"), ci_low=m.get("ci_low"),
                         ci_high=m.get("ci_high"), icc=m.get("icc"), p_patient_effect=m.get("p_patient_effect"),
                         preictal_minus_free_median=pre_free.median(),
                         preictal_steeper_patients=f"{int((pre_free > 0).sum())} of {len(pre_free)}",
                         p_preictal_vs_free=wilcoxon(pre_free).pvalue if len(pre_free) >= 5 else np.nan))
    t = pd.DataFrame(rows)
    t["p_preictal_vs_free_fdr"] = multipletests(t.p_preictal_vs_free.fillna(1), method="fdr_bh")[1]
    print(t.round(3).to_string(index=False))
    print("ictal - preictal: per-seizure mixed model per region | preictal - seizure-free: per-patient medians, "
          "Wilcoxon across patients, FDR across regions (the comparison region-wise studies report)")
    return t


#8. detection check (cross-validation leakage)
DETECTION_FEATURES = {"exponent": ["exponent", "exponent_wide"], "offset": ["offset", "offset_wide"],
                      "exponent + offset": ["exponent", "exponent_wide", "offset", "offset_wide"]}


def detection_table(d):
    """Per-patient ictal vs preictal classifiers (linear SVM and 3-NN, as in Liu et al. 2023), preictal windows taken
    just before each onset in equal number. Compares random 10-fold cross-validation, where windows of the same
    seizure fall in both training and test sets, with leave-one-seizure-out, where each test seizure is unseen."""
    from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.metrics import balanced_accuracy_score
    classifiers = {"linear SVM": lambda: SVC(kernel="linear"), "3-NN": lambda: KNeighborsClassifier(3)}
    rows = []
    for pid, g in d[d.seizure > 0].groupby("patient"):
        parts = []
        for (f, k), s in g.groupby(["file", "seizure"]):
            ict = s[s.label == "ictal"]
            pre = s[s.label == "preictal"].nlargest(len(ict), "t0")      # just before onset, same number
            if len(ict) and len(pre):
                parts.append(pd.concat([ict, pre]).assign(group=f"{f}#{k}"))
        if len(parts) < 2:
            continue
        w = pd.concat(parts)
        for fname, cols in DETECTION_FEATURES.items():
            ok = ~w[cols].isna().any(axis=1)
            X, y, grp = w.loc[ok, cols].values, (w.loc[ok, "label"] == "ictal").astype(int).values, w.loc[ok, "group"].values
            if np.bincount(y, minlength=2).min() < 2:
                continue
            k = min(10, np.bincount(y).min())
            for cname, make in classifiers.items():
                clf = make_pipeline(StandardScaler(), make())
                rnd = cross_val_predict(clf, X, y, cv=StratifiedKFold(k, shuffle=True, random_state=0))
                loso = cross_val_predict(clf, X, y, cv=LeaveOneGroupOut(), groups=grp)
                rows.append(dict(patient=pid, classifier=cname, features=fname, seizures=len(parts), windows=len(y),
                                 random_10fold=balanced_accuracy_score(y, rnd),
                                 leave_one_seizure_out=balanced_accuracy_score(y, loso)))
    return pd.DataFrame(rows)


def detection_check(d):
    header("DETECTION CHECK: per-patient classifier, random 10-fold vs leave-one-seizure-out (balanced accuracy)")
    t = detection_table(d)
    if t.empty:
        print("not enough seizures per patient")
        return t
    for (cname, fname), g in t.groupby(["classifier", "features"], sort=False):
        diff = g.random_10fold - g.leave_one_seizure_out
        p = wilcoxon(diff).pvalue if len(diff) >= 5 and not np.allclose(diff, 0) else float("nan")
        print(f"{cname:10s} | {fname:18s}: random 10-fold {g.random_10fold.mean():.3f} | leave-one-seizure-out "
              f"{g.leave_one_seizure_out.mean():.3f} | random higher in {int((diff > 0).sum())} of {len(g)} patients "
              f"| Wilcoxon p = {p:.3f}")
    print("per patient (exponent + offset):")
    print(t[t.features == "exponent + offset"].drop(columns="features").round(3).to_string(index=False))
    print("random folds put windows of the same seizure in training and test, so they overestimate accuracy on "
          "new seizures; leave-one-seizure-out is the honest estimate. Our windows do not overlap, so the gap here "
          "is a lower bound on the gap with 90%-overlapping windows.")
    return t


#9. null contrast
def null_contrast(d, sl):
    rng = np.random.default_rng(0)
    pool = {}
    for pid, g in d[d.label == "interictal"].groupby("patient"):
        g = g.sort_values(["file", "t0"])
        pool[pid] = [(x.t0.values, x["exponent"].values, x["exponent_wide"].values) for _, x in g.groupby("file")]

    def pseudo(pid, L, n_pre, col):
        """Fake seizure of L windows in a seizure-free file, preceded by exactly n_pre windows (same baseline
        length as the real seizure); both spans contiguous. Fake-ictal minus baseline median, NaN-aware."""
        files = [x for x in pool.get(pid, []) if len(x[0]) >= L + n_pre]
        if not files:
            return np.nan
        sizes = np.array([len(x[0]) - L - n_pre + 1 for x in files], float)
        for _ in range(200):
            t, e20, e40 = files[rng.choice(len(files), p=sizes / sizes.sum())]
            lo = rng.integers(0, len(t) - L - n_pre + 1)
            hi = lo + n_pre + L
            if t[hi - 1] - t[lo] != WIN_S * (hi - 1 - lo):
                continue
            v = e20 if col == "exponent" else e40
            a, b = v[lo + n_pre:hi], v[lo:lo + n_pre]
            if np.isnan(a).all() or np.isnan(b).all():
                continue
            return np.nanmedian(a) - np.nanmedian(b)
        return np.nan

    for col, key in RANGE_NAME.items():
        obs = sl[sl["range"] == key].reset_index(drop=True)
        null = np.array([pseudo(r.patient, int(r.n_ictal), int(r.n_pre), col)
                         for r in (obs.iloc[rng.integers(len(obs))] for _ in range(N_POOL))])
        n_fail = int(np.isnan(null).sum())
        null = null[~np.isnan(null)]
        lo, hi = np.percentile(null, [2.5, 97.5])
        outside = int(((obs.ictal_minus_pre < lo) | (obs.ictal_minus_pre > hi)).sum())
        header(f"NULL CONTRAST, {key}")
        print(f"seizure level: null SD {null.std():.2f}, 95% interval [{lo:.2f}, {hi:.2f}] "
              f"(n null = {len(null)}, could not be placed: {n_fail})")
        print(f"   real seizures outside the null interval: {outside} of {len(obs)} "
              f"(about {0.05 * len(obs):.1f} expected by chance)")
        print(f"   real SD of ictal - preictal: {obs.ictal_minus_pre.std():.2f}")
        print("patient level (mean over the patient's seizures; null from the patient's own seizure-free files):")
        pvals = {}
        for pid, g in obs.groupby("patient"):
            means = []
            for _ in range(N_PAT):
                vals = [pseudo(pid, int(r.n_ictal), int(r.n_pre), col) for r in g.itertuples()]
                vals = [v for v in vals if not np.isnan(v)]
                if len(vals) == len(g):
                    means.append(np.mean(vals))
            means = np.array(means)
            m = g.ictal_minus_pre.mean()
            if len(means) < 100:
                print(f"   {pid}: observed mean {m:+.2f} | too few null replicates ({len(means)}), not tested")
                continue
            pvals[pid] = (np.sum(np.abs(means) >= abs(m)) + 1) / (len(means) + 1)
            print(f"   {pid}: observed mean {m:+.2f} | null SD {means.std():.2f} | two-sided p = {pvals[pid]:.3f}")
        if pvals:
            from statsmodels.stats.multitest import multipletests
            q = multipletests(list(pvals.values()), method="fdr_bh")[1]
            print(f"   patients with p < 0.05: {sum(p < 0.05 for p in pvals.values())} of {len(pvals)} | "
                  f"after FDR correction (q < 0.05): {int((q < 0.05).sum())} of {len(pvals)}")


if __name__ == "__main__":
    log_output("analyze")
    print("features:", features_path())
    overview(features_path())
    d, keep = load_analysis_windows()
    pd.Series(keep, name="patient").to_csv(f"{RESULTS}/included_patients.csv", index=False)
    fit_quality(d)
    pl, sl = contrasts(d)
    outputs = {"patient_level": pl, "seizure_level": sl, "sensitivity": sensitivity(d, sl),
               "band_power_changes": band_changes(d, sl)}
    sleep_check(d)
    outputs["regional"] = regional(d)
    outputs["detection_check"] = detection_check(d)
    for name, t in outputs.items():
        if t is not None:
            t.to_csv(f"{RESULTS}/{name}.csv", index=name == "band_power_changes")
    if "--no-null" not in sys.argv:
        null_contrast(d, sl)
    print("\nSaved", ", ".join(f"results/{n}.csv" for n, t in outputs.items() if t is not None))