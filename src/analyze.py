import os
import sys
import warnings
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, spearmanr, pearsonr, chi2, t as t_dist
from common import (DATA, RESULTS, WIN_S, BANDS, RANGE_NAME, TILT, MIN_R2, ARTIFACT_PCT, FIT_SETTINGS, AP_FREQ,
                    tilt, load_analysis_windows, features_path, regions_path, log_output)

N_POOL, N_PAT = 10000, 3000      # null contrast: pooled draws, and replicates per patient
MEASURES = {"exponent": RANGE_NAME["exponent"], "exponent_wide": RANGE_NAME["exponent_wide"],
            f"ap{AP_FREQ}": f"aperiodic power at {AP_FREQ} Hz, 2-20 Hz fit", "offset": "offset, 2-20 Hz fit"}
KEYS = ["patient", "file", "seizure"]


def header(title):
    print(f"\n{'=' * 10} {title} {'=' * 10}")


def wilcoxon_p(x):
    x = pd.Series(x).dropna()
    return wilcoxon(x).pvalue if len(x) >= 5 and not np.allclose(x, 0) else np.nan


# statistics
def seizure_changes(d, col, baseline="preictal", agg="median"):
    """One row per seizure: agg of col over its ictal windows minus agg over its baseline windows, which are
    either the preictal windows before it (same file) or all of the patient's seizure-free windows."""
    sz = d[d.seizure > 0]
    ict = sz[sz.label == "ictal"].groupby(KEYS)[col]
    out = pd.DataFrame({"ictal": ict.agg(agg), "n_ictal": ict.size()})
    if baseline == "preictal":
        pre = sz[sz.label == "preictal"].groupby(KEYS)[col]
        out = out.join(pd.DataFrame({"preictal": pre.agg(agg), "n_pre": pre.size()}), how="inner")
    else:
        out["preictal"] = out.index.get_level_values("patient").map(
            d[d.label == "interictal"].groupby("patient")[col].agg(agg))
        out["n_pre"] = 0
    out = out.dropna(subset=["ictal", "preictal"])
    out["ictal_minus_pre"] = out.ictal - out.preictal
    return out.reset_index()[KEYS + ["ictal", "preictal", "ictal_minus_pre", "n_ictal", "n_pre"]]


def mixed_model(s, y="ictal_minus_pre"):
    """y ~ 1 + (1 | patient): mean change with CI, between/within-patient SD, ICC, and a boundary-corrected
    likelihood-ratio test of the patient effect."""
    import statsmodels.formula.api as smf
    s = s.dropna(subset=[y])
    res = dict(seizures=len(s), patients=s.patient.nunique())
    if len(s) < 5 or s.patient.nunique() < 3:
        return res
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            md = smf.mixedlm(f"{y} ~ 1", s, groups=s["patient"])
            m, ml, ols = md.fit(reml=True), md.fit(reml=False), smf.ols(f"{y} ~ 1", s).fit()
        except Exception as e:
            return dict(res, error=str(e))
    var_b, var_w = float(m.cov_re.iloc[0, 0]), float(m.scale)
    lo, hi = m.conf_int().loc["Intercept"]
    return dict(res, mean=m.fe_params["Intercept"], ci_low=lo, ci_high=hi, p_mean=m.pvalues["Intercept"],
                sd_between=np.sqrt(var_b), sd_within=np.sqrt(var_w), icc=var_b / (var_b + var_w),
                p_patient_effect=0.5 * chi2.sf(max(0.0, 2 * (ml.llf - ols.llf)), 1))


def describe_model(r):
    if "mean" not in r:
        return f"{r['seizures']} seizures, {r['patients']} patients: not estimable {r.get('error', '')}"
    return (f"{r['seizures']} seizures, {r['patients']} patients | mean {r['mean']:+.2f} "
            f"[95% CI {r['ci_low']:+.2f}, {r['ci_high']:+.2f}], p = {r['p_mean']:.3f} | between-patient SD "
            f"{r['sd_between']:.2f}, within {r['sd_within']:.2f}, ICC {r['icc']:.2f}, patient effect p = {r['p_patient_effect']:.3g}")


def rm_corr(df, x, y, group="patient"):
    """Repeated-measures correlation (within-patient association, Bakdash & Marusich 2017)."""
    g = df.groupby(group).filter(lambda q: len(q) >= 2)
    xc, yc = (g[c] - g.groupby(group)[c].transform("mean") for c in (x, y))
    r, dof = pearsonr(xc, yc)[0], len(g) - g[group].nunique() - 1
    return r, 2 * t_dist.sf(abs(r) * np.sqrt(dof / max(1e-12, 1 - r * r)), dof), dof


def artifact_flags(d):
    """Muscle-artefact flag: 30-45 Hz spectrum flatter than ARTIFACT_PCT % of the patient's seizure-free windows."""
    lim = d[d.label == "interictal"].groupby("patient").hf_slope.quantile(ARTIFACT_PCT / 100)
    return d.hf_slope > d.patient.map(lim)


#1. data and fit quality
def fit_quality(d):
    header(f"FIT QUALITY BY STATE (threshold R2 {MIN_R2})")
    cap = FIT_SETTINGS["max_n_peaks"]
    t = d.groupby("label").agg(windows=("r2", "size"), r2_2_20=("r2", "median"), r2_2_40=("r2_wide", "median"),
                               low_r2_pct=("r2", lambda v: 100 * (v < MIN_R2).mean()),
                               peak_cap_pct=("n_peaks", lambda v: 100 * (v == cap).mean()))
    print(t.round(2).to_string())
    print(f"muscle-flagged windows (%): " + " | ".join(
        f"{lab} {100 * f.mean():.1f}" for lab, f in artifact_flags(d).groupby(d.label)))


#2. seizure contrasts
def contrasts(d):
    pl, sl = [], []
    for col, name in MEASURES.items():
        header(name)
        med = d.groupby(["patient", "label"])[col].median().unstack()
        s = seizure_changes(d, col)
        per = s.groupby("patient").ictal_minus_pre.agg(mean="mean", seizures="size", up=lambda v: int((v > 0).sum()))
        print(per.round(2).to_string())
        print(f"seizures up: {int((s.ictal_minus_pre > 0).sum())} of {len(s)} | patients up: {int((per['mean'] > 0).sum())} "
              f"of {len(per)} | ictal - seizure-free: Wilcoxon p = {wilcoxon_p(med.ictal - med.interictal):.3f}")
        print("mixed model:", describe_model(mixed_model(s)))
        sl.append(s.assign(range=name))
        pl.append(med.reset_index().assign(range=name))
    return pd.concat(pl), pd.concat(sl, ignore_index=True)


def baseline_table(d):
    """Which baseline sets each patient's direction, and do the two baselines differ in state?"""
    header("EXPONENT CHANGE BY BASELINE (2-20 Hz) and baseline state (log10 delta/beta)")
    db = d.assign(db=d["delta 1-4 Hz"] - d["beta 13-30 Hz"]).groupby(["patient", "label"]).db.median().unstack()
    t = pd.DataFrame({b: seizure_changes(d, "exponent", b).groupby("patient").ictal_minus_pre.mean()
                      for b in ["preictal", "seizure-free"]})
    t["state difference (preictal - seizure-free)"] = db.preictal - db.interictal
    print(t.round(2).to_string())
    both = t.dropna(subset=["preictal", "seizure-free"])     # only children that have both baselines
    flips = int((np.sign(both.preictal) != np.sign(both["seizure-free"])).sum())
    print(f"direction flips with the baseline in {flips} of {len(both)} patients")
    return t


def band_changes(d, sl):
    out = pd.DataFrame({b: seizure_changes(d, b).set_index(KEYS).ictal_minus_pre for b in BANDS}).dropna()
    header("BAND POWER, ictal - preictal (log10) and the spectral redistribution behind the exponent change")
    print("seizures with more power:", " | ".join(f"{b} {int((out[b] > 0).sum())}/{len(out)}" for b in BANDS))
    for col, (hi, lo) in TILT.items():
        m = out.reset_index().merge(sl[sl["range"] == RANGE_NAME[col]][KEYS + ["ictal_minus_pre"]], on=KEYS)
        m["tilt"] = tilt(m, col)
        rw, pw, dof = rm_corr(m, "tilt", "ictal_minus_pre")
        pm = m.groupby("patient")[["tilt", "ictal_minus_pre"]].mean()
        print(f"{RANGE_NAME[col]} vs ({hi} - {lo}): within-patient r {rw:.2f} (df {dof}, p {pw:.2g}) | "
              f"between-patient rho {spearmanr(pm.tilt, pm.ictal_minus_pre)[0]:.2f} (n {len(pm)})")
    return out


def regional(d):
    if not os.path.exists(regions_path()):
        print(f"\n(regional analysis skipped: run extract_features.py --regions)")
        return None
    from statsmodels.stats.multitest import multipletests
    header("REGIONAL ANALYSIS (2-20 Hz fit per scalp region)")
    r = pd.read_csv(regions_path()).merge(d[["patient", "file", "t0"]], on=["patient", "file", "t0"])
    rows = []
    for reg, g in r.groupby("region", sort=False):
        m, med = mixed_model(seizure_changes(g, "exponent")), g.groupby(["patient", "label"]).exponent.median().unstack()
        pf = (med.preictal - med.interictal).dropna()
        rows.append(dict(region=reg, ictal_minus_pre=m.get("mean"), ci_low=m.get("ci_low"), ci_high=m.get("ci_high"),
                         icc=m.get("icc"), preictal_minus_free=pf.median(), preictal_steeper=int((pf > 0).sum()),
                         patients=len(pf), p_preictal_vs_free=wilcoxon_p(pf)))
    t = pd.DataFrame(rows)
    t["p_fdr"] = multipletests(t.p_preictal_vs_free.fillna(1), method="fdr_bh")[1]
    print(t.round(3).to_string(index=False))
    return t


#3. the seizure's rhythm sets the direction
def rhythm(d, sl):
    """Per seizure: its dominant ictal rhythm (median frequency of the strongest 2-40 Hz peak over its ictal
    windows) against its exponent change. Mixed model: change ~ log2(frequency) + (1 | patient); the slope is the
    exponent change per doubling of rhythm frequency. Also: share of the between-patient variance it explains."""
    import statsmodels.formula.api as smf
    if "peak_freq" not in d:
        print("\n(rhythm test skipped: features have no peak_freq column; rerun extract_features.py)")
        return None
    header("RHYTHM: dominant ictal rhythm frequency vs exponent change (2-20 Hz)")
    f = d[(d.label == "ictal") & (d.seizure > 0)].groupby(KEYS).peak_freq.median().rename("rhythm_hz")
    s = sl[sl["range"] == RANGE_NAME["exponent"]].merge(f.reset_index(), on=KEYS).dropna(subset=["rhythm_hz"])
    s["log2_hz"] = np.log2(s.rhythm_hz)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = smf.mixedlm("ictal_minus_pre ~ log2_hz", s, groups=s["patient"]).fit(reml=True)
    lo, hi = m.conf_int().loc["log2_hz"]
    base = mixed_model(s)
    explained = 1 - float(m.cov_re.iloc[0, 0]) / base["sd_between"] ** 2
    rw, pw, dof = rm_corr(s, "log2_hz", "ictal_minus_pre")
    print(f"{len(s)} seizures, {s.patient.nunique()} patients | slope {m.fe_params['log2_hz']:+.2f} per doubling of "
          f"frequency [95% CI {lo:+.2f}, {hi:+.2f}], p = {m.pvalues['log2_hz']:.2g} | within-patient r {rw:.2f} "
          f"(p {pw:.2g}) | between-patient variance explained {100 * explained:.0f}%")
    s["band"] = np.where(s.rhythm_hz < 8, "slow (< 8 Hz)", "fast (>= 8 Hz)")
    print(s.groupby("band").agg(seizures=("ictal_minus_pre", "size"), steeper=("ictal_minus_pre", lambda v: int((v > 0).sum())),
                                median_change=("ictal_minus_pre", "median"), median_hz=("rhythm_hz", "median")).round(2).to_string())
    return s[KEYS + ["rhythm_hz", "ictal_minus_pre", "band"]].assign(
        slope=m.fe_params["log2_hz"], slope_ci_low=lo, slope_ci_high=hi, slope_p=m.pvalues["log2_hz"],
        within_r=rw, between_variance_explained=explained)


#5. does a child's direction generalise, and what might explain it
def held_out(sl, n_perm=2000, seed=0):
    """Each seizure's exponent direction is predicted from the mean of the same child's other seizures.
    Chance: the same prediction with seizures shuffled between children."""
    header("HELD-OUT SEIZURE: do a child's other seizures predict this seizure's direction? (2-20 Hz)")
    s = sl[sl["range"] == RANGE_NAME["exponent"]]
    s = s[s.groupby("patient").patient.transform("size") >= 2].reset_index(drop=True)
    y = s.ictal_minus_pre

    def accuracy(patients):
        g = y.groupby(patients)
        others = (g.transform("sum") - y) / (g.transform("size") - 1)
        return float((np.sign(others) == np.sign(y)).mean())

    real = accuracy(s.patient.values)
    rng = np.random.default_rng(seed)
    null = np.array([accuracy(rng.permutation(s.patient.values)) for _ in range(n_perm)])
    p = (1 + (null >= real).sum()) / (n_perm + 1)
    print(f"{len(s)} seizures, {s.patient.nunique()} patients | correct direction {100 * real:.0f}% | chance "
          f"{100 * null.mean():.0f}% (95% up to {100 * np.quantile(null, 0.95):.0f}%) | permutation p = {p:.2g}")
    return pd.DataFrame([{"seizures": len(s), "patients": s.patient.nunique(), "accuracy": real,
                          "chance": null.mean(), "chance_95": np.quantile(null, 0.95), "p": p}])


def child_traits(d, sl):
    """One row per child: mean exponent change beside what might explain its direction (age and sex from
    SUBJECT-INFO, seizure length, seizure-free exponent, share of muscle-flagged ictal windows).
    report.py pools both cohorts and tests each trait."""
    s = sl[sl["range"] == RANGE_NAME["exponent"]]
    t = pd.DataFrame({"change": s.groupby("patient").ictal_minus_pre.mean(),
                      "seizure_s": s.groupby("patient").n_ictal.mean() * WIN_S,
                      "seizure_free_exponent": d[d.label == "interictal"].groupby("patient").exponent.median(),
                      "muscle_pct": 100 * artifact_flags(d)[d.label == "ictal"].groupby(d.patient).mean()})
    info = f"{DATA}/SUBJECT-INFO"
    if os.path.exists(info):
        i = pd.read_csv(info, sep="\t", skipinitialspace=True).dropna()
        i.columns = ["patient", "sex", "age"]
        t = t.join(i.set_index("patient"))
    else:
        print(f"\n({info} missing: rerun scripts/download.py for age and sex)")
    return t.rename_axis("patient")


#4. null contrast
def null_contrast(d, sl):
    """Fake seizures in seizure-free files, each with the real seizure's length and baseline length."""
    rng = np.random.default_rng(0)
    pool = {pid: [(x.t0.values, x.exponent.values, x.exponent_wide.values) for _, x in g.sort_values("t0").groupby("file")]
            for pid, g in d[d.label == "interictal"].groupby("patient")}

    def pseudo(pid, L, n_pre, col):
        files = [x for x in pool.get(pid, []) if len(x[0]) >= L + n_pre]
        if not files:
            return np.nan
        sizes = np.array([len(x[0]) - L - n_pre + 1 for x in files], float)
        for _ in range(200):
            t, e20, e40 = files[rng.choice(len(files), p=sizes / sizes.sum())]
            lo = rng.integers(0, len(t) - L - n_pre + 1)
            hi = lo + n_pre + L
            if t[hi - 1] - t[lo] == WIN_S * (hi - 1 - lo):          # contiguous windows only
                v = e20 if col == "exponent" else e40
                if not (np.isnan(v[lo + n_pre:hi]).all() or np.isnan(v[lo:lo + n_pre]).all()):
                    return np.nanmedian(v[lo + n_pre:hi]) - np.nanmedian(v[lo:lo + n_pre])
        return np.nan

    from statsmodels.stats.multitest import multipletests
    rows = []
    for col, key in RANGE_NAME.items():
        obs = sl[sl["range"] == key].reset_index(drop=True)
        null = np.array([pseudo(r.patient, int(r.n_ictal), int(r.n_pre), col)
                         for r in (obs.iloc[rng.integers(len(obs))] for _ in range(N_POOL))])
        lo, hi = np.nanpercentile(null, [2.5, 97.5])
        outside = int(((obs.ictal_minus_pre < lo) | (obs.ictal_minus_pre > hi)).sum())
        header(f"NULL CONTRAST, {key}")
        print(f"seizures outside the null 95% interval [{lo:.2f}, {hi:.2f}]: "
              f"{outside} of {len(obs)} "
              f"(~{0.05 * len(obs):.1f} expected) | null SD {np.nanstd(null):.2f}, real SD {obs.ictal_minus_pre.std():.2f}")
        pvals = {}
        for pid, g in obs.groupby("patient"):
            means = [np.mean(v) for v in ([pseudo(pid, int(r.n_ictal), int(r.n_pre), col) for r in g.itertuples()]
                                          for _ in range(N_PAT)) if not np.isnan(v).any()]
            if len(means) >= 100:
                m = g.ictal_minus_pre.mean()
                pvals[pid] = (np.sum(np.abs(means) >= abs(m)) + 1) / (len(means) + 1)
                print(f"   {pid}: observed mean {m:+.2f} | null SD {np.std(means):.2f} | p = {pvals[pid]:.3f}")
        q = multipletests(list(pvals.values()), method="fdr_bh")[1]
        print(f"patients beyond their own null after FDR (q < 0.05): {int((q < 0.05).sum())} of {len(pvals)}")
        rows.append(dict(range=key, seizures=len(obs), seizures_outside_null=outside, patients=len(pvals),
                         patients_beyond_null_fdr=int((q < 0.05).sum())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    log_output("analyze")
    d, keep = load_analysis_windows()
    pd.Series(keep, name="patient").to_csv(f"{RESULTS}/included_patients.csv", index=False)
    print(f"windows: {len(d)} | seizures per patient:\n" + d[d.label == "ictal"].groupby("patient")[["file", "seizure"]]
          .apply(lambda g: len(g.drop_duplicates())).to_string())
    fit_quality(d)
    pl, sl = contrasts(d)
    out = {"patient_level": pl, "seizure_level": sl, "baseline": baseline_table(d), "band_power_changes": band_changes(d, sl),
           "regional": regional(d), "rhythm": rhythm(d, sl),
           "held_out": held_out(sl), "child_traits": child_traits(d, sl)}
    for name, t in out.items():
        if t is not None:
            t.to_csv(f"{RESULTS}/{name}.csv", index=name in ("band_power_changes", "baseline", "child_traits"))
    if "--no-null" not in sys.argv:
        null_contrast(d, sl).to_csv(f"{RESULTS}/null_contrast.csv", index=False)
