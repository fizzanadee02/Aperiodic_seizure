# Aperiodic EEG activity across seizure states: a simulation-guided study

Manuscript in preparation. Results below are from 10 CHB-MIT patients (80 recordings, 50 containing seizures).

## Question
Does the aperiodic exponent of scalp EEG track excitation-inhibition (E-I) balance or distinguish seizure states?
Tested in a Jansen-Rit neural mass model and in CHB-MIT scalp EEG.

## Methods (summary)
- Jansen-Rit simulation (Euler-Maruyama), 6 x 6 grid over excitatory gain A and inhibitory gain B, 3 seeds
- Spectral parameterization with specparam 2.0.0rc7; primary fit range 2-20 Hz, sensitivity 2-40 Hz
- CHB-MIT: 18 common bipolar channels, 1-45 Hz band-pass, 10 s windows, channel-averaged spectra
- Ictal = at least 50% of the window inside a seizure; preictal = up to 30 min before onset in the same file,
  excluding the 10 min after an earlier seizure; seizure-free = at least 1 h from any seizure
- Patients are included only if every seizure file is present, complete (checked against the EDF headers) and
  processed; the same patients are used in every analysis (`src/common.py`)
- Primary contrast: ictal minus preictal for each seizure (same recording); patient is the unit of inference
  (mixed-effects model with patient as random effect)
- Control: fake seizures placed in each patient's seizure-free recordings, matched to each real seizure's
  length and preictal baseline length (null contrast)

## Findings (preliminary)

> Numbers below predate the fixes to the preictal labels and the null contrast; rerun from
> `extract_features.py` onward and update them.

- Model: higher A/B goes with a lower exponent (Spearman rho -0.55 at 2-20 Hz, -0.65 at 2-40 Hz; 36 grid means);
  at 2-20 Hz this is largely explained by alpha power (partial rho -0.19), and 55 of 108 fits give negative exponents
- Data: no consistent direction across patients (ictal exponent higher than preictal in 24 of 50 recordings at 2-20 Hz,
  27 of 50 at 2-40 Hz; patient medians +0.06 and +0.11; Wilcoxon p >= 0.43 for all contrasts)
- Changes nevertheless exceed chance in 27 of 50 recordings and 6 of 10 patients (2-20 Hz), with opposite signs in different patients
- Seizures raised power broadly (2-8 and 8-20 Hz in 46 of 50 recordings, 20-40 Hz in 38 of 50); the exponent change
  tracks how power is redistributed across frequency (2-20 Hz exponent vs 8-20 minus 2-8 Hz change: rho = ...).
  The exponent is itself a slope of log power over frequency, so this correlation is expected by construction
  and describes the change rather than explaining it

## Repository structure
```
scripts/download.py        download CHB-MIT and verify every EDF against its header (--check: verify only)
src/common.py              ALL analysis settings + shared helpers (labels, EDF loading, fits, inclusion rules)
src/simulate.py            Jansen-Rit model and A x B sweep            -> results/ei_sweep.csv
src/analyze_model.py       model statistics (rho, partial rho, bootstrap CIs)
src/extract_features.py    one pass over the EDFs: labels, fits (2-20, 2-40 Hz), band powers
                                                                       -> results/chbmit_features.csv
src/analyze.py             inclusion, contrasts, band powers, null contrast (--no-null to skip)
                                                                       -> results/*_level.csv, band_power_changes.csv
src/figures.py             all figures + fit-range check (groups: model, data, diagnostics)
results/                   CSV outputs; results/logs/ holds the printed output of every run
figures/                   figures
```
Every analysis parameter (windows, fit ranges, preictal/post-ictal/seizure-free rules, patients) is set
once, in `src/common.py`.

## Reproduce (Anaconda Prompt, from the repository root)
```bash
conda env create -f environment.yml      # existing environment: conda env update -f environment.yml
conda activate p1-seizure

python scripts/download.py                 # downloads what is missing, then verifies all EDF files
python src/simulate.py                     # model sweep (slow)
python src/analyze_model.py
python src/extract_features.py             # EEG features, Welch spectra (slow)
python src/extract_features.py --multitaper  # same with multitaper spectra: the R2 sensitivity check (slow)
python src/analyze.py --multitaper --no-null
python src/analyze.py                      # main analysis; run last so its sensitivity table includes multitaper
python src/figures.py
```

`analyze.py` prints, in order: overview, fit quality by state, ictal - preictal per seizure with a mixed-effects
model (patient as random effect), the sensitivity table (R2 >= 0.8 only, muscle-flagged windows removed,
multitaper spectra), band power and power redistribution (pooled, within- and between-patient), the sleep-proxy
check, and the null contrast (FDR-corrected per patient). Everything is also saved in `results/logs/analyze.log`.

## Data
CHB-MIT Scalp EEG Database (PhysioNet). Not included; fetched by `scripts/download_chbmit.py`. Check the licence on the PhysioNet page.

## Limitations
Exploratory study, not a clinical tool. Ten patients from one paediatric dataset, with only 3 seizure-free recordings per patient; simplified single-column model with
fixed synaptic constants and tuned input; scalp EEG with possible muscle contamination in the 20-40 Hz band;
exponent estimates depend on the fit range.
