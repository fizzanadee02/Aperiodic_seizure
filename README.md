# Aperiodic EEG activity across seizure states: a simulation-guided study

Manuscript in preparation. 10 CHB-MIT patients, 80 recordings, 55 seizures.

## Question
Does the aperiodic exponent of scalp EEG track excitation-inhibition (E-I) balance or distinguish seizure states?
Tested in a Jansen-Rit neural mass model and in CHB-MIT scalp EEG.
A second check asks whether the near-perfect seizure detection reported with aperiodic features
(Liu et al. 2023, IEEE TNSRE, 99.95% accuracy) survives leave-one-seizure-out cross-validation.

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
- Liu check: all 24 CHB-MIT cases (outputs in `results/liu/`). Per-patient linear SVM and 3-NN separate ictal
  windows from as many preictal windows just before onset; random 10-fold vs leave-one-seizure-out, with
  non-overlapping windows and with Liu's 90% overlap (`--step 1`). It differs from Liu et al. as follows:

| | Liu et al. (2023) | Here |
|---|---|---|
| Patients | 22 (detection) | all 24 cases, 23 usable (`LIU_PATIENTS` in `src/common.py`) |
| Windows | 10 s, 90% overlap | 10 s, no overlap **and** 90% overlap (`--step 1`) |
| Filtering | 0–40 Hz | 1–45 Hz band-pass |
| Spectra | Welch, per channel | Welch, averaged over 18 common bipolar channels |
| Fit | FOOOF, default settings | specparam 2.0.0rc7, fits at 2–20 Hz and 2–40 Hz |
| Features | per channel: peak frequency, power, width, offset, exponent (115) | offset and exponent from both fit ranges (up to 4) |
| Evaluation | random 10-fold | random 10-fold **and** leave-one-seizure-out |

## Findings
All current results (REAL DATA) are in `RESULTS.md`: chb01-chb10 for the main analysis, all 24 cases for the Liu check.

## Repository structure
```
scripts/download.py        download CHB-MIT and verify every EDF against its header (--check: verify only)
src/common.py              ALL analysis settings + shared helpers (labels, EDF loading, fits, inclusion rules)
src/simulate.py            Jansen-Rit model and A x B sweep            -> results/ei_sweep.csv
src/analyze_model.py       model statistics (rho, partial rho, bootstrap CIs)
src/extract_features.py    one pass over the EDFs: labels, fits (2-20, 2-40 Hz), band powers
                                                                       -> results/chbmit_features.csv
src/analyze.py             main analysis: inclusion, contrasts, sensitivity, band powers, regions, detection
                           check, null contrast (--no-null to skip)    -> results/*.csv
src/sensitivity_analysis.py          7-fork sensitivity_analysis (128 analyses): specification curves, patient stability map,
                           variance by fork, sign-flip tests, detection mini-sensitivity_analysis -> results/sensitivity_analysis/
src/figures.py             all figures + fit-range check (groups: model, data, diagnostics)
src/liu_check.py           Liu et al. check: random 10-fold vs leave-one-seizure-out, 24 cases -> results/liu/
src/preictal_trajectory.py exponent/offset over the hour before each seizure vs seizure-free control hours
tests/                     extraction on a synthetic EDF, and a known-answer test of the leakage check
results/                   CSV outputs; results/logs/ holds the printed output of every run
figures/                   figures
```
Every analysis parameter (windows, fit ranges, preictal/post-ictal/seizure-free rules, patients) is set
once, in `src/common.py`.

## Reproduce (Anaconda Prompt, from the repository root)
```bash
conda env create -f environment.yml      
conda activate p1-seizure
python scripts/download.py                 
python src/simulate.py                    
python src/analyze_model.py
python src/extract_features.py             
python src/extract_features.py --multitaper               
python src/extract_features.py --max-peaks 8
python src/extract_features.py --multitaper --max-peaks 8
python src/extract_features.py --regions    
python src/analyze.py                      
python src/sensitivity_analysis.py                  
python src/figures.py
python scripts/download.py --liu
python src/extract_features.py --liu
python src/extract_features.py --liu --step 1  # Liu's 90% overlap
python src/liu_check.py
python src/preictal_trajectory.py
python tests/test_extraction.py && python tests/test_leakage.py   # no data needed
```

`analyze.py` prints, in order: overview, fit quality by state, ictal - preictal per seizure with a mixed-effects
model (patient as random effect), the sensitivity table (R2 >= 0.8 only, muscle-flagged windows removed,
multitaper spectra, up to 8 peaks, seizure-free instead of preictal baseline), a per-patient table of the two
baselines, band power and power redistribution (pooled, within- and between-patient), a time-of-day check,
the regional analysis (frontal, central, left/right temporal, occipital), a detection check (per-patient
classifiers: random 10-fold vs leave-one-seizure-out cross-validation), and the null contrast (FDR-corrected per patient). Everything is also saved in `results/logs/analyze.log`.

## Data
CHB-MIT Scalp EEG Database (PhysioNet). Not included; fetched by `scripts/download.py`. Check the licence on the PhysioNet page.

## Limitations
Exploratory study, not a clinical tool. Ten patients from one paediatric dataset, with only 3 seizure-free recordings per patient; simplified single-column model with
fixed synaptic constants and tuned input; scalp EEG with possible muscle contamination in the 20-40 Hz band;
exponent estimates depend on the fit range; the knee aperiodic model is not part of the multiverse.
Liu check: a reduced feature set compared with Liu et al., and balanced ictal vs preictal windows only, so its
accuracies do not reflect performance on continuous recordings.
