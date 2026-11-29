# Aperiodic EEG around seizures (CHB-MIT)

All results are **REAL DATA** (CHB-MIT scalp EEG) unless marked **SIMULATED**.

## The question
The aperiodic exponent of the EEG spectrum is often read as a marker of excitation-inhibition (E-I) balance, and
seizures are a state of disturbed E-I balance. So: does the exponent change in a consistent way during seizures,
and can it really detect seizures as well as reported (99.95% in Liu et al. 2023, IEEE TNSRE)?

## What the project is about
It started from a Jansen-Rit neural mass model (**SIMULATED**): a higher E/I ratio flattened the model exponent,
but at 2-20 Hz it followed alpha power more than E/I. That pushed the question to real EEG, in two parts:
1. **Main analysis:** how the exponent and offset change around seizures (10 patients, 55 seizures).
2. **Supporting check:** whether Liu et al.'s detection accuracy holds under leave-one-seizure-out
   cross-validation (23 patients).

I chose Liu et al. (2023) because it detects seizures from aperiodic (spectral parameterization) features on
the same CHB-MIT data and reports 99.95% accuracy with random cross-validation, which makes it a direct test of whether overlapping windows
inflate the result.

## How I did it
- **Data and inclusion.** Main analysis: chb01-chb10, every seizure file plus 3 seizure-free files per patient;
  10 of 10 included (80 recordings, 33,051 windows). Liu check: all 24 cases plus the recording before each
  seizure file; 23 included (chb12 excluded, 3 seizure files use a different montage). A patient is included only
  if every seizure file is present, complete against its EDF header, and processed.
- **Features.** 18 bipolar channels, 1-45 Hz, 10 s windows, channel-averaged Welch spectra, specparam fits at
  2-20 Hz (primary) and 2-40 Hz.
- **Main contrast.** Ictal minus preictal per seizure, patient as the unit (mixed-effects model), checked against
  fake seizures placed in seizure-free recordings.
- **Sensitivity analysis.** The same analysis over 128 pipelines (spectrum, fit range, peak limit, baseline,
  fit-quality filter, muscle windows, aggregation).
- **Liu check.** Per-patient linear SVM and 3-NN, random 10-fold vs leave-one-seizure-out, with and without Liu's
  90% window overlap; plus the hour before each seizure vs seizure-free control hours.

## Results
- The exponent change has **no consistent direction** across patients: -0.07 [-0.48, +0.34]. Its CI includes 0
  in all 128 pipelines; only 3 of 10 patients keep the same direction in at least 90% of them.
- The **offset rises consistently**: +0.89 [+0.52, +1.25], up in 128 of 128 pipelines, 7 of 10 patients stable.
- With overlapping windows, random 10-fold beats leave-one-seizure-out in 22 of 23 patients (exponent + offset,
  by 3.7 to 7.6 points); without overlap the gap is 2-3 points. Leave-one-seizure-out still reaches about 0.85.
- No reliable aperiodic change in the hour before a seizure.

Full tables: `RESULTS.md`.

## Limitations
One paediatric dataset, 10 patients in the main analysis, few seizure-free recordings, scalp EEG with possible
muscle noise, exponent estimates that depend on the fit range, and no knee model. The Liu check uses 4 features
instead of 115, so it shows that random cross-validation inflates accuracy, not what Liu's full model would score.

## What I learnt
- A group average can hide that patients go in opposite directions; the patient has to be the unit.
- The fit range and the baseline choice can flip a result, so testing many pipelines matters more than any one.
- Random cross-validation on overlapping EEG windows leaks information and overstates accuracy.
- A model result (the E-I link) does not carry over to scalp EEG automatically.

## Code and how to run
Settings for everything are in `src/common.py`. Raw EEG and large feature CSVs are not tracked (`.gitignore`).
```bash
conda env create -f environment.yml && conda activate p1-seizure
python scripts/download.py && python src/extract_features.py && python src/analyze.py
python src/multiverse.py && python src/figures.py              # sensitivity analysis, figures
python scripts/download.py --liu && python src/extract_features.py --liu
python src/extract_features.py --liu --step 1 && python src/liu_check.py && python src/preictal_trajectory.py
python src/simulate.py && python src/analyze_model.py          # Jansen-Rit (SIMULATED)
```
The sensitivity analysis also needs `extract_features.py` with `--multitaper`, `--max-peaks 8`, both, and
`--regions`. Data: CHB-MIT Scalp EEG Database (PhysioNet), fetched by `scripts/download.py`.
