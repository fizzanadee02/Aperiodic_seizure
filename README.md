# Aperiodic EEG activity during seizures (CHB-MIT)

## What this project is about
The background (aperiodic, 1/f) part of the EEG spectrum has a slope (the exponent) and a level (power). The
exponent is often read as a marker of the brain's excitation-inhibition balance, and seizures are the clearest
case of that balance breaking down. This project asks what seizures actually do to the aperiodic spectrum, what
decides the direction of the exponent change, and how well aperiodic features detect seizures they have not seen.

## How I did it
- **Data:** CHB-MIT pediatric scalp EEG. Main analysis: 10 patients, 55 seizures. Detection check: all cases
  (22 children; chb21 is chb01 recorded later; chb12 excluded for a montage change).
- **Features:** 10-second windows, 18 bipolar channels averaged, spectral parameterization (specparam) at 2-20 Hz
  and 2-40 Hz, giving the exponent and the aperiodic power at 10 Hz.
- **Analysis:** each seizure compared with the half hour before it in the same recording; a mixed model with the
  patient as a random effect; fake seizures in seizure-free recordings as a null; the same analysis repeated over
  128 combinations of analysis choices.
- **Detection check:** per-patient classifiers tested on unseen seizures (leave-one-seizure-out) versus random
  cross-validation, the evaluation behind a reported 99.95% accuracy (Liu et al. 2023).
- **Model:** a Jansen-Rit neural mass simulation (SIMULATED) to see whether the exponent tracks E-I balance.

## What I found (real data)
1. **Seizures raise aperiodic power in every patient:** about 10-fold (+1.02 log10, 95% CI +0.67 to +1.37),
   in 50 of 55 seizures and 10 of 10 patients.
2. **The exponent changes in a patient-specific direction:** most patients are consistent across their own
   seizures and patients differ strongly (ICC 0.59, p = 2e-7), so there is no shared direction (-0.07, 95% CI -0.48 to +0.34).
3. **The direction follows the seizure's rhythm:** slow ictal activity steepens the spectrum and fast activity
   flattens it (within-patient r = -0.82). The baseline's sleep state can also set it.
4. **Aperiodic features detect a child's unseen seizures (balanced accuracy 0.84-0.85)**, and random
   cross-validation scores them 2-6 points higher than that.
5. In the model, the exponent followed the alpha rhythm more than E-I balance.

All tables, including the 128-analysis check and the overlapping-window comparison, are in `RESULTS.md`,
written by `src/report.py` from the files in `results/`.

## What I learned
- A group average can hide patients going in opposite directions; the patient has to be the unit.
- Analysis choices (fit range, baseline) can flip a result, so robustness has to be shown, not assumed.
- A measure can be coupled to another by construction: the usual "offset" moves with the slope, so I measured
  power inside the fit range.
- Random cross-validation on neighbouring EEG windows leaks information and overstates accuracy.
- A model result does not carry over to real EEG automatically.

## Run
```bash
conda env create -f environment.yml && conda activate p1-seizure
python scripts/download.py --liu
python src/extract_features.py        # also: --regions, --multitaper, --max-peaks 8, --multitaper --max-peaks 8
python src/extract_features.py --liu && python src/extract_features.py --liu --step 1
python src/analyze.py && python src/sensitivity_analysis.py && python src/liu_check.py
python src/preictal_trajectory.py && python src/figures.py && python src/report.py
```
