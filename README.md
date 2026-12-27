# Aperiodic EEG activity during seizures (CHB-MIT)

## What this project is about
The background (aperiodic, 1/f) part of the EEG spectrum has a slope (the exponent) and a level (power). The
exponent is often read as a marker of the brain's excitation-inhibition balance, and seizures are the clearest
case of that balance breaking down. This project asks what seizures do to the aperiodic spectrum, whether the
answer holds in new patients, and what decides the direction of the exponent change.

## How I did it
- **Data:** CHB-MIT pediatric scalp EEG in two independent cohorts: discovery (chb01-chb10, 10 children,
  55 seizures) and replication (chb11-chb24, 12 children, 92 seizures; chb21 is chb01 recorded later and was
  left out, chb12 was excluded for a montage change). The replication used the code unchanged.
- **Features:** 10-second windows, 18 bipolar channels averaged, spectral parameterization (specparam) at 2-20 Hz
  and 2-40 Hz, giving the exponent, the aperiodic power at 10 Hz and the seizure's dominant rhythm.
- **Analysis:** each seizure compared with the half hour before it in the same recording; a mixed model with the
  patient as a random effect; fake seizures in seizure-free recordings as a null; the same analysis repeated over
  128 combinations of analysis choices (spectrum, fit range, peak limit, baseline, fit quality, muscle, aggregation).
- **Model:** a Jansen-Rit neural mass simulation (SIMULATED) to see whether the exponent tracks E-I balance.

## What I found (real data; discovery / replication)
1. **Seizures raise aperiodic power in almost every child:** +1.02 / +0.65 log10 (about 10-fold / 4.5-fold),
   in 10 of 10 / 11 of 12 children, and above zero in all 128 analyses in both cohorts.
2. **The exponent changes in a patient-specific direction:** children differ strongly (ICC 0.59 / 0.67,
   p = 2e-7 / 1e-13, significant in 117 / 128 of the 128 analyses) and about half change beyond their own null
   (5 of 10 / 5 of 11), but there is no shared direction (-0.07 / -0.15, CI includes 0 in every analysis).
3. **The direction follows how the seizure redistributes power across frequencies** (within-patient
   r = -0.82 / -0.62) and, for some children, the fit range and baseline state. The single dominant rhythm
   frequency does **not** predict it (p = 0.057 / 0.9).
4. In the model, the exponent followed the alpha rhythm more than E-I balance.

All tables are in `RESULTS.md`, written by `src/report.py` from the files in `results/`.

## What I learned
- A finding is worth much more once it replicates in new patients with the code frozen.
- A group average can hide patients going in opposite directions; the patient has to be the unit.
- Analysis choices (fit range, baseline) can flip a result, so robustness has to be shown, not assumed.
- A measure can be coupled to another by construction: the usual "offset" moves with the slope, so I measured
  power inside the fit range (the offset replicated less well: above zero in 70 of 128 replication analyses).
- A plausible mechanism can fail its test: the dominant-rhythm hypothesis did not hold, and that is a result too.

## Run
```bash
conda env create -f environment.yml && conda activate p1-seizure
python scripts/download.py && python src/extract_features.py      # also --regions, --multitaper, --max-peaks 8, both
python src/analyze.py && python src/sensitivity_analysis.py && python src/figures.py
# replication: the same commands with COHORT=replication (on Windows: set COHORT=replication)
python src/report.py                                              # writes RESULTS.md from results/
```
