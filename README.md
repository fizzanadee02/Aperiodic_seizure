# Seizures raise broadband aperiodic EEG power in every patient; the exponent shifts in a patient-specific direction

All results are **REAL DATA** (CHB-MIT pediatric scalp EEG) unless marked **SIMULATED**. Every number below is
generated from the committed outputs by `src/report.py`; see `RESULTS.md` for the full tables.

## Question
The aperiodic (1/f) part of the EEG spectrum is described by a slope (exponent) and a level, and is widely read as
a marker of excitation-inhibition balance. What do seizures actually do to it, what decides the direction of the
exponent change, and how well do aperiodic features detect seizures when tested on seizures the model has not seen?

## Findings
1. **Seizures raise broadband aperiodic power consistently.** Fitted aperiodic power at 10 Hz rises by
   +1.02 log10 (about 10-fold; 95% CI +0.67 to +1.37) in 50 of 55 seizures and in **10 of 10 patients**.
   It is measured inside the fit range, because the usual "offset" (power at 1 Hz) is pulled up and down by the
   slope (offset and exponent changes correlate, rho = +0.65); the offset tells the same story less cleanly
   (+0.89, 8 of 10 patients).
2. **The exponent change is real but patient-specific.** Patients differ strongly (ICC 0.59, p = 2e-7) and are
   consistent across their own seizures (chb05 down in 5/5, chb10 down in 7/7, chb08 up in 5/5); 5 of 10 patients
   change beyond what fake seizures in their own seizure-free EEG produce (FDR-corrected). Because the directions
   differ, there is no shared group shift (-0.07, 95% CI -0.48 to +0.34).
3. **The direction follows where the seizure puts its power.** Within patients, the exponent change tracks the
   shift of power between 2-8 and 8-20 Hz (r = -0.82): slow ictal rhythms steepen the spectrum, fast ones
   flatten it. For some patients the baseline also matters: chb08's preictal period is far less sleep-like than
   its seizure-free EEG, and its exponent rise shrinks from +1.07 to +0.12 against the seizure-free baseline.
4. **Aperiodic features detect a patient's unseen seizures, but random cross-validation overstates them.**
   Per-patient classifiers on exponent + offset reach 0.84-0.85 balanced accuracy with leave-one-seizure-out
   (22 children; chb21 is chb01 recorded later). Random 10-fold scores 2-3 points higher (exponent alone: 4-6
   points, higher in 16-20 of 22 children). The same comparison with the 90%-overlapping windows used by Liu et
   al. (2023, 99.95% reported) is section 7b of `RESULTS.md`.
5. **No frontal preictal steepening, and no change in the hour before onset beyond seizure-free control hours**,
   unlike a region-wise report on the same dataset (Ozel 2026).

The sensitivity analysis repeats finding 1-2 over 128 combinations of analysis choices (spectrum, fit range, peak
limit, baseline, fit-quality filter, muscle windows, aggregation) and measures how much each choice moves each
patient's estimate.

## Data and methods
- **Patients:** chb01-chb10 for the main analysis (55 seizures, 31,615 windows after the seizure-free rule); all
  CHB-MIT cases for the detection check (chb12 excluded: montage change).
- **Features:** 18 bipolar channels, 1-45 Hz, 10 s windows, channel-averaged Welch spectra, specparam fits at
  2-20 Hz (primary) and 2-40 Hz.
- **Contrast:** ictal minus preictal per seizure (same file, 10 min after an earlier seizure excluded), mixed model
  with patient as a random effect, checked against matched fake seizures.
- **Model (SIMULATED):** a Jansen-Rit sweep over excitatory (A) and inhibitory (B) gain; the 2-20 Hz exponent
  followed alpha power more than A/B, which motivated testing real seizures.

## Limitations
One pediatric dataset and 10 patients in the main analysis; channel-averaged scalp EEG, which can miss focal
changes; possible muscle noise; no knee model. Medication was being tapered during monitoring, and anti-seizure
drugs themselves flatten the exponent; sleep state differs between baselines. The detection check uses 4 features
instead of Liu et al.'s 115, so it measures the evaluation gap, not their model's accuracy.

## Related work (2025-2026)
Waveform shape drives seizure slope changes ([Heidiri 2025](https://doi.org/10.1523/jneurosci.0146-25.2025));
consistent cortical slope changes are absent while broadband power rises ([thalamocortical SEEG, 2026](https://doi.org/10.1002/adbn.70002));
the exponent depends on the fit range ([Boncompte 2025](https://doi.org/10.1109/tnsre.2025.3649641));
anti-seizure drugs ([Clin Neurophysiol 2026](https://doi.org/10.1016/j.clinph.2026.2112398)) and sleep
([Sleep 2026](https://doi.org/10.1093/sleep/zsag270)) shift it; multiverse analyses of EEG markers
([eLife 2025](https://doi.org/10.7554/eLife.101727), [eLife 2026](https://doi.org/10.7554/eLife.111114));
leakage in EEG evaluation ([Front Neurosci 2024](https://doi.org/10.3389/fnins.2024.1373515)).

## Run
Settings are in `src/common.py`. Raw EEG is not tracked; of the feature tables only the main one is committed.
```bash
conda env create -f environment.yml && conda activate p1-seizure
python scripts/download.py && python src/extract_features.py && python src/analyze.py
python src/extract_features.py --multitaper && python src/extract_features.py --max-peaks 8
python src/extract_features.py --multitaper --max-peaks 8 && python src/extract_features.py --regions
python src/sensitivity_analysis.py && python src/figures.py
python scripts/download.py --liu && python src/extract_features.py --liu && python src/extract_features.py --liu --step 1
python src/liu_check.py && python src/preictal_trajectory.py
python src/simulate.py && python src/analyze_model.py          # Jansen-Rit (SIMULATED)
python src/report.py                                           # writes RESULTS.md from results/
```
Tests: `python test/test_extraction.py` and `python test/test_leakage.py`.
