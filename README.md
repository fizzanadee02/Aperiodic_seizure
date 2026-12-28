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

## Tools
- **Python 3.11** in a **conda** environment (`environment.yml`), versions pinned so results reproduce.
- **MNE-Python** 1.13: reading EDF files, channel selection, band-pass filtering, multitaper spectra.
- **specparam** 2.0 (formerly FOOOF): fitting the aperiodic exponent, offset and peaks of each spectrum.
- **SciPy** 1.17: Welch spectra and Wilcoxon tests. The Jansen-Rit model is integrated step by step in NumPy.
- **statsmodels** 0.15: mixed models with the patient as a random effect, FDR correction.
- **NumPy** 2.4, **pandas** 3.0: arrays and the feature tables; **joblib**: processing files in parallel.
- **Matplotlib** 3.11: all figures. **edfio**: writes a synthetic EDF for the extraction test.
- **Data:** CHB-MIT Scalp EEG Database from PhysioNet (or its AWS open-data mirror).
- **Git and GitHub** for version control; every result and log is committed with the code that made it.

## Papers that inspired it
- Gao, Peterson & Voytek 2017, the exponent as a readout of E-I balance: [doi:10.1016/j.neuroimage.2017.06.078](https://doi.org/10.1016/j.neuroimage.2017.06.078)
- Donoghue et al. 2020, spectral parameterization (specparam/FOOOF): [doi:10.1038/s41593-020-00744-x](https://doi.org/10.1038/s41593-020-00744-x)
- Liu et al. 2023, seizure detection from parameterized spectra on CHB-MIT, the starting point: [doi:10.1109/tnsre.2023.3317093](https://doi.org/10.1109/tnsre.2023.3317093)
- Jansen & Rit 1995, the neural mass model: [doi:10.1007/BF00199471](https://doi.org/10.1007/BF00199471)
- Steegen et al. 2016 and Simonsohn et al. 2020, multiverse and specification-curve analysis:
  [doi:10.1177/1745691616658637](https://doi.org/10.1177/1745691616658637), [doi:10.1038/s41562-020-0912-z](https://doi.org/10.1038/s41562-020-0912-z)
- Bakdash & Marusich 2017, repeated-measures correlation: [doi:10.3389/fpsyg.2017.00456](https://doi.org/10.3389/fpsyg.2017.00456)
- Recent work it was checked against: seizure waveform shape drives slope changes ([Heidiri 2025](https://doi.org/10.1523/jneurosci.0146-25.2025));
  broadband power rises without a consistent cortical slope change ([SEEG 2026](https://doi.org/10.1002/adbn.70002));
  the exponent depends on the fit range ([Boncompte 2025](https://doi.org/10.1109/tnsre.2025.3649641));
  anti-seizure drugs ([2026](https://doi.org/10.1016/j.clinph.2026.2112398)) and sleep ([2026](https://doi.org/10.1093/sleep/zsag270)) shift it.
- Data: CHB-MIT Scalp EEG Database (Shoeb 2009) on PhysioNet ([doi:10.13026/C2K01R](https://doi.org/10.13026/C2K01R); Goldberger et al. 2000, [doi:10.1161/01.CIR.101.23.e215](https://doi.org/10.1161/01.CIR.101.23.e215)).

## Limitations
- **Data:** one pediatric dataset (22 children in total) and few seizure-free recordings (3 per child). There is
  no seizure type, onset zone or medication record, so the direction of the exponent change cannot be linked to them.
- **Recording:** scalp EEG averaged over 18 channels can miss focal changes and picks up muscle noise. One child
  (chb12) was excluded for a montage change, and one (chb21) is chb01 recorded again.
- **Confounds:** medication was being tapered during monitoring and anti-seizure drugs flatten the exponent; the
  baseline's sleep state differs between seizures and can flip the direction (4 of 12 replication children).
- **Method:** the exponent depends on the fit range; there is no knee model; the offset is coupled to the exponent.
  The dominant-rhythm test did not explain the direction, so the mechanism is still open.
- **Practical:** about 18 GB of EDF files to download (physionet.org redirects; the AWS mirror is faster), and
  five feature extractions per cohort for the sensitivity analysis.

## Repository structure
```
├── README.md, RESULTS.md         overview; all result tables (written by src/report.py)
├── environment.yml               conda environment (p1-seizure)
├── scripts/download.py           downloads CHB-MIT recordings and checks each one
├── src/
│   ├── common.py                 every setting and shared helper (patients, cohorts, labels, spectra, fits)
│   ├── extract_features.py       10 s windows -> spectra -> specparam fits, band power, dominant rhythm
│   ├── analyze.py                seizure contrast, mixed models, baseline, rhythm, regions, null test
│   ├── sensitivity_analysis.py   the same contrast over 128 analysis choices
│   ├── figures.py                all figures
│   ├── simulate.py, analyze_model.py   Jansen-Rit model sweep and its statistics (SIMULATED)
│   └── report.py                 writes RESULTS.md from results/
├── test/test_extraction.py       extraction check on a signal with a known answer
├── results/                      discovery outputs and logs; results/replication/ for chb11-chb24
├── figures/                      discovery figures; figures/replication/ for chb11-chb24
└── data/chb-mit/                 raw EEG (downloaded, not tracked)
```

## Run
Linux/macOS commands; on Windows replace `COHORT=replication ` with `set COHORT=replication` on its own line first.
```bash
conda env create -f environment.yml && conda activate p1-seizure
export CHBMIT_BASE=https://physionet-open.s3.amazonaws.com/chbmit/1.0.0   # optional: faster mirror
export N_JOBS=4                                                         # optional: parallel files

# discovery cohort (chb01-chb10)
python scripts/download.py
python src/extract_features.py
python src/extract_features.py --regions
python src/extract_features.py --multitaper
python src/extract_features.py --max-peaks 8
python src/extract_features.py --multitaper --max-peaks 8
python src/analyze.py
python src/sensitivity_analysis.py
python src/figures.py

# replication cohort (chb11-chb24): the same steps
COHORT=replication python scripts/download.py
for v in "" "--regions" "--multitaper" "--max-peaks 8" "--multitaper --max-peaks 8"; do
  COHORT=replication python src/extract_features.py $v
done
COHORT=replication python src/analyze.py
COHORT=replication python src/sensitivity_analysis.py
COHORT=replication python src/figures.py data

# model (SIMULATED), test and report
python src/simulate.py && python src/analyze_model.py
python test/test_extraction.py
python src/report.py                                                    # writes RESULTS.md
```
