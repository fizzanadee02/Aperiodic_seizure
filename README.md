# Aperiodic-seizure
Simulation guided analysis of the aperiodic EEG activity in seizure states

# Aperiodic EEG activity across seizure states: a simulation-guided study

Work in progress (Oct 2026). Numbers below are preliminary (3 patients so far).

## Question
Does the aperiodic exponent of scalp EEG track excitation-inhibition (E-I)
balance? Tested in a Jansen-Rit neural mass model and in CHB-MIT seizure EEG.

## Methods (summary)
- Jansen-Rit simulation (Euler-Maruyama), sweep over excitatory gain A and inhibitory gain B
- Spectral parameterization with specparam 2.0.0rc7; primary fit range 2-20 Hz, sensitivity 2-40 Hz
- CHB-MIT: 18 common channels, 1-45 Hz band-pass, 10 s windows, ictal vs preictal within the same file

## Preliminary findings
- Model: higher A/B ratio goes with a lower exponent (Spearman rho = -0.65 on 36 grid means, 95% bootstrap CI -0.80 to -0.41)
- CHB-MIT: power rose in all three bands in 16 of 16 seizures; the sign of the exponent change depended on the fit range

## Reproduce (Anaconda Prompt, from the repo root)
```bash
conda env create -f environment.yml
conda activate p1-seizure
python src/run_ei_sweep.py
python src/analyze_sweep.py
python scripts/download_chbmit.py
python src/extract_features.py
python src/analyze_chbmit.py
python src/check_bands.py
```

## Data
CHB-MIT Scalp EEG Database (PhysioNet). Not included; downloaded by the script. Check the licence on the PhysioNet page.

## Limitations
Exploratory study, not a clinical tool. Simplified single-patch model with fixed
synaptic constants, scalp EEG, few patients, possible muscle artifact in ictal windows.
