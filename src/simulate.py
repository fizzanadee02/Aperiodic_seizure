import os
import numpy as np
import pandas as pd
from scipy.signal import welch
from joblib import Parallel, delayed
from common import RESULTS, log_output, PRIMARY, WIDE, fit_spectrum

A_VALUES = np.round(np.linspace(2.5, 5.0, 6), 2)
B_VALUES = np.round(np.linspace(15.0, 35.0, 6), 1)
SEEDS = [0, 1, 2]
T_SEC = 20
ALPHA = (6, 14)       # peaks in this range count as alpha


def _sigmoid(v, e0=2.5, v0=6.0, r=0.56):
    return 2 * e0 / (1 + np.exp(r * (v0 - v)))


def simulate(A=3.25, B=22.0, C=135.0, p_mean=220.0, p_sd=5.0,
             a=100.0, b=50.0, T=20.0, dt=1e-4, fs_out=500, burn=2.0, seed=0):
    """Euler-Maruyama integration. p_sd scales the noise as a diffusion coefficient (multiplied by sqrt(dt)).
    Returns the pyramidal membrane potential y1 - y2 (mV) at fs_out Hz, after the burn-in."""
    rng = np.random.default_rng(seed)
    C1, C2, C3, C4 = C, 0.8 * C, 0.25 * C, 0.25 * C
    n_steps = int((T + burn) / dt)
    step_out = int(round(1 / (fs_out * dt)))
    x = np.zeros(6)
    out = []
    sqdt = np.sqrt(dt)
    noise = rng.standard_normal(n_steps)
    for i in range(n_steps):
        y0, y1, y2, d0, d1, d2 = x
        dx = np.empty(6)
        dx[0], dx[1], dx[2] = d0, d1, d2
        dx[3] = A * a * _sigmoid(y1 - y2) - 2 * a * d0 - a * a * y0
        dx[4] = A * a * (p_mean + C2 * _sigmoid(C1 * y0)) - 2 * a * d1 - a * a * y1
        dx[5] = B * b * C4 * _sigmoid(C3 * y0) - 2 * b * d2 - b * b * y2
        x = x + dx * dt
        x[4] += A * a * p_sd * sqdt * noise[i]
        if i % step_out == 0:
            out.append(x[1] - x[2])
    eeg = np.asarray(out)
    return eeg[int(burn * fs_out):], fs_out


def psd(eeg, fs, nperseg=None):
    nperseg = nperseg or int(4 * fs)
    return welch(eeg - eeg.mean(), fs=fs, nperseg=nperseg)


def fit_one(A, B, seed):
    eeg, fs = simulate(A=A, B=B, T=T_SEC, seed=seed)
    f, p = psd(eeg, fs)
    row = dict(A=A, B=B, seed=seed, rms=float(eeg.std()))
    w = fit_spectrum(f, p, WIDE)          # wide fit: also used for the peak features
    if w is None:
        row.update(error_wide="fit failed")
    else:
        pk = w["peaks"]
        # no peak = zero power above the aperiodic fit
        top_cf, top_pw, cf, pw, has_alpha = np.nan, 0.0, np.nan, 0.0, False
        if len(pk):
            top_cf, top_pw = pk[np.argmax(pk[:, 1]), :2]
            al = pk[(pk[:, 0] >= ALPHA[0]) & (pk[:, 0] <= ALPHA[1])]
            if len(al):
                cf, pw = al[np.argmax(al[:, 1]), :2]
                has_alpha = True
        row.update(offset_wide=w["offset"], exponent_wide=w["exponent"], r2_wide=w["r2"],
                   fit_error_wide=w["error"], alpha_cf=cf, alpha_pw=pw, has_alpha=has_alpha,
                   top_cf=top_cf, top_pw=top_pw)
    s = fit_spectrum(f, p, PRIMARY)       # primary fit, done even if the wide fit failed
    if s is None:
        row.update(error="fit failed")
    else:
        row.update(offset=s["offset"], exponent=s["exponent"], r2=s["r2"], fit_error=s["error"])
    return row


if __name__ == "__main__":
    log_output("simulate")
    os.makedirs(RESULTS, exist_ok=True)
    jobs = [(a, b, s) for a in A_VALUES for b in B_VALUES for s in SEEDS]
    print(f"Running {len(jobs)} simulations...", flush=True)
    rows = Parallel(n_jobs=-1, verbose=5)(delayed(fit_one)(*j) for j in jobs)
    pd.DataFrame(rows).to_csv(f"{RESULTS}/ei_sweep.csv", index=False)
    print(f"Saved {RESULTS}/ei_sweep.csv")