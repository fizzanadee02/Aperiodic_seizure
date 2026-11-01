import numpy as np
import mne
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import welch
from specparam import SpectralModel
from extract_features import COMMON

mne.set_log_level("ERROR")
raw = mne.io.read_raw_edf("data/chb-mit/chb02/chb02_01.edf", preload=True, verbose=False)
raw.pick([c for c in COMMON if c in raw.ch_names])
raw.filter(1.0, 45.0, verbose=False)
fs = raw.info["sfreq"]
seg = raw.get_data()[:, int(600 * fs):int(610 * fs)]
f, p = welch(seg, fs=fs, nperseg=int(4 * fs), axis=-1)
p = p.mean(axis=0)

sm = SpectralModel(peak_width_limits=(1, 8), max_n_peaks=4, verbose=False)
sm.fit(f, p, [2, 40])
offset, exponent = sm.get_params("aperiodic")
m = (f >= 2) & (f <= 40)
plt.plot(f[m], np.log10(p[m]), label="data")
plt.plot(f[m], offset - exponent * np.log10(f[m]), "--", label="aperiodic fit")
plt.xlabel("Frequency (Hz)")
plt.ylabel("log10 power")
plt.title(f"chb02_01, 600 s: exponent={exponent:.2f}, R2={float(sm.get_metrics('gof')):.2f}")
plt.legend()
plt.savefig("figures/check_fit.png", dpi=150)
print("Saved figures/check_fit.png")