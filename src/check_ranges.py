import numpy as np
import mne
from scipy.signal import welch
from specparam import SpectralModel
from extract_features import COMMON

mne.set_log_level("ERROR")
FILES = ["data/chb-mit/chb01/chb01_01.edf",
         "data/chb-mit/chb02/chb02_01.edf",
         "data/chb-mit/chb03/chb03_01.edf"]
SETTINGS = {"fixed 2-40": ("fixed", [2, 40]),
            "fixed 2-20": ("fixed", [2, 20]),
            "knee 2-40": ("knee", [2, 40])}

results = {k: [] for k in SETTINGS}
for path in FILES:
    raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
    raw.pick([c for c in COMMON if c in raw.ch_names])
    raw.filter(1.0, 45.0, verbose=False)
    fs = raw.info["sfreq"]
    data = raw.get_data()
    for t0 in range(0, int(data.shape[1] / fs) - 10, 120):
        seg = data[:, int(t0 * fs):int((t0 + 10) * fs)]
        f, p = welch(seg, fs=fs, nperseg=int(4 * fs), axis=-1)
        p = p.mean(axis=0)
        for name, (mode, rng) in SETTINGS.items():
            try:
                sm = SpectralModel(aperiodic_mode=mode, peak_width_limits=(1, 8),
                                   max_n_peaks=4, verbose=False)
                sm.fit(f, p, rng)
                results[name].append((float(sm.get_metrics("error")),
                                      float(sm.get_metrics("gof")),
                                      sm.get_params("aperiodic")[-1]))
            except Exception:
                pass

print("setting        n   mean_error  mean_r2  mean_exponent")
for name, rows in results.items():
    a = np.array(rows)
    print(f"{name:12s} {len(a):4d}   {a[:,0].mean():.3f}      {a[:,1].mean():.2f}     {a[:,2].mean():.2f}")