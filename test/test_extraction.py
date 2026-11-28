import os
import sys
import tempfile
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import extract_features  # noqa: E402
from common import COMMON  # noqa: E402

FS, DUR, SZ = 256, 600, (400, 460)


def colored_noise(rng, n, exponent):
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / FS)
    f[0] = f[1]
    return np.fft.irfft(spec / f ** (exponent / 2), n)


def write_edf(path):
    import mne
    rng = np.random.default_rng(0)
    n = FS * DUR
    data = np.array([colored_noise(rng, n, 1.5) for _ in COMMON])
    s0, s1 = SZ[0] * FS, SZ[1] * FS
    data[:, s0:s1] += 3 * np.array([colored_noise(rng, s1 - s0, 2.5) for _ in COMMON])
    data *= 20e-6 / data.std()
    raw = mne.io.RawArray(data, mne.create_info(COMMON, FS, "eeg"), verbose=False)
    mne.export.export_raw(path, raw, fmt="edf", overwrite=True, verbose=False)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(f"{tmp}/chbXX")
        write_edf(f"{tmp}/chbXX/chbXX_01.edf")
        extract_features.DATA = tmp
        rows, why = extract_features.process_file("chbXX", "chbXX_01.edf", [SZ])
    assert why is None, why
    import pandas as pd
    d = pd.DataFrame(rows)
    print(d.groupby("label")[["exponent", "offset", "exponent_wide", "offset_wide", "r2"]].median().round(2))
    counts = d.label.value_counts()
    assert counts["ictal"] == 6 and counts["preictal"] == 40, counts
    assert d[["exponent", "offset", "exponent_wide", "offset_wide"]].notna().all().all(), "some fits failed"
    med = d.groupby("label")[["exponent", "offset"]].median()
    assert med.loc["ictal", "exponent"] > med.loc["preictal", "exponent"], "steeper seizure should raise exponent"
    assert med.loc["ictal", "offset"] > med.loc["preictal", "offset"], "louder seizure should raise offset"
    print("\nPASS")
