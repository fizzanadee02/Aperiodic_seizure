import glob
import os
from collections import Counter
import mne
from labels import parse_summary

mne.set_log_level("ERROR")
for folder in sorted(glob.glob("data/chb-mit/chb*")):
    pid = os.path.basename(folder)
    durs = {}
    for p in sorted(glob.glob(f"{folder}/*.edf")):
        raw = mne.io.read_raw_edf(p, preload=False, verbose=False)
        durs[os.path.basename(p)] = raw.n_times / raw.info["sfreq"]
    if not durs:
        continue
    usual = Counter(round(v) for v in durs.values()).most_common(1)[0][0]
    summ = parse_summary(f"{folder}/{pid}-summary.txt")
    for name, d in durs.items():
        flags = []
        if abs(d - usual) > 60:
            flags.append(f"duration differs from the usual {usual} s")
        for r in summ[summ.file == name].itertuples():
            if r.end_s > d:
                flags.append(f"seizure ends at {r.end_s} s, after the file ends")
        print(f"{pid} {name:16s} {d:7.0f} s", ("  <-- CHECK: " + "; ".join(flags)) if flags else "")