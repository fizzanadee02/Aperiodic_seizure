import glob
import os
import sys

DELETE = "--delete" in sys.argv


def expected_size(path):
    """Size an EDF file should have, computed from its own header."""
    with open(path, "rb") as f:
        h = f.read(256)
        header_bytes = int(h[184:192])
        n_records = int(h[236:244])
        ns = int(h[252:256])
        f.seek(256 + ns * 216)
        samples = [int(f.read(8)) for _ in range(ns)]
    return header_bytes + n_records * sum(samples) * 2


bad, total = [], 0
for p in sorted(glob.glob("data/chb-mit/chb*/*.edf")):
    total += 1
    got, want = os.path.getsize(p), expected_size(p)
    if got < want:
        bad.append(p)
        print(f"INCOMPLETE {p}  {got/1e6:7.1f} of {want/1e6:7.1f} MB ({100*got/want:3.0f}%)")
        if DELETE:
            os.remove(p)
print(f"\n{total} files checked, {len(bad)} incomplete" + (" (deleted)" if DELETE and bad else ""))