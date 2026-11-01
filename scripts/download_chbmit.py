import os
import re
import urllib.request

BASE = "https://physionet.org/files/chbmit/1.0.0"
PATIENTS = ["chb01", "chb02", "chb03","chb04", "chb05", "chb06", "chb07", "chb08", "chb09", "chb10"]
OUT = "data/chb-mit"
MIN_BYTES = 1_000_000  # an EDF smaller than this is considered broken


def fetch(url, dest):
    if dest.endswith(".txt"):
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            print("already have", dest)
            return
    elif os.path.exists(dest) and os.path.getsize(dest) > MIN_BYTES:
        print("already have", dest)
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print("downloading", url)
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        expected = int(r.headers.get("Content-Length", 0))
        written = 0
        with open(tmp, "wb") as f:
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                written += len(chunk)
    if expected and written != expected:
        os.remove(tmp)
        raise IOError(f"truncated download: got {written} of {expected} bytes")
    os.replace(tmp, dest)


for pid in PATIENTS:
    summary = f"{OUT}/{pid}/{pid}-summary.txt"
    fetch(f"{BASE}/{pid}/{pid}-summary.txt", summary)
    text = open(summary, encoding="utf-8", errors="ignore").read()

    with_seizure, without = [], []
    for block in re.split(r"(?=File Name:)", text):
        m = re.search(r"File Name:\s*(\S+\.edf)", block)
        if not m:
            continue
        n = re.search(r"Number of Seizures in File:\s*(\d+)", block)
        if n and int(n.group(1)) > 0:
            with_seizure.append(m.group(1))
        else:
            without.append(m.group(1))

    chosen = with_seizure + without[:3]
    print(pid, "-> seizure files:", len(with_seizure), "| total:", len(chosen))
    for name in chosen:
        try:
            fetch(f"{BASE}/{pid}/{name}", f"{OUT}/{pid}/{name}")
        except Exception as e:
            print("FAILED", name, e)

print("Done.")