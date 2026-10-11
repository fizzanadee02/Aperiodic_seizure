import os
import re
import urllib.request

BASE = "https://physionet.org/files/chbmit/1.0.0"
PATIENTS = ["chb01", "chb02", "chb03"]
OUT = "data/chb-mit"


def fetch(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print("already have", dest)
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print("downloading", url)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as r, open(dest, "wb") as f:
        f.write(r.read())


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
    print(pid, "-> seizure files:", len(with_seizure), "| total to download:", len(chosen))
    for name in chosen:
        fetch(f"{BASE}/{pid}/{name}", f"{OUT}/{pid}/{name}")

print("Done.")