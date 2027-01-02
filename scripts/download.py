import glob
import os
import sys
import time
import urllib.request
import urllib.parse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from common import DATA, PATIENTS, selected_files, summary_path, expected_size, file_complete

# PhysioNet itself, or its open-data mirror on AWS S3 (same files): set CHBMIT_BASE to switch
BASE = os.environ.get("CHBMIT_BASE", "https://physionet.org/files/chbmit/1.0.0")
# the cohort's patients (COHORT=discovery or replication), or a subset: CHBMIT_PATIENTS=chb01,chb02
PATIENTS = os.environ["CHBMIT_PATIENTS"].split(",") if os.environ.get("CHBMIT_PATIENTS") else PATIENTS
TRIES = 3


def fetch(url, dest):
    """Download to dest.part, check the byte count against Content-Length, then move into place."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        expected = int(r.headers.get("Content-Length", 0))
        written = 0
        with open(tmp, "wb") as f:
            while chunk := r.read(1024 * 1024):
                f.write(chunk)
                written += len(chunk)
    if expected and written != expected:
        os.remove(tmp)
        raise IOError(f"truncated download: got {written} of {expected} bytes")
    os.replace(tmp, dest)


def fetch_with_retries(url, dest, ok):
    """Fetch until ok(dest) is true. Returns True on success."""
    if ok(dest):
        return True
    for attempt in range(1, TRIES + 1):
        print("downloading", url, f"(attempt {attempt})", flush=True)
        try:
            fetch(url, dest)
            if ok(dest):
                return True
            print("  incomplete after download")
        except Exception as e:
            print("  failed -", e, flush=True)
        time.sleep(5 * attempt)
    return False


def download():
    failed = []
    if not fetch_with_retries(f"{BASE}/SUBJECT-INFO", f"{DATA}/SUBJECT-INFO", lambda p: os.path.exists(p) and os.path.getsize(p) > 0):
        failed.append("SUBJECT-INFO")            # age and sex of each case (chb24 is not listed)
    for pid in PATIENTS:
        summ = summary_path(pid)
        if not fetch_with_retries(f"{BASE}/{pid}/{pid}-summary.txt", summ,
                                  lambda p: os.path.exists(p) and os.path.getsize(p) > 0):
            failed.append(summ)
            continue
        chosen = selected_files(pid)
        print(pid, "-> recordings:", len(chosen), flush=True)
        for name in chosen:
            if not fetch_with_retries(f"{BASE}/{pid}/{urllib.parse.quote(name)}", f"{DATA}/{pid}/{name}", file_complete):
                failed.append(name)
    print("\nFAILED:", failed if failed else "none")


def verify():
    bad, files = [], sorted(glob.glob(f"{DATA}/chb*/*.edf"))
    for p in files:
        got, want = os.path.getsize(p), expected_size(p)
        if want is None:
            bad.append(p)
            print(f"UNREADABLE HEADER {p}  ({got / 1e6:.1f} MB)")
        elif got < want:
            bad.append(p)
            print(f"INCOMPLETE {p}  {got / 1e6:7.1f} of {want / 1e6:7.1f} MB ({100 * got / want:3.0f}%)")
    print(f"{len(files)} EDF files checked, {len(bad)} incomplete or unreadable"
          + (" (run without --check to fetch them again)" if bad else ""))
    return not bad


if __name__ == "__main__":
    if "--check" not in sys.argv:
        download()
    sys.exit(0 if verify() else 1)
