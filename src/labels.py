import re
import pandas as pd


def parse_summary(path):
    """Return one row per seizure: file, start_s, end_s."""
    text = open(path, encoding="utf-8", errors="ignore").read()
    rows = []
    for block in re.split(r"(?=File Name:)", text):
        m = re.search(r"File Name:\s*(\S+\.edf)", block)
        if not m:
            continue
        fname = m.group(1)
        starts = re.findall(r"Seizure\s*\d*\s*Start Time:\s*(\d+)", block)
        ends = re.findall(r"Seizure\s*\d*\s*End Time:\s*(\d+)", block)
        for s, e in zip(starts, ends):
            rows.append(dict(file=fname, start_s=int(s), end_s=int(e)))
    return pd.DataFrame(rows, columns=["file", "start_s", "end_s"])


if __name__ == "__main__":
    df = parse_summary("data/chb-mit/chb01/chb01-summary.txt")
    print(df)
    print("seizures:", len(df))
    