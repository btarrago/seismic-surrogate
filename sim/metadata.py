"""Parse PEER NGA-West2 _SearchResults.csv files into one metadata table.

Usage:
    python -m sim.metadata data/search_results/*.csv --out data/record_metadata.csv
"""
import argparse
import csv
import io

import pandas as pd

COLS = {
    "Record Sequence Number": "RSN",
    "Earthquake Name": "event",
    "Year": "year",
    "Station Name": "station",
    "Magnitude": "M",
    "Mechanism": "mechanism",
    "Rjb (km)": "Rjb",
    "Rrup (km)": "Rrup",
    "Vs30 (m/sec)": "Vs30",
    "Tp-Pulse Period (sec)": "Tp",
    "5-95% Duration (sec)": "D595_peer",
    "Arias Intensity (m/sec)": "arias",
    "Lowest Useable Frequency (Hz)": "lowest_usable_freq",
    "Horizontal-1 Acc. Filename": "file_h1",
    "Horizontal-2 Acc. Filename": "file_h2",
    "Vertical Acc. Filename": "file_v",
}


def parse(path):
    lines = open(path, encoding="utf-8", errors="ignore").read().splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip().startswith("Result ID"))
    block = []
    for l in lines[start:]:
        if not l.strip():
            break
        block.append(l)
    rows = list(csv.reader(io.StringIO("\n".join(block)), skipinitialspace=True))
    df = pd.DataFrame(rows[1:], columns=[c.strip() for c in rows[0]])
    df = df[[c for c in COLS if c in df.columns]].rename(columns=COLS)
    for c in df.columns:
        df[c] = df[c].str.strip()
    for c in ["RSN", "year", "M", "Rjb", "Rrup", "Vs30", "D595_peer", "arias", "lowest_usable_freq"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Tp"] = pd.to_numeric(df["Tp"].replace("-", None), errors="coerce")
    df["pulse"] = df["Tp"].notna()
    df["event"] = df["event"].str.replace("_ ", ", ", regex=False)
    df["source_file"] = path
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="data/record_metadata.csv")
    a = ap.parse_args()
    df = pd.concat([parse(f) for f in a.files]).drop_duplicates("RSN").sort_values("RSN")
    df.to_csv(a.out, index=False)
    print(f"{len(df)} records from {df.event.nunique()} events -> {a.out}")


if __name__ == "__main__":
    main()
