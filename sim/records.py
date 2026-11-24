"""Build the record store from downloaded PEER .AT2 files.

Usage:
    python -m sim.records --at2-dir data/raw_records --meta data/record_metadata.csv --out data/records.pkl

Stores both horizontal components of each RSN under keys "<RSN>_H1" / "<RSN>_H2" with:
  acc (g, original dt), dt, T/Sa (5% pseudo-spectrum from the original-rate record),
  acc50 (50 Hz, 60 s, for the CNN), D595, T_usable (1 / lowest usable frequency),
  and event metadata from the PEER search results.
"""
import argparse
import os
import pickle

import numpy as np
import pandas as pd

from .gm import read_at2, resample, fix_length, response_spectrum, significant_duration

# dense grid used for baselines, Sa(T1) lookup, and Sa_avg; network inputs are interpolated from it
T_DENSE = np.logspace(np.log10(0.04), np.log10(8.0), 120)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--at2-dir", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", default="data/records.pkl")
    a = ap.parse_args()

    meta = pd.read_csv(a.meta)
    store, missing = {}, []
    for _, r in meta.iterrows():
        for comp in ("h1", "h2"):
            path = os.path.join(a.at2_dir, str(r[f"file_{comp}"]).strip())
            if not os.path.isfile(path):
                missing.append(path)
                continue
            acc, dt, _ = read_at2(path)
            store[f"{int(r.RSN)}_{comp.upper()}"] = dict(
                rsn=int(r.RSN), comp=comp.upper(), file=os.path.basename(path),
                event=r.event, M=r.M, Rrup=r.Rrup, Vs30=r.Vs30, pulse=bool(r.pulse), Tp=r.Tp,
                T_usable=(1.0 / r.lowest_usable_freq) if r.lowest_usable_freq > 0 else np.inf,
                acc=acc.astype(np.float32), dt=dt,
                T=T_DENSE, Sa=response_spectrum(acc, dt, T_DENSE),
                acc50=fix_length(resample(acc, dt, 0.02), 3000).astype(np.float32),
                D595=significant_duration(acc, dt),
            )
    pickle.dump(store, open(a.out, "wb"))
    print(f"saved {len(store)} components from {len({v['rsn'] for v in store.values()})} records to {a.out}")
    if missing:
        print(f"{len(missing)} files not found, e.g. {missing[:3]}")


if __name__ == "__main__":
    main()
