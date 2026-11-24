"""Turn simulation runs into arrays for the networks.

Builds, for every run:
  spec  (50,)   ln Sa of the SCALED record at 50 log-spaced periods (0.05-5 s)
  dur   (1,)    ln D5-95 (s)
  bldg  (4,)    n_stories, ln T1, gamma, alpha
  rec   (3000,) 50 Hz, 60 s scaled record (g), for the CNN
  y     (12,)   ln peak interstory drift per story (zero-padded above the roof)
  ymax  ()      ln max drift over all stories
  mask  (12,)   1 for real stories, 0 for padding
  c     ()      collapse flag
  ln_sa_T1, ln_sa_avg (1,)  scalar IMs, for IM-only ablation networks
and a train / val / test split by earthquake. The test earthquakes are the SAME ones
the baselines held out (read from baseline_results_runs.parquet), so results are comparable.

Usage:
    python -m ml.dataset --runs data/runs --records data/records.pkl \
        --baseline data/baseline_results_runs.parquet --out data/arrays.npz
"""
import argparse
import glob
import os
import pickle

import numpy as np
import pandas as pd

from sim.gm import PERIODS

N_SLOTS = 12          # max stories


def load_runs(runs_dir):
    files = sorted(glob.glob(os.path.join(runs_dir, "chunk_*.parquet")))
    return pd.concat(pd.read_parquet(f) for f in files).reset_index(drop=True)


def build_arrays(runs, recs, bld):
    n = len(runs)
    spec = np.zeros((n, len(PERIODS)), np.float32)
    dur = np.zeros((n, 1), np.float32)
    rec = np.zeros((n, 3000), np.float32)
    for i, (key, s) in enumerate(zip(runs.rec, runs.scale)):
        r = recs[key]
        # ln Sa of the scaled record: interpolate the stored spectrum in log-log space, then add ln(scale)
        spec[i] = np.interp(np.log(PERIODS), np.log(r["T"]), np.log(r["Sa"])) + np.log(s)
        dur[i, 0] = np.log(r["D595"])
        rec[i] = r["acc50"] * s

    b = bld.loc[runs.bid]
    bldg = np.c_[b.n_stories.values, np.log(runs.T1_model.values), b.gamma.values, b.alpha.values].astype(np.float32)

    y = np.zeros((n, N_SLOTS), np.float32)
    mask = np.zeros((n, N_SLOTS), np.float32)
    for i, d in enumerate(runs.peak_drift):
        d = np.asarray(d, float)
        k = len(d)
        y[i, :k] = np.log(np.maximum(d, 1e-6))
        mask[i, :k] = 1.0
    ymax = np.log(runs.max_drift.values).astype(np.float32)
    c = runs.collapse.values.astype(np.float32)
    return dict(spec=spec, dur=dur, bldg=bldg, rec=rec, y=y, ymax=ymax, mask=mask, c=c)


def make_splits(events, test_events, val_frac=0.15, seed=0):
    """Test = baseline's held-out earthquakes. Val = ~val_frac of the remaining runs, by whole earthquake."""
    events = np.asarray(events)
    is_test = np.isin(events, list(test_events))
    rest = pd.Series(events[~is_test])
    counts = rest.value_counts()
    rng = np.random.default_rng(seed)
    order = np.array(counts.index, copy=True)
    rng.shuffle(order)
    val_events, n = set(), 0
    for e in order:
        if n >= val_frac * len(rest):
            break
        val_events.add(e)
        n += counts[e]
    is_val = np.isin(events, list(val_events))
    split = np.where(is_test, 2, np.where(is_val, 1, 0)).astype(np.int8)   # 0 train, 1 val, 2 test
    return split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="data/runs")
    ap.add_argument("--records", default="data/records.pkl")
    ap.add_argument("--baseline", default="data/baseline_results_runs.parquet")
    ap.add_argument("--out", default="data/arrays.npz")
    a = ap.parse_args()

    runs = load_runs(a.runs)
    recs = pickle.load(open(a.records, "rb"))
    bld = pd.read_csv(os.path.join(a.runs, "buildings.csv")).set_index("bid")
    base = pd.read_parquet(a.baseline)
    test_events = set(base.event[base.is_test])

    arr = build_arrays(runs, recs, bld)
    assert (base.rec.values == runs.rec.values).all(), "run order differs from baseline file"
    # scalar IMs of the scaled record (same values the baselines use), for the IM-only ablation networks
    arr["ln_sa_T1"] = np.log(base.sa_T1.values).astype(np.float32)[:, None]
    arr["ln_sa_avg"] = np.log(base.sa_avg.values).astype(np.float32)[:, None]
    split = make_splits(runs.event.values, test_events)
    meta = dict(
        event=np.array(runs.event.values, dtype=str), bid=runs.bid.values.astype(int), ratio=runs.ratio.values.astype(float),
        pulse=np.array([recs[k]["pulse"] for k in runs.rec], bool), M=np.array([recs[k]["M"] for k in runs.rec], float),
        Rrup=np.array([recs[k]["Rrup"] for k in runs.rec], float), rec_key=np.array(runs.rec.values, dtype=str),
    )
    np.savez(a.out, split=split, periods=PERIODS, **arr, **meta)
    for k, name in enumerate(["train", "val", "test"]):
        m = split == k
        print(f"{name:5s}: {m.sum():6d} runs, {len(set(runs.event[m])):3d} earthquakes, collapse {arr['c'][m].mean():.1%}")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
