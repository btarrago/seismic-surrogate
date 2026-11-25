"""Generate the simulation dataset.

Job sampling: for each building, draw K (record, intensity) pairs. Intensity is set as a
target ratio R = Sa(T1) / Sa_yield, log-uniform between R_MIN and R_MAX, so every building
gets elastic, inelastic, and near-collapse runs. Scale factors above MAX_SCALE are rejected
and redrawn with another record.

Usage:
    python -m sim.run_batch --records data/records.pkl --n-buildings 80 --per-building 150 --out data/runs

    # new, unseen buildings for the generalization test: different seed and ids, test-earthquake records only
    python -m sim.run_batch --records data/records.pkl --n-buildings 30 --per-building 80 --seed 1 \
        --start-id 1000 --test-events-from data/baseline_results_runs.parquet --out data/runs_newbldg
"""
import argparse
import os
import pickle
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .structures import sample_buildings, build_model, Building, as_dict
from .gm import response_spectrum
from .run import run_one

R_MIN, R_MAX = 0.25, 8.0
MAX_SCALE = 10.0
USABLE_FACTOR = 1.5


def modal_info(b: Building):
    """T1 and first-mode effective mass ratio (numpy, same model as OpenSees elastic incl. P-Delta)."""
    p = b.properties()
    n = b.n_stories
    k = np.full(n, p["k"]) - p["kpd"]
    K = np.zeros((n, n))
    for i in range(n):
        K[i, i] += k[i]
        if i + 1 < n:
            K[i, i] += k[i + 1]
            K[i, i + 1] = K[i + 1, i] = -k[i + 1]
    lam, phi = np.linalg.eigh(K / p["m"])
    T1 = 2 * np.pi / np.sqrt(lam[0])
    f = phi[:, 0]
    rho1 = f.sum() ** 2 / (n * (f ** 2).sum())
    return T1, rho1


def plan_jobs(buildings, records, per_building, seed=0):
    """records: dict key -> record dict (see sim/records.py). A record is eligible for a building only if
    its usable period (1 / lowest usable frequency) is at least USABLE_FACTOR * T1."""
    rng = np.random.default_rng(seed)
    rsns = np.array(sorted(records))
    jobs = []
    for b in buildings:
        T1, rho1 = modal_info(b)
        sa_y = b.gamma / rho1
        sa_T1 = {r: float(np.exp(np.interp(np.log(T1), np.log(records[r]["T"]), np.log(records[r]["Sa"]))))
                 for r in rsns}
        sa_arr = np.array([sa_T1[r] for r in rsns])
        usable = np.array([records[r].get("T_usable", np.inf) >= USABLE_FACTOR * T1 for r in rsns])
        made = 0
        while made < per_building:
            ratio = float(np.exp(rng.uniform(np.log(R_MIN), np.log(R_MAX))))
            scales = ratio * sa_y / sa_arr
            ok = np.flatnonzero((scales <= MAX_SCALE) & (scales >= 0.1) & usable)
            if len(ok) == 0:
                continue  # no record can reach this intensity within the scale limits
            j = int(rng.choice(ok))
            jobs.append((as_dict(b), rsns[j].item(), float(scales[j]), ratio, T1))
            made += 1
    return jobs


_REC = None


def _init(records):
    global _REC
    _REC = records


def _work(job):
    bdict, rsn, scale, ratio, T1 = job
    rec = _REC[rsn]
    out = run_one(Building(**bdict), rec["acc"], rec["dt"], scale)
    sa_T1 = float(np.exp(np.interp(np.log(T1), np.log(rec["T"]), np.log(rec["Sa"]))))
    out.update(rec=rsn, rsn=rec.get("rsn"), comp=rec.get("comp"), event=rec.get("event"),
               ratio=ratio, T1_model=T1, sa_T1_scaled=sa_T1 * scale)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True, help="pickle: {RSN: {acc, dt, T, Sa}}")
    ap.add_argument("--n-buildings", type=int, default=80)
    ap.add_argument("--per-building", type=int, default=150)
    ap.add_argument("--out", default="data/runs")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start-id", type=int, default=0, help="first building id (keep ids unique across datasets)")
    ap.add_argument("--test-events-from", default=None,
                    help="baseline run table (parquet); if given, only records from its held-out test earthquakes are used")
    a = ap.parse_args()

    records = pickle.load(open(a.records, "rb"))
    if a.test_events_from:
        base = pd.read_parquet(a.test_events_from)
        test_events = set(base.event[base.is_test])
        records = {k: r for k, r in records.items() if r.get("event") in test_events}
        print(f"using {len(records)} components from {len({r['event'] for r in records.values()})} test earthquakes")
    buildings = sample_buildings(a.n_buildings, seed=a.seed, start_id=a.start_id)
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame([as_dict(b) for b in buildings]).to_csv(os.path.join(a.out, "buildings.csv"), index=False)
    jobs = plan_jobs(buildings, records, a.per_building, seed=a.seed)
    print(f"{len(jobs)} jobs, {a.workers} workers")

    t0, buf, k = time.time(), [], 0
    with Pool(a.workers, initializer=_init, initargs=(records,)) as pool:
        for i, res in enumerate(pool.imap_unordered(_work, jobs, chunksize=8), 1):
            buf.append(res)
            if len(buf) >= a.chunk or i == len(jobs):
                pd.DataFrame(buf).to_parquet(os.path.join(a.out, f"chunk_{k:04d}.parquet"))
                buf, k = [], k + 1
                el = time.time() - t0
                print(f"{i}/{len(jobs)} done, {el/60:.1f} min elapsed, ~{el/i*(len(jobs)-i)/60:.1f} min left", flush=True)


if __name__ == "__main__":
    main()
