"""IM baselines: structure-specific lognormal cloud regressions of peak drift on an IM,
and a logistic regression of collapse on ln IM.

ln(max_drift) = a + b ln(IM) + eps,   beta = std(eps)   (fit on non-collapse runs)
P(collapse | IM) = sigmoid(c + d ln IM)

Usage:
    python -m ml.baselines --runs data/runs --records data/records.pkl --out data/baseline_results.csv
"""
import argparse
import glob
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def sa_at(rec, T):
    return float(np.exp(np.interp(np.log(T), np.log(rec["T"]), np.log(rec["Sa"]))))


def sa_avg(rec, T1, lo=0.2, hi=3.0, n=10):
    Ts = np.logspace(np.log10(lo * T1), np.log10(hi * T1), n)
    return float(np.exp(np.mean([np.log(sa_at(rec, t)) for t in Ts])))


def load(runs_dir, records_path):
    df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(runs_dir, "chunk_*.parquet"))))
    recs = pickle.load(open(records_path, "rb"))
    df["sa_T1"] = [sa_at(recs[r], T) * s for r, T, s in zip(df.rec, df.T1_model, df.scale)]
    df["sa_avg"] = [sa_avg(recs[r], T) * s for r, T, s in zip(df.rec, df.T1_model, df.scale)]
    df["pulse"] = [recs[r]["pulse"] for r in df.rec]
    df["M"] = [recs[r]["M"] for r in df.rec]
    df["Rrup"] = [recs[r]["Rrup"] for r in df.rec]
    return df.reset_index(drop=True)


def event_split(df, frac_test=0.2, seed=0):
    """Assign whole earthquakes to train or test."""
    rng = np.random.default_rng(seed)
    ev = df.event.unique()
    rng.shuffle(ev)
    counts = df.groupby("event").size()
    test, n = set(), 0
    for e in ev:
        if n >= frac_test * len(df):
            break
        test.add(e)
        n += counts[e]
    return df.event.isin(test)


def cloud_beta(df, im, is_test):
    """Fit per building on training events; return per-building train and test beta."""
    out = []
    for bid, g in df.groupby("bid"):
        tr = g[~is_test[g.index] & ~g.collapse]
        te = g[is_test[g.index] & ~g.collapse]
        if len(tr) < 10 or len(te) < 3:
            continue
        x, y = np.log(tr[im]), np.log(tr.max_drift)
        b, a = np.polyfit(x, y, 1)
        res_tr = y - (a + b * x)
        res_te = np.log(te.max_drift) - (a + b * np.log(te[im]))
        out.append(dict(bid=bid, im=im, b=b, beta_train=res_tr.std(ddof=2), beta_test=res_te.std(ddof=1),
                        n_train=len(tr), n_test=len(te), res_test=list(res_te), idx_test=list(te.index)))
    return pd.DataFrame(out)


def collapse_auc(df, im, is_test):
    tr, te = df[~is_test], df[is_test]
    if te.collapse.nunique() < 2:
        return np.nan
    # pooled across buildings, normalized by each building's yield level (ratio-free: use ln IM / Sa_y proxy)
    X = lambda d: np.c_[np.log(d[im]), np.log(d.T1_model), d.n_stories if "n_stories" in d else np.zeros(len(d))]
    clf = LogisticRegression(max_iter=1000).fit(X(tr), tr.collapse)
    return roc_auc_score(te.collapse, clf.predict_proba(X(te))[:, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="data/runs")
    ap.add_argument("--records", default="data/records.pkl")
    ap.add_argument("--out", default="data/baseline_results.csv")
    a = ap.parse_args()
    df = load(a.runs, a.records)
    bld = pd.read_csv(os.path.join(a.runs, "buildings.csv")).set_index("bid")
    df["n_stories"] = bld.loc[df.bid, "n_stories"].values
    is_test = event_split(df)
    print(f"{len(df)} runs, {df.event.nunique()} events; test events {df.event[is_test].nunique()} "
          f"({is_test.mean():.0%} of runs); collapse rate {df.collapse.mean():.1%}")
    rows = []
    for im in ["sa_T1", "sa_avg"]:
        r = cloud_beta(df, im, is_test)
        res = np.concatenate(r.res_test.values)
        rows.append(dict(im=im, buildings=len(r), beta_test_pooled=res.std(), beta_test_median_bldg=r.beta_test.median(),
                         beta_train_median_bldg=r.beta_train.median(), collapse_auc=collapse_auc(df, im, is_test)))
        r.drop(columns=["res_test", "idx_test"]).to_csv(a.out.replace(".csv", f"_{im}_per_building.csv"), index=False)
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print(out.round(3).to_string(index=False))
    df.assign(is_test=is_test).drop(columns=["peak_drift"]).to_parquet(a.out.replace(".csv", "_runs.parquet"))


if __name__ == "__main__":
    main()
