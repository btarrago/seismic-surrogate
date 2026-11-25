"""Generalization to unseen buildings: evaluate the already-trained networks on buildings that were
simulated after training, under records from the held-out test earthquakes only.

Neither the buildings nor the earthquakes appear in any network's training or validation data. Nothing
is retrained; the networks are applied with the normalization stored in their checkpoints.

Baselines: a per-building cloud needs runs of that building to fit, so it cannot predict a new one.
The fair baseline is a POOLED cloud, one regression across the 80 training buildings:
    ln drift = c0 + c1 ln IM + c2 ln T1 + c3 ln n + c4 ln gamma + c5 alpha + c6 ln IM ln gamma + c7 ln IM ln T1
fit on non-collapse runs from the training earthquakes, with sigma = its residual std. Collapse uses a
logistic regression on the same terms.

Pipeline:
    python -m sim.run_batch --records data/records.pkl --n-buildings 30 --per-building 80 --seed 1 \\
        --start-id 1000 --test-events-from data/baseline_results_runs.parquet --out data/runs_newbldg
    python -m ml.new_buildings
    python -m ml.analysis --dataset newbldg

Writes data/arrays_newbldg.npz, data/newbldg/pred_<tag>_test.npz, data/newbldg/comparison.csv.
"""
import argparse
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from sim.gm import PERIODS
from .baselines import load as load_runs_with_ims
from .dataset import build_arrays
from .evaluate import ensemble_predict, load_ensemble, summarize
from .train import load_data

DEFAULT_MODELS = ["mlp=models", "mlp-sa_T1=models", "mlp-sa_avg=models", "cnn=models_cnn200",
                  "hybrid=models_hybrid"]
LABELS = {"mlp": "Spectrum MLP", "cnn": "Record CNN", "hybrid": "Hybrid CNN + spectrum",
          "mlp-sa_T1": "MLP on Sa(T1) only", "mlp-sa_avg": "MLP on Sa_avg only",
          "pooled_sa_T1": "Sa(T1) pooled cloud", "pooled_sa_avg": "Sa_avg pooled cloud"}


def pooled_terms(d, im):
    """Regression terms for the pooled cloud; d needs columns im, T1_model, n_stories, gamma, alpha."""
    lim, lt = np.log(d[im].values), np.log(d.T1_model.values)
    lg = np.log(d.gamma.values)
    return np.c_[lim, lt, np.log(d.n_stories.values), lg, d.alpha.values, lim * lg, lim * lt]


def fit_pooled(train, im):
    """OLS on non-collapse training runs for drift, logistic regression for collapse."""
    nc = ~train.collapse.values
    X = pooled_terms(train, im)
    A = np.c_[np.ones(nc.sum()), X[nc]]
    coef, *_ = np.linalg.lstsq(A, np.log(train.max_drift.values[nc]), rcond=None)
    res = np.log(train.max_drift.values[nc]) - A @ coef
    sigma = res.std(ddof=A.shape[1])
    clf = LogisticRegression(max_iter=5000, C=1e4).fit(X, train.collapse.values)
    return dict(coef=coef, sigma=sigma, clf=clf, im=im)


def predict_pooled(model, d):
    X = pooled_terms(d, model["im"])
    mu = np.c_[np.ones(len(X)), X] @ model["coef"]
    n = len(d)
    nan12 = np.full((n, 12), np.nan)
    return dict(mu=mu, sigma=np.full(n, model["sigma"]), p_collapse=model["clf"].predict_proba(X)[:, 1],
                story_mu=nan12, story_sigma=nan12)


def score(name, p, raw, idx):
    """Same metrics as ml/evaluate.py, on runs idx of the arrays in raw."""
    y, c = raw["ymax"][idx], raw["c"][idx]
    nc = c == 0
    res = y[nc] - p["mu"][nc]
    row = summarize(name, res, y, None, raw["ratio"][idx][nc], raw["M"][idx][nc], raw["Rrup"][idx][nc],
                    raw["pulse"][idx][nc], sigma=p["sigma"][nc])
    row["auc"] = roc_auc_score(c, p["p_collapse"]) if 0 < c.sum() < len(c) else np.nan
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="data/runs_newbldg", help="simulation output for the new buildings")
    ap.add_argument("--records", default="data/records.pkl")
    ap.add_argument("--train-runs", default="data/runs", help="original runs (for the pooled baseline)")
    ap.add_argument("--baseline", default="data/baseline_results_runs.parquet")
    ap.add_argument("--arrays", default="data/arrays_newbldg.npz")
    ap.add_argument("--out-dir", default="data/newbldg")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="tag=checkpoint_dir pairs")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    # ---- 1. arrays for the new runs, same layout as data/arrays.npz (every run is a test run)
    recs = pickle.load(open(a.records, "rb"))
    df = load_runs_with_ims(a.runs, a.records)          # adds sa_T1, sa_avg of the scaled record, M, Rrup, pulse
    bld = pd.read_csv(os.path.join(a.runs, "buildings.csv")).set_index("bid")
    arr = build_arrays(df, recs, bld)
    arr["ln_sa_T1"] = np.log(df.sa_T1.values).astype(np.float32)[:, None]
    arr["ln_sa_avg"] = np.log(df.sa_avg.values).astype(np.float32)[:, None]
    meta = dict(event=np.array(df.event.values, dtype=str), bid=df.bid.values.astype(int),
                ratio=df.ratio.values.astype(float), pulse=df.pulse.values.astype(bool),
                M=df.M.values.astype(float), Rrup=df.Rrup.values.astype(float),
                rec_key=np.array(df.rec.values, dtype=str))
    np.savez(a.arrays, split=np.full(len(df), 2, np.int8), periods=PERIODS, **arr, **meta)
    raw = np.load(a.arrays)
    idx = np.arange(len(df))
    print(f"new buildings: {df.bid.nunique()} buildings, {len(df)} runs, {df.event.nunique()} earthquakes, "
          f"collapse {df.collapse.mean():.1%}  -> {a.arrays}")

    # ---- 2. pooled cloud baselines, fit on the 80 training buildings / training earthquakes
    base = pd.read_parquet(a.baseline)
    tb = pd.read_csv(os.path.join(a.train_runs, "buildings.csv")).set_index("bid")
    base["gamma"], base["alpha"] = tb.loc[base.bid, "gamma"].values, tb.loc[base.bid, "alpha"].values
    df["gamma"], df["alpha"] = bld.loc[df.bid, "gamma"].values, bld.loc[df.bid, "alpha"].values
    df["n_stories"] = bld.loc[df.bid, "n_stories"].values
    train = base[~base.is_test]
    rows = []
    for im in ["sa_T1", "sa_avg"]:
        model = fit_pooled(train, im)
        tag = f"pooled_{im}"
        p = predict_pooled(model, df)
        np.savez(os.path.join(a.out_dir, f"pred_{tag}_test.npz"), idx=idx, **p)
        rows.append(score(LABELS[tag], p, raw, idx))
        # reference: the same pooled fit on the ORIGINAL buildings' test runs (seen buildings, unseen EQs)
        te = base[base.is_test]
        pt = predict_pooled(model, te)
        nc = ~te.collapse.values
        print(f"  {LABELS[tag]}: beta on original test runs (seen buildings) = "
              f"{(np.log(te.max_drift.values[nc]) - pt['mu'][nc]).std(ddof=1):.3f}")

    # ---- 3. trained networks, unchanged, normalized with their own training statistics
    for spec in a.models:
        tag, mdir = spec.split("=", 1)
        members = load_ensemble(tag, mdir)
        if not members:
            print(f"  no {tag} models in {mdir}; skipping")
            continue
        mt = tag if tag in ("cnn", "hybrid") else "mlp"
        feats = tag.split("-", 1)[1] if "-" in tag else "spectrum"
        data, _ = load_data(a.arrays, feats, stats=members[0][1])
        p = ensemble_predict(members, data, idx, mt)
        np.savez(os.path.join(a.out_dir, f"pred_{tag}_test.npz"), idx=idx, **p)
        rows.append(score(LABELS[tag] + f" (x{len(members)})", p, raw, idx))

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(a.out_dir, "comparison.csv"), index=False)
    cols = ["predictor", "beta", "beta_<1", "beta_1-3", "beta_3-8", "cover90", "auc",
            "slope_M", "slope_lnR", "pulse_minus_nonpulse"]
    pd.set_option("display.width", 200)
    print("\nUNSEEN BUILDINGS x UNSEEN EARTHQUAKES")
    print(out[cols].round(3).to_string(index=False))
    print(f"\nsaved {a.out_dir}/comparison.csv")


if __name__ == "__main__":
    main()
