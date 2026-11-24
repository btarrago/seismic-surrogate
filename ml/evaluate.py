"""Evaluate trained ensembles on the held-out earthquakes and compare with the IM baselines.

Everything is scored on max drift over stories (same quantity as the baselines), on the
same test runs:
  beta      std of ln(actual) - predicted ln median, non-collapse test runs
  cover90   fraction of actual ln drifts inside mu +/- 1.645 sigma (target 0.90)
  auc       collapse ROC AUC
  beta by intensity range, and sufficiency: residual slope vs M and ln Rrup, mean residual pulse vs not

Usage:
    python -m ml.evaluate --models mlp cnn mlp-sa_T1 mlp-sa_avg
    python -m ml.evaluate --models hybrid --models-dir models_hybrid --out data/hybrid/comparison.csv
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

from .models import build
from .train import load_data, sigma_of
from .baselines import cloud_beta

BINS = [(0, 1, "<1"), (1, 3, "1-3"), (3, 8.01, "3-8")]


def load_ensemble(tag, models_dir):
    """tag: 'mlp', 'cnn', 'hybrid', 'mlp-sa_T1', or 'mlp-sa_avg' (file prefix written by train.py)."""
    members = []
    for p in sorted(glob.glob(os.path.join(models_dir, f"{tag}_seed*.pt"))):
        ck = torch.load(p, map_location="cpu", weights_only=False)  # checkpoint also stores normalization stats
        mt = ck["model_type"]
        if mt == "mlp":
            m = build(mt, d_in=ck["state"]["body.0.weight"].shape[1])
        elif mt == "hybrid":
            m = build(mt, d_in=ck["state"]["spec.0.weight"].shape[1])
        else:
            m = build(mt)
        m.load_state_dict(ck["state"])
        m.eval()
        members.append((m, ck["stats"]))
    return members


def ensemble_predict(members, data, idx, model_type, bs=512):
    """Returns mu, sigma for ln max drift (natural units), per-story mu/sigma, and P(collapse)."""
    mus, sig2s, smus, ssig2s, ps = [], [], [], [], []
    for m, st in members:
        out_all = {k: [] for k in ("mu", "ls", "mu_max", "ls_max", "logit")}
        with torch.no_grad():
            for i in range(0, len(idx), bs):
                j = idx[i:i + bs]
                x = torch.from_numpy(data["x_bldg" if model_type == "cnn" else "x_tab"][j])
                rec = None if model_type == "mlp" else torch.from_numpy(data["rec"][j][:, None, :])
                o = m(x, rec)
                for k in out_all:
                    out_all[k].append(o[k])
        o = {k: torch.cat(v) for k, v in out_all.items()}
        mus.append(o["mu_max"].numpy() * st["y_sd"] + st["y_mu"])
        sig2s.append((sigma_of(o["ls_max"]).numpy() * st["y_sd"]) ** 2)
        smus.append(o["mu"].numpy() * st["y_sd"] + st["y_mu"])
        ssig2s.append((sigma_of(o["ls"]).numpy() * st["y_sd"]) ** 2)
        ps.append(torch.sigmoid(o["logit"]).numpy())
    mus, smus = np.array(mus), np.array(smus)
    # total variance = average member variance (data noise) + spread of member means (model uncertainty)
    mu = mus.mean(0)
    sigma = np.sqrt(np.array(sig2s).mean(0) + mus.var(0))
    smu = smus.mean(0)
    ssigma = np.sqrt(np.array(ssig2s).mean(0) + smus.var(0))
    return dict(mu=mu, sigma=sigma, story_mu=smu, story_sigma=ssigma, p_collapse=np.array(ps).mean(0))


def summarize(name, res, y, collapse, ratio, M, R, pulse, sigma=None, p_collapse=None):
    """res: residuals ln(actual) - ln(predicted) on non-collapse runs (aligned with the other arrays)."""
    row = dict(predictor=name, n=len(res), beta=res.std(ddof=1))
    for lo, hi, lab in BINS:
        m = (ratio >= lo) & (ratio < hi)
        row[f"beta_{lab}"] = res[m].std(ddof=1)
    row["cover90"] = np.mean(np.abs(res) <= 1.645 * sigma) if sigma is not None else np.nan
    row["slope_M"] = np.polyfit(M, res, 1)[0]
    row["slope_lnR"] = np.polyfit(np.log(R), res, 1)[0]
    row["pulse_minus_nonpulse"] = res[pulse].mean() - res[~pulse].mean()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["mlp"])
    ap.add_argument("--data", default="data/arrays.npz")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--baseline", default="data/baseline_results_runs.parquet")
    ap.add_argument("--out", default="data/comparison.csv")
    a = ap.parse_args()

    raw = np.load(a.data)
    data, _ = load_data(a.data)
    te = np.flatnonzero(raw["split"] == 2)
    nc = raw["c"][te] == 0
    y = raw["ymax"][te]
    meta = {k: raw[k][te] for k in ("ratio", "M", "Rrup", "pulse")}
    rows = []

    # --- baselines: recompute test residuals with the same per-building cloud fits as ml/baselines.py
    base = pd.read_parquet(a.baseline)
    for im, label in [("sa_T1", "Sa(T1) cloud"), ("sa_avg", "Sa_avg cloud")]:
        r = cloud_beta(base, im, base.is_test)
        res = pd.Series(np.concatenate(r.res_test.values), index=np.concatenate(r.idx_test.values))
        res = res.reindex(te[nc]).values           # align to the same non-collapse test runs
        ok = ~np.isnan(res)
        rows.append(summarize(label, res[ok], None, None, meta["ratio"][nc][ok], meta["M"][nc][ok],
                              meta["Rrup"][nc][ok], meta["pulse"][nc][ok]))
        # collapse AUC: logistic regression on ln IM, ln T1, n_stories, fit on train+val runs
        trv = ~base.is_test.values
        X = np.c_[np.log(base[im]), np.log(base.T1_model), base.n_stories]
        clf = LogisticRegression(max_iter=1000).fit(X[trv], base.collapse[trv])
        rows[-1]["auc"] = roc_auc_score(base.collapse.values[te], clf.predict_proba(X[te])[:, 1])

    # --- networks
    preds = {}
    labels = {"mlp": "Spectrum MLP", "cnn": "Record CNN", "mlp-sa_T1": "MLP on Sa(T1) only",
              "mlp-sa_avg": "MLP on Sa_avg only", "hybrid": "Hybrid CNN + spectrum"}
    for tag in a.models:
        members = load_ensemble(tag, a.models_dir)
        if not members:
            print(f"no trained {tag} models found in {a.models_dir}; skipping")
            continue
        mt = tag if tag in ("cnn", "hybrid") else "mlp"
        feats = tag.split("-", 1)[1] if "-" in tag else "spectrum"
        data, _ = load_data(a.data, feats)
        p = ensemble_predict(members, data, te, mt)
        preds[mt] = p
        res = y[nc] - p["mu"][nc]
        label = labels[tag] + f" (x{len(members)})"
        rows.append(summarize(label, res, y, None, meta["ratio"][nc], meta["M"][nc], meta["Rrup"][nc],
                              meta["pulse"][nc], sigma=p["sigma"][nc]))
        rows[-1]["auc"] = roc_auc_score(raw["c"][te], p["p_collapse"])
        # per-story calibration, on real stories of non-collapse runs
        msk = (raw["mask"][te][nc] > 0)
        z = np.abs(raw["y"][te][nc] - p["story_mu"][nc]) / p["story_sigma"][nc]
        rows[-1]["cover90_story"] = np.mean(z[msk] <= 1.645)
        np.savez(os.path.join(os.path.dirname(a.out), f"pred_{tag}_test.npz"), idx=te, **p)

    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    cols = ["predictor", "beta", "beta_<1", "beta_1-3", "beta_3-8", "cover90", "auc",
            "slope_M", "slope_lnR", "pulse_minus_nonpulse"]
    pd.set_option("display.width", 200)
    print(out[[c for c in cols if c in out]].round(3).to_string(index=False))
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
