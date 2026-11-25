"""Figures and tables for the report and poster, from saved test-set predictions.

Reads data/arrays.npz, the pred_*_test.npz files written by ml/evaluate.py, and the baseline
run table. Nothing is trained; only the permutation-importance part re-runs the MLP ensemble.

Parts (run all, or pick with --parts):
  table        beta per predictor with 95% bootstrap CIs over test earthquakes, paired
               differences vs the reference model, coverage, AUC, Brier  -> CSV + LaTeX
  building     beta vs number of stories and vs T1
  calibration  interval coverage vs nominal level; 90% coverage by intensity and by story position
  collapse     collapse reliability diagram (predicted vs observed probability) + Brier scores
  residuals    mean residual vs M and Rrup; pulse minus non-pulse residual with bootstrap CI
  importance   permutation importance of spectral periods for the spectrum MLP
  scatter      predicted vs actual max drift

Usage:
    python -m ml.analysis
    python -m ml.analysis --parts table collapse
    python -m ml.analysis --boot 500          # faster bootstrap while iterating on figures
    python -m ml.analysis --dataset newbldg   # unseen buildings (after running ml.new_buildings)

Customize everything in the CONFIG section below (see docs/analysis_guide.md).
"""
import argparse
import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import norm  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from .baselines import cloud_beta  # noqa: E402
from .evaluate import BINS, ensemble_predict, load_ensemble  # noqa: E402
from .train import load_data  # noqa: E402

# =====================================================================================
# CONFIG: edit here
# =====================================================================================

DATA = "data/arrays.npz"
BASELINE = "data/baseline_results_runs.parquet"
FIG_DIR = "figures/analysis"
TAB_DIR = "data/analysis"

# Every predictor that can appear anywhere. Order here = order in tables and legends.
#   kind "cloud": per-building cloud regression on the IM in `src` (sa_T1 or sa_avg)
#   kind "net":   ensemble predictions saved by ml/evaluate.py at path `src`
#   label: plain text for figures; tex: label used in the LaTeX table
#   color/ls/marker: fixed per predictor, so a model looks the same in every figure
PREDICTORS = [
    dict(key="sa_T1", kind="cloud", src="sa_T1", label="Sa(T1) cloud", tex=r"$S_a(T_1)$ cloud",
         color="#52514e", ls="--", marker="s"),
    dict(key="sa_avg", kind="cloud", src="sa_avg", label="Sa_avg cloud", tex=r"$S_{a,\mathrm{avg}}$ cloud",
         color="#8f8e88", ls=":", marker="D"),
    dict(key="mlp_sa_T1", kind="net", src="data/pred_mlp-sa_T1_test.npz", label="MLP, Sa(T1) only",
         tex=r"MLP, $S_a(T_1)$ only", color="#eda100", ls="-.", marker="v"),
    dict(key="mlp_sa_avg", kind="net", src="data/pred_mlp-sa_avg_test.npz", label="MLP, Sa_avg only",
         tex=r"MLP, $S_{a,\mathrm{avg}}$ only", color="#e87ba4", ls="-.", marker="^"),
    dict(key="mlp", kind="net", src="data/pred_mlp_test.npz", label="Spectrum MLP",
         tex="Spectrum MLP", color="#2a78d6", ls="-", marker="o"),
    dict(key="cnn", kind="net", src="data/cnn200/pred_cnn_test.npz", label="Record CNN",
         tex="Record CNN", color="#eb6834", ls="-", marker="P"),
    dict(key="hybrid", kind="net", src="data/hybrid/pred_hybrid_test.npz", label="Hybrid CNN + spectrum",
         tex="Hybrid CNN + spectrum", color="#1baf7a", ls="-", marker="X"),
]

REFERENCE = "mlp"          # paired differences in the table are (predictor - REFERENCE)


def _newbldg_predictors():
    """Same predictors and styling, pointed at the unseen-building predictions from ml/new_buildings.py.
    Per-building clouds cannot predict a new building, so the clouds become pooled clouds."""
    out = []
    for p in PREDICTORS:
        q = dict(p)
        if p["kind"] == "cloud":
            q.update(kind="pooled", src=f"data/newbldg/pred_pooled_{p['src']}_test.npz",
                     label=p["label"].replace("cloud", "pooled cloud"),
                     tex=p["tex"].replace("cloud", "pooled cloud"))
        else:
            q["src"] = os.path.join("data/newbldg", os.path.basename(p["src"]))
        out.append(q)
    return out


# Test sets the script can analyze (--dataset). "main": the 80 training buildings under held-out
# earthquakes. "newbldg": new buildings (never trained on) under the same held-out earthquakes.
DATASETS = dict(
    main=dict(data="data/arrays.npz", predictors=lambda: PREDICTORS, fig_dir="figures/analysis",
              tab_dir="data/analysis", subject="held-out earthquakes"),
    newbldg=dict(data="data/arrays_newbldg.npz", predictors=_newbldg_predictors,
                 fig_dir="figures/analysis_newbldg", tab_dir="data/analysis_newbldg",
                 subject="unseen buildings under held-out earthquakes"),
)
SUBJECT = DATASETS["main"]["subject"]

# Which predictors each figure shows (keys from PREDICTORS). Keep figures to <= 5 lines.
FIGURE_PREDICTORS = dict(
    building=["sa_T1", "sa_avg", "mlp", "cnn", "hybrid"],
    calibration=["sa_T1", "mlp", "cnn", "hybrid"],
    collapse=["sa_T1", "mlp", "cnn", "hybrid"],
    residuals=["sa_T1", "mlp", "cnn", "hybrid"],
    scatter=["sa_T1", "mlp"],
)

# Figure style. NeurIPS text width is 5.5 in; for the poster, raise WIDTH and FONT_SIZE together.
STYLE = dict(
    width=5.5,            # inches, full-width figures
    height=2.3,           # inches, one row of panels
    font_size=8,
    font=["Times New Roman", "Times", "DejaVu Serif"],
    line_width=1.4,
    marker_size=4,
    formats=("pdf", "png"),   # PDF for Overleaf, PNG for the poster / quick viewing
    dpi=300,
    grid_color="#e4e3df",
    text_color="#0b0b0b",
    muted_color="#52514e",
)

N_BOOT = 2000              # bootstrap resamples (whole test earthquakes)
SEED = 0
MIN_N = 20                 # minimum runs in a group before a beta / coverage point is drawn
N_T1_BINS = 6              # T1 groups in the building figure
N_RESID_BINS = 5           # M and Rrup groups in the residual figure
COLLAPSE_BINS = np.linspace(0, 1, 11)
MIN_BIN = 10               # minimum runs in a reliability-diagram bin
COVERAGE_LEVELS = np.linspace(0.1, 0.98, 23)

# Permutation importance (spectrum MLP only)
PERM = dict(
    tag="mlp", models_dir="models",
    window=5,              # adjacent periods shuffled together (neighbors are strongly correlated)
    repeats=3,             # shuffles averaged per window
    n_T1_groups=3,         # buildings split into T1 terciles, one line each
    colors=["#86b6ef", "#2a78d6", "#104281"],   # sequential blue: short -> long T1
)

# =====================================================================================
# Data
# =====================================================================================

P = {p["key"]: p for p in PREDICTORS}


def beta(res):
    res = res[np.isfinite(res)]
    return res.std(ddof=1) if len(res) >= 2 else np.nan


def load():
    raw = np.load(DATA)
    te = np.flatnonzero(raw["split"] == 2)
    runs = pd.DataFrame(dict(
        event=raw["event"][te], bid=raw["bid"][te], rec=raw["rec_key"][te],
        n_stories=np.rint(raw["bldg"][te, 0]).astype(int), T1=np.exp(raw["bldg"][te, 1]),
        ratio=raw["ratio"][te], M=raw["M"][te], Rrup=raw["Rrup"][te], pulse=raw["pulse"][te],
        collapse=raw["c"][te] > 0.5, y=raw["ymax"][te]), index=te)
    story = dict(y=raw["y"][te], mask=raw["mask"][te] > 0)

    preds, base = {}, None
    for p in PREDICTORS:
        if p["kind"] in ("net", "pooled"):
            if not os.path.exists(p["src"]):
                warnings.warn(f"{p['src']} not found; '{p['key']}' left out (run ml.evaluate / ml.new_buildings)")
                continue
            d = np.load(p["src"])
            assert (d["idx"] == te).all(), f"{p['src']} is not aligned with the test runs in {DATA}"
            preds[p["key"]] = dict(mu=d["mu"], sigma=d["sigma"], p=d["p_collapse"],
                                   story_mu=d["story_mu"], story_sigma=d["story_sigma"])
        else:
            base = pd.read_parquet(BASELINE) if base is None else base
            preds[p["key"]] = cloud_predictions(base, p["src"], te, runs)
    return runs, story, preds


def cloud_predictions(base, im, te, runs):
    """Per-building cloud fits (same as ml/baselines.py). sigma = that building's training beta.
    Collapse probability: logistic regression on ln IM, ln T1, n_stories (same as ml/evaluate.py)."""
    r = cloud_beta(base, im, base.is_test)
    res = pd.Series(np.concatenate(r.res_test.values), index=np.concatenate(r.idx_test.values))
    res = res.reindex(te).values
    sigma = runs.bid.map(r.set_index("bid").beta_train).values.astype(float)
    trv = ~base.is_test.values
    X = np.c_[np.log(base[im]), np.log(base.T1_model), base.n_stories]
    clf = LogisticRegression(max_iter=1000).fit(X[trv], base.collapse[trv])
    return dict(mu=runs.y.values - res, sigma=sigma, p=clf.predict_proba(X[te])[:, 1])


def present(keys, preds):
    return [k for k in keys if k in preds]


def common_mask(runs, preds, keys):
    """Non-collapse test runs where every listed predictor has a prediction (paired comparisons)."""
    m = ~runs.collapse.values
    for k in keys:
        m &= np.isfinite(preds[k]["mu"])
    return m


def boot_indices(events, n_boot=None, seed=SEED):
    """Resample whole earthquakes with replacement; returns a list of index arrays."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(events)
    groups = [np.flatnonzero(events == e) for e in uniq]
    return [np.concatenate([groups[i] for i in rng.integers(len(uniq), size=len(uniq))])
            for _ in range(n_boot or N_BOOT)]


# =====================================================================================
# Plot helpers
# =====================================================================================

def apply_style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": STYLE["font"], "mathtext.fontset": "stix",
        "font.size": STYLE["font_size"], "axes.titlesize": STYLE["font_size"],
        "axes.labelsize": STYLE["font_size"], "legend.fontsize": STYLE["font_size"] - 0.5,
        "xtick.labelsize": STYLE["font_size"] - 0.5, "ytick.labelsize": STYLE["font_size"] - 0.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": STYLE["muted_color"], "axes.labelcolor": STYLE["text_color"],
        "xtick.color": STYLE["muted_color"], "ytick.color": STYLE["muted_color"],
        "axes.grid": True, "grid.color": STYLE["grid_color"], "grid.linewidth": 0.6,
        "axes.axisbelow": True, "lines.linewidth": STYLE["line_width"],
        "lines.markersize": STYLE["marker_size"], "legend.frameon": False,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def line_kw(k):
    p = P[k]
    return dict(color=p["color"], ls=p["ls"], marker=p["marker"], label=p["label"],
                markeredgecolor="white", markeredgewidth=0.5)


def legend_below(fig, keys, ncol=None):
    handles = [Line2D([], [], **line_kw(k)) for k in keys]
    fig.legend(handles=handles, loc="lower center", ncol=ncol or len(keys), bbox_to_anchor=(0.5, 0.0),
               handlelength=2.4, columnspacing=1.2)


def save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    for fmt in STYLE["formats"]:
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{fmt}"), dpi=STYLE["dpi"])
    plt.close(fig)
    print(f"  figure  {FIG_DIR}/{name}.{{{','.join(STYLE['formats'])}}}")


def panel_label(ax, s):
    ax.set_title(s, loc="left", fontweight="bold")


# =====================================================================================
# Parts
# =====================================================================================

def part_table(runs, story, preds):
    """beta with bootstrap CIs over test earthquakes, paired differences vs REFERENCE, coverage, AUC, Brier."""
    keys = present([p["key"] for p in PREDICTORS], preds)
    m = common_mask(runs, preds, keys)
    y, ev, ratio = runs.y.values[m], runs.event.values[m], runs.ratio.values[m]
    res = {k: y - preds[k]["mu"][m] for k in keys}
    boots = boot_indices(ev)
    bs = {k: np.array([res[k][i].std(ddof=1) for i in boots]) for k in keys}
    ref = REFERENCE if REFERENCE in keys else None
    c_all = runs.collapse.values

    rows = []
    for k in keys:
        r, sig = res[k], preds[k]["sigma"][m]
        row = dict(key=k, predictor=P[k]["label"], n=len(r), beta=beta(r),
                   beta_lo=np.percentile(bs[k], 2.5), beta_hi=np.percentile(bs[k], 97.5))
        if ref:
            d = bs[k] - bs[ref]
            row.update(d_ref=beta(r) - beta(res[ref]), d_ref_lo=np.percentile(d, 2.5),
                       d_ref_hi=np.percentile(d, 97.5))
        for lo, hi, lab in BINS:
            row[f"beta_{lab}"] = beta(r[(ratio >= lo) & (ratio < hi)])
        ok = np.isfinite(sig)
        row["cover90"] = np.mean(np.abs(r[ok]) <= 1.645 * sig[ok])
        p = preds[k]["p"]
        row["auc"] = roc_auc_score(c_all, p)
        row["brier"] = np.mean((p - c_all) ** 2)
        rows.append(row)
    out = pd.DataFrame(rows)

    os.makedirs(TAB_DIR, exist_ok=True)
    out.to_csv(os.path.join(TAB_DIR, "results_table.csv"), index=False)
    write_latex_table(out, ref, n_events=len(np.unique(ev)), n_runs=m.sum(),
                      path=os.path.join(TAB_DIR, "results_table.tex"))
    pd.set_option("display.width", 200)
    print(out.drop(columns="key").round(3).to_string(index=False))
    print(f"  ({m.sum()} non-collapse test runs from {len(np.unique(ev))} earthquakes; "
          f"{(~runs.collapse.values).sum() - m.sum()} dropped where a cloud fit was unavailable)")
    print(f"  table   {TAB_DIR}/results_table.csv, results_table.tex")


def write_latex_table(df, ref, n_events, n_runs, path):
    f3 = lambda v: f"{v:.3f}"  # noqa: E731
    f2 = lambda v: f"{v:.2f}"  # noqa: E731
    sgn = lambda v: f"{v:+.3f}"  # noqa: E731
    ref_tex = P[ref]["tex"] if ref else ""
    lines = [
        "% Generated by ml/analysis.py -- edit write_latex_table() there, or edit this file by hand.",
        "% Needs \\usepackage{booktabs} in the preamble.",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Dispersion of peak interstory drift on {SUBJECT} "
        f"({n_runs} non-collapse runs, {n_events} earthquakes). Brackets: 95\\% bootstrap intervals "
        "over test earthquakes."
        + (f" $\\Delta\\beta$: paired difference from the {ref_tex}." if ref else "")
        + " Intensity bins use $R = S_a(T_1)/S_{a,y}$. Cov.\\ 90: fraction of runs inside the 90\\% interval.}",
        "\\label{tab:results}",
        "\\small",
        "\\begin{tabular}{l c c " + ("c " if ref else "") + "c c c c c c}",
        "\\toprule",
        "Predictor & $\\beta$ & 95\\% CI & " + ("$\\Delta\\beta$ & " if ref else "")
        + "$R<1$ & $1$--$3$ & $3$--$8$ & Cov.\\ 90 & AUC & Brier \\\\",
        "\\midrule",
    ]
    for _, r in df.iterrows():
        cells = [P[r.key]["tex"], f3(r.beta), f"[{f2(r.beta_lo)}, {f2(r.beta_hi)}]"]
        if ref:
            cells.append("--" if r.key == ref else
                         f"{sgn(r.d_ref)} [{sgn(r.d_ref_lo)}, {sgn(r.d_ref_hi)}]")
        cells += [f3(r["beta_<1"]), f3(r["beta_1-3"]), f3(r["beta_3-8"]),
                  f2(r.cover90), f3(r.auc), f3(r.brier)]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    with open(path, "w") as fh:
        fh.write("\n".join(lines))


def part_building(runs, story, preds):
    """beta vs number of stories and vs T1."""
    keys = present(FIGURE_PREDICTORS["building"], preds)
    m = common_mask(runs, preds, keys)
    ns, T1, y = runs.n_stories.values[m], runs.T1.values[m], runs.y.values[m]
    edges = np.quantile(T1, np.linspace(0, 1, N_T1_BINS + 1))
    tb = np.clip(np.digitize(T1, edges[1:-1]), 0, N_T1_BINS - 1)
    t_mid = np.array([np.median(T1[tb == b]) for b in range(N_T1_BINS)])
    stories = np.arange(ns.min(), ns.max() + 1)

    fig, axes = plt.subplots(1, 2, figsize=(STYLE["width"], STYLE["height"] + 0.35), sharey=True)
    rows = []
    for k in keys:
        r = y - preds[k]["mu"][m]
        bs = [beta(r[ns == s]) if (ns == s).sum() >= MIN_N else np.nan for s in stories]
        bt = [beta(r[tb == b]) if (tb == b).sum() >= MIN_N else np.nan for b in range(N_T1_BINS)]
        axes[0].plot(stories, bs, **line_kw(k))
        axes[1].plot(t_mid, bt, **line_kw(k))
        rows += [dict(predictor=P[k]["label"], group="n_stories", x=s, beta=v) for s, v in zip(stories, bs)]
        rows += [dict(predictor=P[k]["label"], group="T1", x=t, beta=v) for t, v in zip(t_mid, bt)]
    axes[0].set(xlabel="Number of stories", ylabel=r"$\beta$ (held-out earthquakes)")
    axes[0].set_xticks(stories)
    axes[1].set(xlabel=r"$T_1$ (s), median of each sixth of runs")
    panel_label(axes[0], "(a)")
    panel_label(axes[1], "(b)")
    legend_below(fig, keys)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, "beta_by_building")
    pd.DataFrame(rows).to_csv(os.path.join(TAB_DIR, "beta_by_building.csv"), index=False)


def part_calibration(runs, story, preds):
    """(a) empirical vs nominal interval coverage; (b) 90% coverage by intensity; (c) by story position."""
    keys = present(FIGURE_PREDICTORS["calibration"], preds)
    m = common_mask(runs, preds, keys)
    y, ratio = runs.y.values[m], runs.ratio.values[m]
    fig, axes = plt.subplots(1, 3, figsize=(STYLE["width"], STYLE["height"] + 0.35))
    rows = []

    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=STYLE["muted_color"], lw=0.8, ls="-", zorder=0)
    for k in keys:
        z = np.abs(y - preds[k]["mu"][m]) / preds[k]["sigma"][m]
        emp = [np.mean(z <= norm.ppf((1 + lv) / 2)) for lv in COVERAGE_LEVELS]
        ax.plot(COVERAGE_LEVELS, emp, **{**line_kw(k), "marker": None})
        rows += [dict(predictor=P[k]["label"], panel="nominal", x=lv, coverage=e)
                 for lv, e in zip(COVERAGE_LEVELS, emp)]
    ax.set(xlabel="Nominal interval coverage", ylabel="Observed coverage", xlim=(0, 1), ylim=(0, 1))
    panel_label(ax, "(a)")

    ax = axes[1]
    labels = [lab for _, _, lab in BINS]
    off = np.linspace(-0.22, 0.22, len(keys))
    for i, k in enumerate(keys):
        z = np.abs(y - preds[k]["mu"][m]) / preds[k]["sigma"][m]
        cov = [np.mean(z[(ratio >= lo) & (ratio < hi)] <= 1.645) for lo, hi, _ in BINS]
        ax.plot(np.arange(len(BINS)) + off[i], cov, ls="none",
                **{kk: v for kk, v in line_kw(k).items() if kk != "ls"})
        rows += [dict(predictor=P[k]["label"], panel="intensity", x=lab, coverage=c) for lab, c in zip(labels, cov)]
    ax.axhline(0.9, color=STYLE["muted_color"], lw=0.8, zorder=0)
    ax.set_xticks(range(len(BINS)), [f"$R$ {lab}" for lab in labels])
    ax.set(ylabel="90% interval coverage", xlabel=r"Intensity $S_a(T_1)/S_{a,y}$")
    panel_label(ax, "(b)")

    ax = axes[2]
    net_keys = [k for k in keys if P[k]["kind"] == "net"]
    nst = runs.n_stories.values[m]
    pos = (np.arange(story["mask"].shape[1])[None, :] + 0.5) / nst[:, None]   # relative height of each story
    third = np.minimum((pos * 3).astype(int), 2)
    msk = story["mask"][m]
    off = np.linspace(-0.18, 0.18, max(len(net_keys), 1))
    for i, k in enumerate(net_keys):
        z = np.abs(story["y"][m] - preds[k]["story_mu"][m]) / preds[k]["story_sigma"][m]
        cov = [np.mean(z[msk & (third == t)] <= 1.645) for t in range(3)]
        ax.plot(np.arange(3) + off[i], cov, ls="none",
                **{kk: v for kk, v in line_kw(k).items() if kk != "ls"})
        rows += [dict(predictor=P[k]["label"], panel="story", x=t, coverage=c)
                 for t, c in zip(["lower", "middle", "upper"], cov)]
    ax.axhline(0.9, color=STYLE["muted_color"], lw=0.8, zorder=0)
    ax.set_xticks(range(3), ["Lower", "Middle", "Upper"])
    ax.set(xlabel="Story position in building", ylabel="90% coverage, per story")
    panel_label(ax, "(c)")
    lo = min(0.75, *[a.get_ylim()[0] for a in axes[1:]])
    for a in axes[1:]:
        a.set_ylim(lo, 1.0)

    legend_below(fig, keys)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, "calibration")
    pd.DataFrame(rows).to_csv(os.path.join(TAB_DIR, "calibration.csv"), index=False)


def part_collapse(runs, story, preds):
    """Reliability diagram for collapse probability, with run counts per bin below."""
    keys = present(FIGURE_PREDICTORS["collapse"], preds)
    c = runs.collapse.values.astype(float)
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(STYLE["width"] * 0.75, STYLE["height"] * 2), sharex=True,
                                  gridspec_kw=dict(height_ratios=[3, 1.1]))
    ax.plot([0, 1], [0, 1], color=STYLE["muted_color"], lw=0.8, zorder=0)
    centers = (COLLAPSE_BINS[:-1] + COLLAPSE_BINS[1:]) / 2
    rows, handles = [], []
    for k in keys:
        p = preds[k]["p"]
        b = np.clip(np.digitize(p, COLLAPSE_BINS[1:-1]), 0, len(centers) - 1)
        n = np.bincount(b, minlength=len(centers))
        pm = np.array([p[b == i].mean() if n[i] >= MIN_BIN else np.nan for i in range(len(centers))])
        om = np.array([c[b == i].mean() if n[i] >= MIN_BIN else np.nan for i in range(len(centers))])
        brier = np.mean((p - c) ** 2)
        kw = line_kw(k)
        ax.plot(pm, om, **kw)
        axh.step(centers, np.maximum(n, 0.8), where="mid", color=kw["color"], ls=kw["ls"], lw=1.0)
        handles.append(Line2D([], [], **{**kw, "label": f"{P[k]['label']} (Brier {brier:.3f})"}))
        rows += [dict(predictor=P[k]["label"], bin_center=ce, n=ni, mean_pred=a, observed=o, brier=brier)
                 for ce, ni, a, o in zip(centers, n, pm, om)]
    ax.set(ylabel="Observed collapse fraction", xlim=(0, 1), ylim=(0, 1))
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), handlelength=2.4,
               columnspacing=1.0)
    axh.set_yscale("log")
    axh.set(xlabel="Predicted collapse probability", ylabel="Runs")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, "collapse_reliability")
    pd.DataFrame(rows).to_csv(os.path.join(TAB_DIR, "collapse_reliability.csv"), index=False)


def part_residuals(runs, story, preds):
    """Sufficiency checks: residual trend vs M and Rrup; pulse minus non-pulse with bootstrap CI."""
    keys = present(FIGURE_PREDICTORS["residuals"], preds)
    m = common_mask(runs, preds, keys)
    y, M, R = runs.y.values[m], runs.M.values[m], runs.Rrup.values[m]
    pulse, ev = runs.pulse.values[m], runs.event.values[m]
    boots = boot_indices(ev)
    fig, axes = plt.subplots(1, 3, figsize=(STYLE["width"], STYLE["height"] + 0.5),
                             gridspec_kw=dict(width_ratios=[1, 1, 0.9]))
    rows = []
    for ax, x, name, logx in [(axes[0], M, "Magnitude $M$", False), (axes[1], R, r"$R_\mathrm{rup}$ (km)", True)]:
        edges = np.quantile(x, np.linspace(0, 1, N_RESID_BINS + 1))
        b = np.clip(np.digitize(x, edges[1:-1]), 0, N_RESID_BINS - 1)
        xm = np.array([np.median(x[b == i]) for i in range(N_RESID_BINS)])
        for k in keys:
            r = y - preds[k]["mu"][m]
            r = r - r.mean()      # center: the panel is about trends, not overall bias
            mu = np.array([r[b == i].mean() for i in range(N_RESID_BINS)])
            se = np.array([r[b == i].std(ddof=1) / np.sqrt((b == i).sum()) for i in range(N_RESID_BINS)])
            kw = line_kw(k)
            ax.errorbar(xm, mu, yerr=se, capsize=2, elinewidth=0.8, **kw)
            rows += [dict(predictor=P[k]["label"], panel=name, x=a, mean_res=v, se=s) for a, v, s in zip(xm, mu, se)]
        ax.axhline(0, color=STYLE["muted_color"], lw=0.8, zorder=0)
        ax.set(xlabel=name, ylabel="Mean residual, ln drift" if ax is axes[0] else None)
        if logx:
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_xticks([t for t in (2, 5, 10, 20, 50) if x.min() <= t <= x.max()])
    panel_label(axes[0], "(a)")
    panel_label(axes[1], "(b)")

    ax = axes[2]
    for i, k in enumerate(keys[::-1]):
        r = y - preds[k]["mu"][m]
        d = r[pulse].mean() - r[~pulse].mean()
        bd = np.array([r[j][pulse[j]].mean() - r[j][~pulse[j]].mean() if pulse[j].any() else np.nan
                       for j in boots])
        lo, hi = np.nanpercentile(bd, [2.5, 97.5])
        kw = line_kw(k)
        ax.errorbar(d, i, xerr=[[d - lo], [hi - d]], capsize=2, elinewidth=0.8, color=kw["color"],
                    marker=kw["marker"], markeredgecolor="white", markeredgewidth=0.5)
        rows.append(dict(predictor=P[k]["label"], panel="pulse", x=np.nan, mean_res=d, ci_lo=lo, ci_hi=hi))
    ax.axvline(0, color=STYLE["muted_color"], lw=0.8, zorder=0)
    ax.set_yticks(range(len(keys)), [P[k]["label"] for k in keys[::-1]])
    ax.grid(axis="y", visible=False)
    n_rec = len(set(runs.rec.values[m][pulse]))
    n_ev = len(set(ev[pulse]))
    ax.set(xlabel="Pulse minus non-pulse\nmean residual")
    panel_label(ax, f"(c)  {n_rec} pulse records, {n_ev} EQs")
    legend_below(fig, keys)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, "residuals")
    pd.DataFrame(rows).to_csv(os.path.join(TAB_DIR, "residuals.csv"), index=False)


def part_importance(runs, story, preds):
    """Permutation importance of the spectrum MLP: shuffle a window of adjacent periods across test runs
    and measure the increase in beta, separately for short-, mid-, and long-period buildings."""
    members = load_ensemble(PERM["tag"], PERM["models_dir"])
    if not members:
        print(f"  no {PERM['tag']} models in {PERM['models_dir']}; skipping importance")
        return
    data, _ = load_data(DATA, "spectrum", stats=members[0][1])   # normalize exactly as in training
    periods = np.load(DATA)["periods"]
    n_p = len(periods)
    te = runs.index.values
    X = data["x_tab"][te].copy()
    y, nc, T1 = runs.y.values, ~runs.collapse.values, runs.T1.values
    rng = np.random.default_rng(SEED)

    def mu_of(Xp):
        return ensemble_predict(members, {"x_tab": Xp}, np.arange(len(Xp)), "mlp")["mu"]

    edges = np.quantile(T1[nc], np.linspace(0, 1, PERM["n_T1_groups"] + 1))
    grp = np.clip(np.digitize(T1, edges[1:-1]), 0, PERM["n_T1_groups"] - 1)
    groups = [nc & (grp == g) for g in range(PERM["n_T1_groups"])]
    r0 = y - mu_of(X)
    b0 = [beta(r0[g]) for g in groups]
    b0_all = beta(r0[nc])
    print(f"  unpermuted {PERM['tag']} ensemble beta = {b0_all:.3f}")

    def delta(cols):
        d_g, d_all = np.zeros(len(groups)), 0.0
        for _ in range(PERM["repeats"]):
            Xp = X.copy()
            Xp[:, cols] = X[rng.permutation(len(X))][:, cols]
            r = y - mu_of(Xp)
            d_g += np.array([beta(r[g]) for g in groups]) - b0
            d_all += beta(r[nc]) - b0_all
        return d_g / PERM["repeats"], d_all / PERM["repeats"]

    half = PERM["window"] // 2
    rows = []
    curves = np.zeros((len(groups), n_p))
    for j in range(n_p):
        cols = list(range(max(0, j - half), min(n_p, j + half + 1)))
        d_g, d_all = delta(cols)
        curves[:, j] = d_g
        rows.append(dict(feature=f"Sa({periods[j]:.3f} s)", period=periods[j], d_beta_all=d_all,
                         **{f"d_beta_T1group{g}": d_g[g] for g in range(len(groups))}))
    # whole-feature groups (columns: 0-49 spectrum, 50 duration, 51-54 building)
    blocks = [("Whole spectrum", list(range(n_p))), ("Duration $D_{5-95}$", [n_p]), ("Number of stories", [n_p + 1]),
              (r"$\ln T_1$", [n_p + 2]), (r"Strength ratio $\gamma$", [n_p + 3]),
              (r"Post-yield ratio $\alpha$", [n_p + 4])]
    bar = []
    for name, cols in blocks:
        d_g, d_all = delta(cols)
        bar.append(d_all)
        rows.append(dict(feature=name, period=np.nan, d_beta_all=d_all,
                         **{f"d_beta_T1group{g}": d_g[g] for g in range(len(groups))}))
    pd.DataFrame(rows).to_csv(os.path.join(TAB_DIR, "permutation_importance.csv"), index=False)

    fig, (ax, axb) = plt.subplots(1, 2, figsize=(STYLE["width"], STYLE["height"] + 0.2),
                                  gridspec_kw=dict(width_ratios=[1.6, 1]))
    for g in range(len(groups)):
        t_med = np.median(T1[groups[g]])
        ax.plot(periods / t_med, curves[g], color=PERM["colors"][g % len(PERM["colors"])], marker=None,
                label=f"$T_1$ {edges[g]:.2f}–{edges[g + 1]:.2f} s")
    ax.axvline(1, color=STYLE["muted_color"], lw=0.8, ls="--", zorder=0)
    ax.axvspan(1, 2, color=STYLE["grid_color"], alpha=0.6, lw=0, zorder=0)
    ax.text(1.05, 0.02, "1–2 $T_1$", transform=ax.get_xaxis_transform(), va="bottom",
            color=STYLE["muted_color"], fontsize=STYLE["font_size"] - 1)
    ax.set_xscale("log")
    ax.set(xlabel=r"Period / median $T_1$ of group", ylabel=r"Increase in $\beta$ when shuffled")
    ax.legend(loc="upper left", handlelength=1.8, title="Building group", title_fontsize=STYLE["font_size"] - 0.5)
    panel_label(ax, "(a)")
    names = [n for n, _ in blocks]
    axb.barh(range(len(bar))[::-1], bar, color=P.get(PERM["tag"], {}).get("color", "#2a78d6"), height=0.6)
    axb.set_yticks(range(len(bar))[::-1], names)
    axb.grid(axis="y", visible=False)
    axb.set(xlabel=r"Increase in $\beta$, all buildings")
    panel_label(axb, "(b)")
    fig.tight_layout()
    save(fig, "permutation_importance")


def part_scatter(runs, story, preds):
    """Predicted median vs actual max drift (non-collapse test runs)."""
    keys = present(FIGURE_PREDICTORS["scatter"], preds)
    m = common_mask(runs, preds, keys)
    act = 100 * np.exp(runs.y.values[m])
    fig, axes = plt.subplots(1, len(keys), figsize=(STYLE["width"] * min(len(keys), 3) / 3 + 0.4,
                                                    STYLE["width"] / 3 + 0.4), sharex=True, sharey=True,
                             squeeze=False)
    lim = (np.percentile(act, 0.2) / 1.3, np.percentile(act, 99.8) * 1.3)
    for ax, k in zip(axes[0], keys):
        pred = 100 * np.exp(preds[k]["mu"][m])
        ax.scatter(pred, act, s=3, alpha=0.35, color=P[k]["color"], lw=0, rasterized=True)
        ax.plot(lim, lim, color=STYLE["text_color"], lw=0.8)
        ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Predicted median drift (%)")
        ax.set_aspect("equal")
        ax.set_title(f"{P[k]['label']}\n" + r"$\beta$ = " + f"{beta(np.log(act / pred)):.3f}")
    axes[0, 0].set_ylabel("OpenSees max drift (%)")
    fig.tight_layout()
    save(fig, "pred_vs_actual")


PARTS = dict(table=part_table, building=part_building, calibration=part_calibration, collapse=part_collapse,
             residuals=part_residuals, importance=part_importance, scatter=part_scatter)


def main():
    global N_BOOT, FIG_DIR, TAB_DIR, DATA, PREDICTORS, P, SUBJECT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", nargs="+", choices=list(PARTS), default=list(PARTS))
    ap.add_argument("--dataset", choices=list(DATASETS), default="main")
    ap.add_argument("--boot", type=int, default=N_BOOT, help="bootstrap resamples")
    ap.add_argument("--fig-dir", default=None, help="default depends on --dataset")
    ap.add_argument("--tab-dir", default=None, help="default depends on --dataset")
    a = ap.parse_args()
    ds = DATASETS[a.dataset]
    DATA, SUBJECT = ds["data"], ds["subject"]
    PREDICTORS = ds["predictors"]()
    P = {p["key"]: p for p in PREDICTORS}
    N_BOOT = a.boot
    FIG_DIR = a.fig_dir or ds["fig_dir"]
    TAB_DIR = a.tab_dir or ds["tab_dir"]
    os.makedirs(TAB_DIR, exist_ok=True)
    apply_style()
    runs, story, preds = load()
    print(f"loaded {len(runs)} test runs; predictors: {', '.join(preds)}")
    for name in a.parts:
        print(f"\n[{name}]")
        PARTS[name](runs, story, preds)


if __name__ == "__main__":
    main()
