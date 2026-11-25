# Customizing `ml/analysis.py`

The script makes every report/poster figure and table from saved predictions. Nothing retrains,
so you can change a setting and re-run in seconds.

```bash
python -m ml.analysis                              # everything (~15 s)
python -m ml.analysis --parts collapse             # one figure
python -m ml.analysis --parts table --boot 500     # faster bootstrap while experimenting
python -m ml.analysis --fig-dir figures/poster     # write a second set somewhere else
```

Parts: `table`, `building`, `calibration`, `collapse`, `residuals`, `importance`, `scatter`.

**Two test sets** (`--dataset`):

| `--dataset` | Test runs | Cloud baseline | Outputs |
|---|---|---|---|
| `main` (default) | the 80 training buildings under the 12 held-out earthquakes | per-building cloud | `figures/analysis/`, `data/analysis/` |
| `newbldg` | 30 buildings simulated after training, under the same 12 earthquakes | pooled cloud (one regression across buildings) | `figures/analysis_newbldg/`, `data/analysis_newbldg/` |

`newbldg` needs its predictions first:

```bash
python -m sim.run_batch --records data/records.pkl --n-buildings 30 --per-building 80 --seed 1 \
    --start-id 1000 --test-events-from data/baseline_results_runs.parquet --out data/runs_newbldg --workers 2
python -m ml.new_buildings
python -m ml.analysis --dataset newbldg
```

The simulation takes about 15-40 min. Use `--workers 2` (more workers crashed on this Mac) and run it under
`caffeinate -i` so sleep doesn't interrupt runs. Runs interrupted by sleep show `status == "timeout"`
and should be re-run. `ml.new_buildings` itself takes about a minute and needs no retraining. Styling
and `FIGURE_PREDICTORS` are shared; `_newbldg_predictors()` in the CONFIG section only changes file paths
and renames "cloud" to "pooled cloud".

Outputs:

| Part | Figure (`figures/analysis/`) | Data (`data/analysis/`) |
|---|---|---|
| table | none | `results_table.csv`, `results_table.tex` |
| building | `beta_by_building` | `beta_by_building.csv` |
| calibration | `calibration` | `calibration.csv` |
| collapse | `collapse_reliability` | `collapse_reliability.csv` |
| residuals | `residuals` | `residuals.csv` |
| importance | `permutation_importance` | `permutation_importance.csv` |
| scatter | `pred_vs_actual` | none |

Each figure is saved as PDF (for Overleaf) and PNG (for the poster). Every plotted number is also
in the matching CSV, which is handy for quoting values in the text.

Almost everything you'd want to change is in the **CONFIG** block at the top of the file.

---

## 1. Which models appear, and what they're called

`PREDICTORS` is the master list. Each entry looks like this:

```python
dict(key="mlp", kind="net", src="data/pred_mlp_test.npz", label="Spectrum MLP",
     tex="Spectrum MLP", color="#2a78d6", ls="-", marker="o"),
```

| Field | Meaning |
|---|---|
| `key` | short internal name, used in `FIGURE_PREDICTORS` and `REFERENCE` |
| `kind` | `"cloud"` for an IM baseline (`src` is `sa_T1` or `sa_avg`), `"net"` for a trained ensemble |
| `src` | for `"net"`: the `pred_*_test.npz` written by `ml.evaluate` |
| `label` | name in figure legends |
| `tex` | name in the LaTeX table (use `$...$` for math) |
| `color`, `ls`, `marker` | the model's look in **every** figure |

- **Rename a model:** change `label` (figures) and/or `tex` (table).
- **Remove a model everywhere:** delete or comment out its entry.
- **Use a different run** (e.g. the 80-epoch CNN instead of 200): point `src` at it,
  e.g. `src="data/pred_cnn_test.npz"`.
- **Add a new model** (e.g. after a robustness split): run
  `python -m ml.evaluate --models <tag> --models-dir <dir> --out data/<name>/comparison.csv`, then add
  an entry with `src="data/<name>/pred_<tag>_test.npz"` and a new `key`.
- **Table order** follows the order of this list.

`REFERENCE = "mlp"` sets which model the table's paired differences are measured against.
Change it to `"sa_T1"` to show every model's improvement over the baseline instead.

## 2. Which models each figure shows

```python
FIGURE_PREDICTORS = dict(
    building=["sa_T1", "sa_avg", "mlp", "cnn", "hybrid"],
    calibration=["sa_T1", "mlp", "cnn", "hybrid"],
    ...
    scatter=["sa_T1", "mlp"],
)
```

Edit the key lists. The order is the legend order. Keep it to about 5 per figure; beyond that the
lines get hard to tell apart. `scatter` makes one panel per key, so `["sa_T1", "mlp", "hybrid"]`
gives three panels.

## 3. Colors, line styles, markers

Colors live on each `PREDICTORS` entry, so a model looks the same in every figure. The defaults are
deliberate:

- **Gray, dashed/dotted** for the IM baselines: they're the reference, so they recede.
- **Blue / orange / green** for MLP / CNN / hybrid: the first three slots of a palette tested to
  stay distinguishable for common color-vision deficiencies.
- **Yellow / pink** for the IM-only MLP controls (table only by default).

If you change colors, keep the line style + marker differences too. They're what make the figure
readable in grayscale print and for colorblind readers. Matplotlib line styles: `"-"`, `"--"`,
`":"`, `"-."`. Markers: `"o" "s" "D" "^" "v" "P" "X"`.

`PERM["colors"]` is a light-to-dark blue ramp for the three building groups in the importance
plot. It's ordered (short to long T1), so keep it one hue, light to dark.

## 4. Size and fonts (report vs. poster)

```python
STYLE = dict(width=5.5, height=2.3, font_size=8, font=["Times New Roman", ...], ...)
```

- **Report (NeurIPS):** text width is 5.5 in; leave `width=5.5` and include figures in LaTeX with
  `\includegraphics[width=\textwidth]{...}`, so fonts stay at the size set here (8 pt matches
  `\small` captions).
- **Poster:** make a separate set rather than scaling the report PDFs. For a 20 x 30 in poster,
  try `width=9`, `height=3.6`, `font_size=16`, `line_width=2.5`, `marker_size=7`, then
  `python -m ml.analysis --fig-dir figures/poster`. Change `width` and `font_size` together;
  changing only `width` makes the text tiny.
- **Formats:** `formats=("pdf", "png")`; add `"svg"` if your poster tool prefers it.
- **Font:** the first installed font in `font` is used. Use `["Helvetica", "Arial", "DejaVu Sans"]`
  and `"font.family": "sans-serif"` in `apply_style()` for a sans-serif poster look.

`apply_style()` holds the remaining global matplotlib settings (grid color, spines, tick colors).

## 5. Binning and statistical settings

| Setting | Default | Effect |
|---|---|---|
| `N_BOOT` | 2000 | bootstrap resamples (also `--boot`). 500 is fine while iterating; use 2000+ for the final numbers |
| `SEED` | 0 | bootstrap and permutation randomness; change it to check that CIs are stable |
| `MIN_N` | 20 | a group with fewer runs is left blank instead of plotting a noisy point |
| `N_T1_BINS` | 6 | T1 groups in `beta_by_building` (b); each holds an equal number of runs |
| `N_RESID_BINS` | 5 | M and Rrup groups in `residuals` |
| `COLLAPSE_BINS` | 10 equal bins | reliability-diagram bins; `np.linspace(0, 1, 6)` gives 5 coarser, less noisy bins |
| `MIN_BIN` | 10 | reliability bins with fewer runs are skipped |
| `COVERAGE_LEVELS` | 0.1 to 0.98 | nominal levels in `calibration` (a) |
| `BINS` (in `ml/evaluate.py`) | R < 1, 1-3, 3-8 | intensity bins used by the table and `calibration` (b) |

Permutation importance (`PERM`):

| Setting | Default | Effect |
|---|---|---|
| `tag`, `models_dir` | `"mlp"`, `"models"` | which MLP ensemble to explain |
| `window` | 5 | adjacent periods shuffled together. Neighboring Sa values are highly correlated, so shuffling one alone understates importance. Larger is smoother but blurrier |
| `repeats` | 3 | shuffles averaged per window; raise to 5-10 for a smoother final curve (slower) |
| `n_T1_groups` | 3 | building groups (one line each) |

## 6. Axis labels, titles, panel letters

Each figure is one function, `part_<name>()`. Labels are set with `ax.set(xlabel=..., ylabel=...)`
and panel letters with `panel_label(ax, "(a)")`. Search the function for the text you want to
change. Matplotlib math works in labels: `r"$S_a(T_1)$"`, `r"$\beta$"`.

To drop a panel, the simplest route is to keep the function and change
`plt.subplots(1, 3, ...)` to fewer panels, deleting the matching block. Or crop in LaTeX with
`\includegraphics[trim=...,clip]`.

## 7. The LaTeX table

`results_table.tex` is a complete `table` environment. In Overleaf:

```latex
\usepackage{booktabs}          % preamble
...
\input{results_table.tex}      % upload the file, or paste its contents
```

It has 10 columns, which may be too wide for 5.5 in. Options:

- Wrap the tabular in `\resizebox{\textwidth}{!}{ ... }` (needs `\usepackage{graphicx}`).
- Drop columns: edit `write_latex_table()` in `ml/analysis.py`. The header line and the `cells`
  list must change together, and so must the `{l c c ...}` column spec. The bin columns and Brier
  are the easiest to move to an appendix table.
- Change the caption or label (`tab:results`) at the top of `write_latex_table()`.

Number formatting: `f3` = 3 decimals, `f2` = 2 decimals, `sgn` = signed 3 decimals.

## 8. Adding a new figure

1. Write `def part_myfigure(runs, story, preds):` following an existing one. `runs` is a DataFrame of
   the 2,449 test runs (event, bid, n_stories, T1, ratio, M, Rrup, pulse, collapse, y = ln max drift);
   `preds[key]` has `mu`, `sigma`, `p` (collapse probability), and for networks `story_mu`/`story_sigma`.
2. Use `common_mask(runs, preds, keys)` to select non-collapse runs that every model has a prediction for.
3. Use `line_kw(key)` for consistent styling and `save(fig, "myfigure")` to write PDF + PNG.
4. Register it in `PARTS` at the bottom: `PARTS = dict(..., myfigure=part_myfigure)`.

## 9. Reading the current results (as of Nov 24)

- **Table:** hybrid minus MLP = -0.004 [-0.007, +0.001], not significant; CNN minus MLP = +0.014
  [+0.006, +0.024], significant.
- **beta_by_building:** every model's beta grows with height/T1; the networks' advantage over the cloud
  is fairly steady across heights. Sa_avg beats Sa(T1) only for the tallest buildings.
- **calibration (b):** the Sa(T1) cloud's constant beta undercovers at high intensity (0.79 at R 3-8);
  the networks stay near 0.85-0.93 because their sigma varies by run. The MLP's under-coverage is
  concentrated at R 1-3 (0.85).
- **collapse_reliability:** all networks track the diagonal with about half the cloud's Brier score.
- **permutation_importance:** the MLP relies most on periods near 1-1.5 T1 (period lengthening),
  plus a secondary band at 0.2-0.5 T1 for the tallest buildings (higher modes). Duration adds almost nothing.
- **residuals (c):** 14 pulse records from 4 earthquakes; every CI crosses zero, so it's suggestive at most.
