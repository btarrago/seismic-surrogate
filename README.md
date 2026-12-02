# Learning Intensity Measures: Probabilistic Deep Surrogates for Seismic Demand Prediction

This project was created for CS 230 at Stanford University in Autumn 2026.

In structural engineering, the performance-based earthquake engineering framework links seismic hazard to structural response (characterized by an engineering demand parameter (EDP) such as drift) through a scalar intensity measure (IM). Current IMs, such as spectral acceleration at the fundamental period, often have high dispersion and perform poorly, forcing engineers to run many costly nonlinear analyses. We ask: can a neural network that sees the full response spectrum or the raw earthquake record predict drift with a lower dispersion than Sa(T1)?

## Key Results

Dispersion β of ln peak interstory drift (non-collapse runs; lower is better). "Held-out earthquakes" are 12 earthquakes never seen in training, applied to the 80 training buildings. "Unseen buildings" are 30 new buildings simulated after training, under the same 12 earthquakes.

| Predictor | β, held-out earthquakes | β, unseen buildings |
|---|---|---|
| Sa(T1) cloud (per-building; pooled for unseen buildings) | 0.360 | 0.352 |
| MLP, Sa(T1) + building parameters only | 0.355 | 0.341 |
| **Spectrum MLP** | **0.264** | **0.263** |
| Record CNN (200 epochs) | 0.279 | 0.283 |
| Hybrid CNN + spectrum | 0.261 | 0.258 |

- The spectrum MLP lowers β by about 27% relative to Sa(T1). Since the number of analyses needed for a given precision scales with β², this means about 45% fewer analyses.
- An MLP given only Sa(T1) matches the cloud baseline, so the gain comes from spectral information, not from network flexibility.
- The raw record adds little: the CNN is worse than the spectrum MLP, and the hybrid only matches it.
- The networks generalize to buildings they never saw, with no loss in β, and their 90% prediction intervals cover 87-92% of runs.

All results are in `tables/results_tables.tex`, `data/analysis/` and `figures/analysis/` (unseen buildings: `data/analysis_newbldg/`, `figures/analysis_newbldg/`).

## Requirements
- Python 3.10
- Packages: openseespy, `numpy<2`, scipy, pandas, pyarrow, scikit-learn, matplotlib, torch 2.2.2
- Sufficient CPU processing power; training is designed to run locally on CPU (no GPU needed)
   - Developed on an M4 Pro Mac in an x86_64 conda environment under Rosetta, because torch 2.2.2 is the last release for Intel Macs. On Apple Silicon, use the same setup or a native environment with a newer torch; on newer torch, keep the explicit `weights_only=False` in `torch.load`.
   - Simulation took ~15 minutes, each MLP about ~15 s, and several hours for the 5-seed CNN or hybrid ensemble

## Data
- **Records are obtained from the PEER NGA-West2 site** which can be accessed at https://ngawest2.berkeley.edu by signing up for a free account. Records can be obtained by pasting the contents of `data/rsn_batch1.txt`, `data/rsn_batch2_final.txt` and `data/rsn_batch3_final.txt` (comma-separated record sequence numbers) into the RSN search box, searching with **no scaling** and **no spectrum matching**, and downloading. Unzip everything into `data/raw_records/` and keep each batch's `_SearchResults.csv` (it has the earthquake name for each record, needed for event-based splits).
- The 197 records actually used (394 horizontal components from 71 earthquakes) are listed in `data/record_metadata.csv`. The batch files list 203 RSNs; PEER returned no record for 6 of them (29, 267, 361, 829, 1178, 3549), so they do not appear in the search results and are left out automatically.
- The search results for the three batches are already in `data/search_results/`, and `data/record_metadata.csv` is already built, so step 1 of the pipeline below can be skipped.
- The raw records are **not included in this repo** because their license does not allow for redistribution.
- Note: downloads are capped at a **maximum of 200 records every two weeks**.

## Pipeline

Run from the repository root. Everything except the record download is scripted. Generated outputs (`data/runs*/`, `data/records.pkl`, `data/*.npz`, `data/*.parquet`, `models*/`) are git-ignored.

```bash
# 1. Record metadata and record store (spectra at the original sampling rate, 50 Hz copies for the CNN)
python -m sim.metadata data/search_results/*.csv --out data/record_metadata.csv
python -m sim.records --at2-dir data/raw_records --meta data/record_metadata.csv --out data/records.pkl

# 2. Simulation: 80 buildings x 150 record-intensity pairs = 12,000 OpenSees analyses (~15 min)
python -m sim.run_batch --records data/records.pkl --n-buildings 80 --per-building 150 --out data/runs

# 3. Cloud baselines (also defines the 12 test earthquakes) and network input arrays
python -m ml.baselines --runs data/runs --records data/records.pkl --out data/baseline_results.csv
python -m ml.dataset

# 4. Training (5-seed ensembles)
python -m ml.train --model mlp --seeds 5
python -m ml.train --model mlp --features sa_T1 --seeds 5
python -m ml.train --model mlp --features sa_avg --seeds 5
python -m ml.train --model cnn --seeds 5 --epochs 80 --patience 12
python -m ml.train --model cnn --seeds 5 --epochs 200 --patience 25 --out models_cnn200
python -m ml.train --model hybrid --seeds 5 --epochs 200 --patience 25 --out models_hybrid

# 5. Evaluation on the held-out earthquakes
python -m ml.evaluate --models mlp mlp-sa_T1 mlp-sa_avg cnn
python -m ml.evaluate --models cnn --models-dir models_cnn200 --out data/cnn200/comparison.csv
python -m ml.evaluate --models hybrid --models-dir models_hybrid --out data/hybrid/comparison.csv

# 6. Unseen buildings: simulate 30 new buildings under the test earthquakes, apply the trained networks
python -m sim.run_batch --records data/records.pkl --n-buildings 30 --per-building 80 --seed 1 \
    --start-id 1000 --test-events-from data/baseline_results_runs.parquet --out data/runs_newbldg --workers 2
python -m ml.new_buildings

# 7. Figures and tables
python -m ml.analysis
python -m ml.analysis --dataset newbldg
```

For long runs, use `python -u` with `nohup ... > file.log 2>&1 &` to see progress in the log, and `caffeinate -i` on macOS so sleep does not interrupt them. To customize figures and tables, see `docs/analysis_guide.md`.

## Repository Layout
```
sim/gm.py               AT2 reader, resampling, 5% pseudo-acceleration spectrum (Nigam-Jennings), Sa_avg, D5-95
sim/structures.py       shear building generator (Latin hypercube) + OpenSeesPy model (Steel01 + P-Delta spring per story)
sim/run.py              one nonlinear response history (Newmark average acceleration, convergence fallbacks;
                        collapse = drift > 10% or non-convergence)
sim/run_batch.py        job planning + multiprocessing driver -> data/runs/chunk_*.parquet
sim/metadata.py         parses PEER _SearchResults.csv files -> data/record_metadata.csv
sim/records.py          builds data/records.pkl from AT2 files
ml/baselines.py         per-building cloud regressions on Sa(T1), Sa_avg + collapse logistic regression;
                        defines the event-based test split
ml/dataset.py           builds data/arrays.npz (inputs, per-story targets, masks, train/val/test split)
ml/models.py            SpectrumMLP, RecordCNN and HybridNet with shared probabilistic heads
ml/train.py             masked lognormal NLL + collapse BCE, warm-up, early stopping, seeded ensembles
ml/evaluate.py          ensemble prediction and comparison table
ml/new_buildings.py     pooled cloud baseline + trained networks on unseen buildings
ml/analysis.py          report/poster figures and tables (bootstrap CIs, calibration, collapse reliability,
                        residual trends, permutation importance)
docs/analysis_guide.md  how to customize the analysis figures and tables
figures/                generated figures (PDF + PNG)
tables/                 LaTeX results tables used in the report
```

## Design Choices
- **Split by earthquake, not by record.** Records from the same earthquake are correlated, so a random split would leak information. Train / validation / test = 46 / 11 / 12 earthquakes (7,964 / 1,587 / 2,449 runs).
- **Spectra are computed at each record's original sampling rate.** Downsampling to 50 Hz first under-reads short-period spectral values by 10-20%.
- **Scaling shifts the spectrum, it is not recomputed.** For a record scaled by a factor s, ln Sa = ln Sa(original) + ln s.
- **Normalization travels with the model.** Each checkpoint stores the training-set statistics, so the networks can be applied to new data (e.g. the unseen buildings) without retraining.
- **Probabilistic output.** Every network predicts a lognormal median and dispersion per story and for the maximum drift, plus a collapse probability, matching the PBEE assumption.

## Validation
- Spectrum code matches an independent ODE solution exactly, and Kim et al.'s published spectrum within 1-3% up to 1.5 s (they report total rather than pseudo acceleration, which explains the long-period gap).
- Modal periods from OpenSees match target T1 within 1-2%.
- Elastic drifts scale linearly with Sa(T1) and match hand estimates; collapse occurs for buildings with net negative post-yield stiffness.

## References
- Kim, T., Kwon, O.-S., & Song, J. (2019). Response prediction of nonlinear hysteretic systems by deep neural networks. *Neural Networks*, 111, 1-10. (Source of the record selection.)
- Kim, T., Song, J., & Kwon, O.-S. (2020). Probabilistic evaluation of seismic responses using deep learning method. *Structural Safety*, 84, 101913.
- Ancheta, T. D., et al. (2014). NGA-West2 database. *Earthquake Spectra*, 30(3), 989-1005.
- McKenna, F., et al. (2010). OpenSees: Open System for Earthquake Engineering Simulation.
