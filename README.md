# Seismic surrogate: data generation

## Steps
1. **Download records** from the PEER NGA-West2 site (https://ngawest2.berkeley.edu, free account).
   Paste each line of `data/rsn_batch1.txt`, `rsn_batch2.txt`, `rsn_batch3.txt` into the RSN search box,
   search with **no scaling** and **no spectrum matching**, and download. Unzip everything into
   `data/raw_records/` and keep each batch's `_SearchResults.csv` (it has the earthquake name for each record,
   needed for event-based splits).
2. **Build the record store** (parses AT2 files, computes spectra at the original sampling rate, makes 50 Hz copies for the CNN):
   `python -m sim.records --at2-dir data/raw_records --out data/records.pkl`
3. **Run simulations** (writes parquet chunks you can read while it runs):
   `python -m sim.run_batch --records data/records.pkl --n-buildings 80 --per-building 150 --out data/runs`

Requires: `pip install openseespy numpy scipy pandas pyarrow`

## What's in here
- `sim/structures.py`: shear building generator (Latin hypercube over stories 3-12, T1, first-story yield drift 0.4-1.5%, post-yield ratio 0-5%) and OpenSeesPy model with a P-Delta spring per story.
- `sim/run.py`: one response history analysis; Newmark average acceleration, convergence fallbacks, collapse = drift > 10% or non-convergence.
- `sim/run_batch.py`: job planning (intensity = Sa(T1)/Sa_yield, log-uniform 0.25-8, scale factor <= 10) and parallel driver.
- `sim/gm.py`: AT2 reader, resampling, 5% pseudo-acceleration spectrum, Sa_avg, D5-95.
- `data/selected_records.csv`: 239 NGA-West2 records (M >= 5.5, Rrup <= 60 km, PGA >= 0.08 g, <= 10 per event) chosen from Kim et al.'s 1,499-record set. `event_proxy` is a placeholder event ID; replace it with the earthquake name from `_SearchResults.csv`.

## Checks done so far
- Spectrum code matches an independent ODE solution exactly, and Kim et al.'s published spectrum within 1-3% up to 1.5 s (they report total rather than pseudo acceleration, which explains the long-period gap).
- Modal periods from OpenSees match target T1 within 1-2%.
- Elastic drifts scale linearly with Sa(T1) and match hand estimates; collapse occurs for buildings with net negative post-yield stiffness.
- Runtime: about 0.05-0.3 s per analysis, so 12,000 runs take about 1-2 CPU-hours.
