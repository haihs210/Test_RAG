# Coverage Intelligence Platform - CF-SCD reference implementation

A working, testable implementation of the **CF-SCD (Coverage Fingerprint -
Spatial Change Detection)** algorithm - turning UE Report data (via a
Mentor coverage database) into automatic radio-coverage anomaly detection,
root-cause analysis and a Coverage Health Score.

See `docs/algorithm_analysis.md` (Vietnamese) for the full algorithm
analysis this implementation is based on.

## What's here

```
coverage_intelligence/
  config.py       tunable thresholds (baseline window, detection thresholds, CHS weights, ...)
  synthetic.py     large-scale synthetic UE Report / cell RF config / Alarm generator
  loader_mentor.py  parses a real Mentor POWER/DISTANCE export into the same UE Report shape
  loader_cell_config.py  parses a real cell/site RF+installation export (lat/lon, azimuth, tilt) for exact geometry
  real_data_viz.py  2-panel per-cell figure (binned heatmap + real sample points) for inspecting real-data extraction
  features.py      Step 1-2: Coverage Feature Extraction -> Coverage Fingerprint
  baseline.py       Step 3: rolling baseline (mean/median/MAD) + peer-group fallback
  detection.py       Step 4: rule-based + Spatial Similarity Index + EWMA/CUSUM/STL-lite, ensemble voting
  rca.py               Step 5: neighbor correlation + expert rule library + alarm correlation
  health_score.py        Step 6: Coverage Health Score + hierarchy aggregation
  pipeline.py               orchestration (Steps 1-6) + FeedbackStore (Step 7, human-in-the-loop)
  dashboard.py                self-contained HTML dashboard (Plotly)
scripts/run_demo.py    synthetic data end-to-end: generate, run the pipeline, write alerts.csv + dashboard.html
scripts/run_real_data_demo.py  real Mentor export -> Coverage Fingerprint (steps 1-2 only, see below)
tests/                  pytest: feature/baseline sanity checks + end-to-end scenario detection
```

## Quick start

```bash
pip install -r requirements.txt
python scripts/run_demo.py --n-cells 120 --n-days 35 --samples-per-cell-day 1500 --out out/
python -m pytest tests/ -q
```

This generates a synthetic dataset (~6M UE Report rows for the sizes above),
runs the full CF-SCD pipeline, and writes `out/alerts.csv` and
`out/dashboard.html` (open the latter in a browser).

## The five named scenarios, and how the pipeline catches them

The synthetic generator (`synthetic.py`) injects the algorithm's five
named failure-mode scenarios, and the test suite (`tests/test_pipeline.py`)
asserts each one is both **detected** and **correctly explained**:

| Scenario | Injected as | Caught mainly via |
|---|---|---|
| RRU/Cell Outage | sample volume collapses to ~3%, remaining RSRP very poor | Rule-based (sample-drop) + Ensemble |
| Shadowing (che chan) | one bearing sector loses signal, others untouched, no sector improves | Spatial Similarity Index (SSI) + RCA's "frac_degraded / no gain elsewhere" pattern |
| Tilt / power drift | radius shrinks + RSRP drops together | Rule-based (radius+RSRP) + RCA's signed radius delta |
| Azimuth drift | some sectors improve as others degrade (beam redirected) | SSI + RCA's "frac_improved" / peak-bearing shift |
| Overshoot (new cell) | radius grows well beyond peer-group norm, too little own history | Peer-group baseline fallback + RCA's radius growth signal |

On this synthetic dataset the pipeline detects >80% of injected incident-days
per scenario with 0 false positives on unaffected cells once the baseline has
warmed up (first `baseline_window_days`), and gets the root cause right on
~80%+ of the alerts it raises. These are demo-scale numbers, not a claim
about production accuracy - see "Where a real deployment differs" below.

## Where a real deployment differs from this demo (and about that "large sample data" question)

I don't have direct access to a production Mentor database, RIMS or nFM, so
there is no way for me to pull real data on my own. Two ways to close that
gap, both now wired up:

1. **You provide a real (or real-shaped) sample.** This has already been
   validated on two real network exports:
   - `coverage_intelligence/loader_mentor.py` parses the raw Mentor
     "power/distance" export (tab-separated event log with `POWER` records
     carrying real RSRP - `EC_0` - and UE position, and `DISTANCE` records
     carrying real distance-to-site) into the UE-Report shape
     `features.compute_fingerprints` expects.
   - `coverage_intelligence/loader_cell_config.py` parses a real cell/site
     RF+installation export (Latitude/Longitude, azimuth, mechanical/
     electrical tilt, antenna height/gain, band, operational status - the
     attributes a Data Acquisition Layer typically needs) and joins it onto
     the UE Report table to compute **exact** bearing-from-site instead of
     an estimate.

   With `--cell-config`, the loader also stops throwing away ~70% of the
   real signal-level data the export actually carries: each `POWER` row
   reports up to 12 cells at once (the serving cell in `EC_0`, plus up to 11
   candidate/neighbor cells in `EC_1..EC_11`), and every one of those is a
   real "mức thu" (received signal level) sample of *that* cell at the UE's
   position - not just the serving cell's own reading.
   `loader_mentor.load_mentor_power_measurements` extracts all of them, and
   `loader_cell_config.attach_geometry` computes `distance_m`/`bearing_deg`
   for every row geometrically from real site coordinates (candidate cells
   have no directly-logged `DISTANCE` record to fall back on, so this only
   works for cells present in the config - rows for anything else are
   dropped rather than guessed).

   Run both together with:
   ```bash
   python scripts/run_real_data_demo.py path/to/raw_mentor.txt \
       --cell-config path/to/cell_config.xlsx --out out_real/
   ```
   On the two samples provided (raw Mentor export + a 1654-row cell config
   export, both covering one hour in Ho Chi Minh City), this recovers
   **98,466 power measurements across 1,171 distinct cells** (serving +
   candidate) from what a serving-cell-only reading would see as ~30k
   measurements across ~450 cells; 69,181 of those measurements matched a
   cell with known site coordinates (535 distinct cells), each with an
   exact, geometrically-computed distance and bearing. That's enough
   density to support much finer Ring resolution too - the real-data script
   uses ~50m rings (vs. the pipeline's tuned default in `config.py`, sized
   for the sample density a single day of serving-cell-only UE Report
   normally has) and still gets populated Ring x Direction bins for the
   busier cells.

   Every ring/direction/grid bin also carries a **confidence weight**
   (`features.py`: `count / (count + confidence_half_count)`, default
   half-point at 5 samples) alongside its mean - a bin built from 2 samples
   isn't as trustworthy as one built from 200, and this is now a number you
   can read off, not just an implicit assumption. For each of the
   best-covered cells, `run_real_data_demo.py` writes:
   - `out_real/cell_fingerprints/<cell_id>.html` - a 3-panel figure: the
     binned Ring x Direction heatmap (hover shows each bin's sample count
     and confidence), a **coverage rose** (`real_data_viz.py`,
     `go.Barpolar`) drawing the same data as real angular wedges radiating
     from the site - i.e. actual sector/fan shapes with the vertex at the
     site, matching how antenna coverage actually looks, rather than an
     abstract ring-index x direction-index grid - with each wedge's opacity
     scaled by its confidence so sparsely-sampled directions visibly fade
     instead of looking as solid as well-sampled ones, and a scatter of the
     real measurement points (real coordinates, colored by real RSRP, site
     position and configured azimuth overlaid) for sanity-checking the
     other two panels against what they were actually built from.
   - `out_real/cell_fingerprints/<cell_id>_features.txt` - the full
     Coverage Fingerprint feature report for that cell: Signal Feature
     (mean/median/p10/p90/pct_good/pct_poor), Distance Feature (effective
     radius), and every populated Ring/Direction/Grid bin with its RSRP,
     sample count and confidence - all five feature groups the algorithm
     defines, not just the Signal+Distance scalar table.

   Run without `--cell-config` to fall back to serving-cell-only +
   estimated site position instead.

   One caveat remains, independent of which loader is used: **a single
   export is one snapshot in time.** Baseline/Detection/RCA/CHS (steps 3-6)
   need 7-30+ days of history - a one-hour export only exercises steps 1-2
   (Coverage Fingerprint extraction). To run the full
   pipeline on real data, repeat the same export daily and concatenate the
   parsed UE Report tables before calling
   `CoverageIntelligencePipeline.run()`.

2. **Scale via the synthetic generator.** `synthetic.py` is fully vectorized
   (`np.repeat` expansion, no per-sample Python loop), so it already
   produces multi-million-row datasets in seconds - useful for load testing
   the pipeline (`--n-cells 500 --n-days 30 --samples-per-cell-day 3000` is
   ~45M rows) independent of whether real data is available.

For production, the intended integration path - and how this code is
structured to receive data - looks like:

- **UE Report**: periodic batch extract from the Mentor database (this
  design keeps Mentor as the source of truth - CF-SCD is a layer *on top
  of* Mentor, not a replacement). At full network scale this lands on
  Hadoop/Spark; `features.py`'s groupby/pivot logic is expressed in pandas
  here for readability but maps directly onto Spark's DataFrame API (same
  groupby + pivot operations) if/when raw UE Report no longer fits in
  memory on one machine.
- **Cell RF/installation config** (Cell ID, Site ID, band, PCI, ARFCN,
  Azimuth, tilt, height, tx power, coordinates): normalized file import or
  API pull from a network resource-management system (e.g. RIMS).
- **Alarm**: pulled via API from an alarm-management system (e.g. nFM),
  and - by design - *only* for cells already flagged anomalous, not the
  whole network, which is why `rca.py` only queries alarms for alert rows
  rather than joining the full alarm feed up front.

One design point worth calling out: the raw UE Report volume (potentially
hundreds of millions of rows/day network-wide) is reduced by
`features.compute_fingerprints` to one Coverage Fingerprint row per
(cell, day) *before* baseline/detection/RCA run. So the parts of the
pipeline downstream of feature extraction operate on a table sized
`n_cells x n_days`, not on the raw sample volume - this is what makes daily,
network-wide detection tractable, and it's a property of the algorithm's
design, not something added here.

## Real-data operation (groups A-H)

`config.real_data_config()` turns on everything built after running on real
Mentor logs: cleaning and hotspot capping, time-weighted 3-layer
fingerprints with 50 m rings, detrended SSI plus local drop clusters,
weekday/weekend baselines, 2-of-3-day persistence, 7-cause RCA (with ENM CM
changes), split CHS, drift detection against a 4-week-old reference, and
group F votes (near/far zone RSRP profile for tilt/power, sample-share shift
for a new site taking the area, immediate alert for an overshooting new cell)
and group G RCA fixes (baseline frozen during a long incident, weak diagnoses
re-scored against the 4-week reference, "UNDETERMINED" below score 0.3) and
group H (time-series vote no longer a free vote, same-day alert on >= 2
spatial votes, 14-day per-bin trend vote, cluster-based shadowing/azimuth RCA).

```bash
# Many days of logs for a whole city: per-file cache, cell batches, auto-calibration
python scripts/run_real_multiday.py "logs/*.txt.gz" --cell-config cell.xlsx --out out_md/ \
    --hours 17-21 --batch-size 400 --cm-changes cm.csv --feedback phan_hoi_canh_bao.xlsx
# One log (snapshot): fingerprints + quality dashboard
python scripts/run_real_data_demo.py log.txt.gz --cell-config cell.xlsx --out out_real/
python scripts/build_real_dashboard.py out_real/ --azimuth out_real/azimuth_audit.xlsx
```

Each run writes `phan_hoi_canh_bao.xlsx` for engineers; feed the filled file
back with `--feedback` (confirmed incidents leave the baseline, intended
changes become the new normal). Drift detection needs >= 35 days of data.

## Tuning

All thresholds live in `coverage_intelligence/config.py`
(`CFSCDConfig`) - baseline window (the algorithm's recommended 7-30 days),
rule-based thresholds, SSI/EWMA/CUSUM parameters, ensemble vote count, RCA neighbor
radius, and CHS weights/classification cutoffs. They were calibrated against
the synthetic scenarios here and are meant to be recalibrated against real
Ground Truth, exactly as step 7 (`pipeline.FeedbackStore`) is meant to feed
back into `confirmed_incident_dates` on the next run.
