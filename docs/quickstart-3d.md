# Quickstart 3D

*How the 3D experiments were set up. The helper scripts used to prepare inputs and observations
are not in the repository; they are available from the author on request.*

## What you need

- Linux or WSL, Docker (Delft3D-FLOW image) and OpenDA 3.4.0 (`openda_bin` in the config).
- Enough cores and memory: every member runs its own Delft3D instance, so the cost grows with the
  number of members and the length of the run.

## 1. Model inputs

One folder (`model_inputs_path`), only read: OpenDA copies it for each member.

| File | What it is | How to get it |
|---|---|---|
| `<runid>.mdf`, grid, bathymetry, meteo files | the model setup for the period | Alplakes' input generator |
| `tri-rst.restart-in` | the warm start at `start_date` | the operational run's restart from Alplakes' storage, available weekly (Sundays): start on a Sunday, or from the Sunday before. The `.mdf` must point to it (`Restid`) |
| `trih-<runid>.nc`, `trim-<runid>.nc` | a history and a map file | a short test run in Docker, only to get the files (OpenDA needs them before the first window). History output must be on in the `.mdf` |
| `stations.json` | station name → grid cell (m, n) | written by hand from the stations' coordinates |

The other `.mdf` edits OpenDA needs are made by the module.

## 2. Observations

A CSV, one row per value to assimilate; every distinct time is an analysis.

| `station` | `time` (UTC) | `depth` (m) | `value` (°C) | `sigma` (optional) |
|---|---|---|---|---|
| `Buoy` | `2025-03-02T06:00` | `1.0` | `7.3` | `0.1` |

- Every station must be in `stations.json`. A station is assimilated when it has rows in the window.
- Assimilate one value a day per series rather than the raw record. Where internal waves move the
  readings, average them first, over a **trailing** window only (data up to the analysis time), so
  the same setup can run operationally.
- The error σ is one value for all (`sigma_obs`) or one per row (`sigma` column). A per-row σ can be
  taken from a model run's variability (`assimilate.py preprocess ... --sigma-history`).

## 3. The run config

```json
{
  "lake": "<lake>",
  "model": "delft3d",
  "engine": "openda",
  "algorithm": "EnKF",
  "n_members": 20,
  "start_date": "YYYY-MM-DDT00:00",
  "end_date": "YYYY-MM-DDT06:00",
  "openda_bin": "/path/to/openda_3.4.0/bin",
  "model_inputs_path": "<inputs folder>",
  "ensemble_base": "<run folder>/members",
  "obs_file": "<observations>.csv",
  "sigma_obs": 0.1,
  "perturbations": {
    "variables": {
      "windu": {"sigma_mps": 1.0, "temporal_correlation_h": 6, "spatial_correlation_m": 20000},
      "windv": {"sigma_mps": 1.0, "temporal_correlation_h": 6, "spatial_correlation_m": 20000}
    }
  },
  "localization": {"horizontal_m": 5000, "vertical_m": 5},
  "openda_restart": {"cycle_max_days": 1},
  "openda_results": "small"
}
```

| Key | What it does |
|---|---|
| `perturbations` | the wind noise: its size, how long it lasts, how far it reaches |
| `localization` | how far a correction reaches sideways and in depth |
| `openda_restart` | one OpenDA run per day, each continuing from the day before |
| `openda_results` | `"small"` keeps the run folder small |
| `surface_output` | optional: the hourly surface field on chosen days (e.g. for satellite checks) |

## 4. Run

```bash
python src/assimilate.py run <config>.json
```

## 5. Results

The run folder holds the summary and skill report, as for Simstrat, and each member's series at
the stations.
