"""Observations: the series a run assimilates, and how a raw record becomes that series.

Loading (used by the engines): a (time, depth, value) CSV binned to the hour, and the
assimilation windows its observation times define. An optional `station` column places each
reading at a station of a 3D model; a 1D model's observations have none. An optional `sigma`
column gives each observation its own error (Delft3D only so far; the others refuse it).

Preprocessing (used by the host before a run), each step a pure DataFrame transform that selects
or averages rows and never invents one:

    raw sub-daily (time, depth, value)
      1. filter_seiche   causal trailing mean over one seiche period below THERMO_DEPTH_MIN
      2. select_depths   (optional) the depths nearest a target grid
      3. thin_daily      one profile per day, at a fixed hour or the first in a window
      4. add_sigma       (optional) an error per value from the measured record's variability

`preprocess` chains them from one config block; with `since` it reprocesses only the tail of a
growing record, with enough look-back to match a full reprocess. `preprocess_stations` runs it per
station of a multi-station record.

    {"filter":   {"w_seiche_h": 27.3, "thermo_depth_min": 4.0},
     "schedule": {"hour": 6, "max_offset_h": 1.5},          # or {"hour_window": [0, 6]}
     "depths":   [0.5, 1, 3, ...], "depth_tolerance_m": 0.5,
     "sigma":    {"window_h": 27.3, "floor": 0.1}}
"""
import logging

import numpy as np
import pandas as pd

from .report import display_path

logger = logging.getLogger(__name__)


STATION = "station"
SIGMA   = "sigma"           # optional: the observation's own error (degC)


def has_stations(obs):
    return STATION in obs.columns


def station_column(station, depth):
    """A spatial model's output column: '<station>@<depth>'."""
    return f"{station}@{depth:g}"


def station_columns(columns, station):
    """(column indices, depths) of `station` in a spatial model's output columns, by depth."""
    found = sorted((float(c.rsplit("@", 1)[1]), i) for i, c in enumerate(columns)
                   if c.rsplit("@", 1)[0] == station)
    return [i for _, i in found], np.array([d for d, _ in found])


def has_sigma(obs):
    """Whether the observations carry their own error (a SIGMA column, Delft3D only so far)."""
    return SIGMA in obs.columns


def refuse_sigma(obs, path):
    if has_sigma(obs):
        raise ValueError(f"{path}: a '{SIGMA}' column (an error per observation) is supported for "
                         f"Delft3D only; remove it, the run takes sigma_obs")


def bin_hourly(obs):
    """One mean value per ([station,] depth, hour), the hour centred on its label: [HH-30min, HH+30min).
    A SIGMA column is averaged the same way."""
    obs = obs.copy()
    # ISO8601: the CSVs mix whole and fractional seconds, which a format inferred from row 0 rejects.
    obs["time"] = pd.to_datetime(obs["time"], utc=True, format="ISO8601")
    obs["time"] = (obs["time"] + pd.Timedelta(minutes=30)).dt.floor("1h")
    keys = ([STATION] if has_stations(obs) else []) + ["depth", "time"]
    return obs.groupby(keys)[["value"] + ([SIGMA] if has_sigma(obs) else [])].mean().reset_index()


def load_obs(obs_path):
    obs = pd.read_csv(obs_path, dtype={STATION: str})
    return bin_hourly(obs)


def check_obs_locations(obs, model, obs_path=None):
    """A model with stations (model.spatial) needs a station on every reading; a 1D model none."""
    where = f" ({display_path(obs_path)})" if obs_path else ""
    if getattr(model, "spatial", False):
        if not has_stations(obs) or obs[STATION].isna().any():
            raise ValueError(f"model '{model.name}' needs a '{STATION}' column on every "
                             f"observation{where}")
    elif has_stations(obs):
        raise ValueError(f"model '{model.name}' is 1D: its observations have no '{STATION}' "
                         f"column{where}")


def filter_obs_to_model_depths(obs_df, model_depths):
    """Only the depths the model outputs (all of them when `model_depths` is empty), so every
    engine assimilates the same depths."""
    if not model_depths:
        return obs_df
    obs_depths = sorted(obs_df["depth"].unique())
    matched = {d for d in obs_depths if any(abs(d - m) <= 1e-6 for m in model_depths)}
    dropped = [d for d in obs_depths if d not in matched]
    if dropped:
        logger.warning(f"[obs] dropping obs depths with no matching model output depth: "
                       f"{[f'{d:g}' for d in dropped]} m")
    return obs_df[obs_df["depth"].isin(matched)]


def log_obs_summary(obs, obs_path):
    if obs.empty:
        logger.warning(f"Obs: no observations after filtering <- {display_path(obs_path)}")
        return
    depths = sorted(obs["depth"].unique())
    stations = f"{obs[STATION].nunique()} stations, " if has_stations(obs) else ""
    logger.info(f"Obs: {len(obs)} readings, {stations}{len(depths)} depths {[f'{d:g}' for d in depths]}, "
                f"{obs['time'].min().date()}..{obs['time'].max().date()} <- {display_path(obs_path)}")


def obs_window_boundaries(obs_df, start_date, end_date):
    """The assimilation windows' ends: every observation time in (start_date, end_date], then
    end_date. They depend only on the observations, so a run continued in slices steps through
    the same windows as one continuous run, and they are OpenDA's analysis times too."""
    times = sorted(t.to_pydatetime() for t in obs_df["time"].drop_duplicates())
    bounds = [t for t in times if start_date < t <= end_date]
    if not bounds or bounds[-1] < end_date:
        bounds.append(end_date)
    return bounds


FILTER_DEFAULTS = {
    "W_SEICHE":        24.0,    # h   - trailing window; placeholder for a lake not yet calibrated
    "THERMO_DEPTH_MIN": 4.0,    # m   - above this the observations are passed through untouched
    "DT_FILT":           60,    # min - resolution the filter runs at
    "MIN_SUPPORT":     0.25,    # -   - a smoothed value needs this share of its window to be real samples
    "MAX_AGE_FACTOR":  1.50,    # -   - and those samples' mean age may exceed the ideal (W-1)/2 by at
                                #       most this factor. Guards the window that is filled entirely
                                #       from BEFORE a gap and then presented as "now".
}

# Config-file names (lower case, with units) -> the filter's parameter names.
FILTER_KEYS = {
    "w_seiche_h":       "W_SEICHE",
    "thermo_depth_min": "THERMO_DEPTH_MIN",
    "dt_filt_min":      "DT_FILT",
    "min_support":      "MIN_SUPPORT",
    "max_age_factor":   "MAX_AGE_FACTOR",
}

# A criterion rather than a lake property: below this the record carries no sub-daily
# variability to remove.
MIN_SAMPLES_PER_DAY = 4


def filter_params(block):
    """FILTER_DEFAULTS overlaid with a config "filter" block (config names, see FILTER_KEYS).
    Keys not in FILTER_KEYS (e.g. provenance such as "derived_on") are ignored."""
    params = dict(FILTER_DEFAULTS)
    for key, value in (block or {}).items():
        if key in FILTER_KEYS:
            params[FILTER_KEYS[key]] = value
    return params


def _variable_box(x, widths, support=False):
    """Causal trailing mean whose length varies per sample. Cumulative sums -> O(n).
    `support=True` also returns how the mean was actually formed:
        n   how many real samples were in the window (its LENGTH is `widths`; on a gappy record the
            two are nothing like each other)
        age their mean age in steps. A full window gives (W-1)/2; when the recent half is missing
            the survivors sit further back, so the "mean at time t" is really a mean of the lake
            some time before t.
    """
    xf = np.where(np.isnan(x), 0.0, x)
    ok = (~np.isnan(x)).astype(float)
    idx = np.arange(len(x))
    cs = np.concatenate([[0.0], np.cumsum(xf)])
    cv = np.concatenate([[0.0], np.cumsum(ok)])
    hi = idx + 1
    lo = np.maximum(0, idx - widths + 1)
    n  = cv[hi] - cv[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, (cs[hi] - cs[lo]) / n, np.nan)
    if not support:
        return mean
    ci = np.concatenate([[0.0], np.cumsum(ok * idx)])
    with np.errstate(invalid="ignore", divide="ignore"):
        age = np.where(n > 0, idx - (ci[hi] - ci[lo]) / np.where(n > 0, n, 1.0), np.nan)
    return mean, n, age


def filter_seiche(obs, params=None, check_rate=True):
    """Causal low-pass filter of a long-form obs frame (time [tz-aware], depth, value).

    In the thermocline most hour-to-hour variance is a sharp gradient being displaced by
    basin-scale seiches, which a 1D column cannot reproduce. Depths >= THERMO_DEPTH_MIN get a
    trailing box mean of W_SEICHE hours; shallower depths pass through. Values are emitted only at
    instants the instrument sampled (on the DT_FILT grid), and only if the window behind them held
    enough recent samples (MIN_SUPPORT, MAX_AGE_FACTOR).

    `params` uses FILTER_DEFAULTS names (see filter_params for config names). `check_rate=False`
    turns the "this looks like an already-thinned series" error into a warning (for short chunks).
    Returns (filtered_long, report)."""
    p  = dict(FILTER_DEFAULTS) if params is None else {**FILTER_DEFAULTS, **params}
    dt = p["DT_FILT"]
    if p["THERMO_DEPTH_MIN"] is None:
        raise ValueError("THERMO_DEPTH_MIN must be a number")

    span = max((obs["time"].max() - obs["time"].min()).days, 1)
    rate = len(obs) / max(obs["depth"].nunique(), 1) / span
    if rate < MIN_SAMPLES_PER_DAY:
        msg = (f"the input has {rate:.2f} samples per depth per day, below {MIN_SAMPLES_PER_DAY} — "
               f"this looks like a daily or profile series, which carries no sub-daily variability "
               f"for the filter to remove. Filter the raw high-frequency record, not a thinned one")
        if check_rate:
            raise ValueError(msg)
        logger.warning(msg)
    logger.debug(f"  {rate:.0f} samples per depth per day over {span} d")

    # Round to the NEAREST bin, as load_obs does, so a sample lands in the same hour for
    # the filter and the assimilator.
    obs = obs.copy()
    obs["time"] = (obs["time"] + pd.Timedelta(minutes=dt / 2)).dt.floor(f"{dt}min")

    # ffill (max 2 steps) bridges the SAMPLING CADENCE, never a gap: a causal fill, so no
    # look-ahead. `real` records which rows were actually sampled; output is masked back to it.
    grid = (obs.pivot_table(index="time", columns="depth", values="value", aggfunc="mean")
               .sort_index().resample(f"{dt}min").mean())
    real = grid.notna()
    piv = grid.ffill(limit=2)

    depths = np.array(piv.columns, dtype=float)
    if len(depths) == 0:
        raise ValueError("no observation depths in the input")

    zmin  = p["THERMO_DEPTH_MIN"]
    n_win = max(1, int(round(p["W_SEICHE"] * 60 / dt)))
    below = [d for d in piv.columns if float(d) >= zmin]
    if not below:
        raise ValueError(f"no observation depth at or below THERMO_DEPTH_MIN={zmin:g} m — "
                         f"nothing to filter")
    logger.debug(f"  window {p['W_SEICHE']:g} h ({n_win} steps) at {len(below)} depths >= {zmin:g} m; "
                 f"{len(depths) - len(below)} shallower depth(s) passed through")

    out, report = pd.DataFrame(index=piv.index, columns=piv.columns, dtype=float), []
    for d in depths:
        w = n_win if float(d) >= zmin else 1
        widths = np.full(len(piv), w, dtype=int)
        mean, n_used, age = _variable_box(piv[d].values, widths, support=True)

        # Admission, per VALUE: enough samples in the window, and not bunched too far back.
        ideal = max((w - 1) / 2.0, 1e-9)
        thin  = n_used < p["MIN_SUPPORT"] * w
        stale = age > p["MAX_AGE_FACTOR"] * ideal
        drop  = (thin | stale) & np.isfinite(mean)
        mean  = np.where(drop, np.nan, mean)
        out[d] = np.where(real[d].to_numpy(), mean, np.nan)

        raw, flt = piv[d], out[d]
        removed  = (raw - flt).std()
        report.append({"depth": d, "window_h": float(w * dt / 60),
                       "raw_std": float(raw.std()), "filtered_std": float(flt.std()),
                       "removed_std": float(removed),
                       "removed_frac_of_var": float(removed ** 2 / raw.var()) if raw.var() > 0 else np.nan,
                       "withheld_thin": int((thin & np.isfinite(piv[d].values)).sum()),
                       "withheld_stale": int((stale & ~thin & np.isfinite(piv[d].values)).sum())})

    long = (out.stack().rename("value").reset_index()
               .rename(columns={"level_1": "depth"}).dropna(subset=["value"]))
    return long, pd.DataFrame(report)


def filter_lookback(params):
    """How much record before `since` the filter needs so its output from `since` on is identical
    to filtering the whole record: one window, the 2-step cadence bridge, and a day of margin."""
    p = {**FILTER_DEFAULTS, **(params or {})}
    return pd.Timedelta(hours=float(p["W_SEICHE"])) + pd.Timedelta(minutes=2 * p["DT_FILT"]) \
        + pd.Timedelta(days=1)


def select_depths(obs, depths, tol=0.5, strict=True):
    """Keep only the observation depths nearest each requested one.

    The requested depths are a TARGET GRID, not exact keys: each target takes the nearest available
    depth within `tol` metres. A target with nothing that close raises (strict) or is dropped with a
    warning. Returns the selected rows (depth values unchanged)."""
    have = np.sort(obs["depth"].unique())
    if len(have) == 0:
        return obs
    keep, missing = [], []
    for t in depths:
        i = int(np.argmin(np.abs(have - t)))
        if abs(have[i] - t) <= tol:
            keep.append(have[i])
        else:
            missing.append(t)
    if missing:
        msg = (f"no observation depth within {tol} m of {missing} "
               f"(available {have.min():g}..{have.max():g} m)")
        if strict:
            raise ValueError(msg)
        logger.warning(msg + " — those targets are skipped")
    return obs[obs["depth"].isin(sorted(set(keep)))]


_CADENCE_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def thin_daily(obs, hour=None, hour_window=None, max_offset=1.5, every_days=1):
    """Keep ONE instant per retained day, all depths of it.

    hour         the instant nearest `hour`:00 UTC wins; a day whose winner is more than
                 `max_offset` hours away is skipped (no stand-in from another point of the cycle)
    hour_window  (lo, hi): the FIRST instant in [lo:00, hi:00) wins instead (for a lake whose
                 sampling phase drifts); max_offset does not apply
    every_days   keep every n-th day, counted from 1970-01-01 (so the choice does not depend on
                 where the record starts)

    One winner per day, not per depth, so a profile is never stitched from several instants.
    Rows are selected, never modified."""
    if (hour is None) == (hour_window is None):
        raise ValueError("thin_daily needs exactly one of `hour` or `hour_window`")
    if obs.empty:
        return obs.copy()
    obs = obs.copy()
    obs["_t"] = pd.to_datetime(obs["time"], utc=True, format="ISO8601")
    # Match load_obs's binning (round to the nearest hour) to decide which day/hour a row is in.
    binned = (obs["_t"] + pd.Timedelta(minutes=30)).dt.floor("1h")
    day = binned.dt.floor("D")
    cadence = ((day - _CADENCE_EPOCH).dt.days % every_days) == 0
    if hour_window is not None:
        lo, hi = hour_window
        h = binned.dt.hour
        inside = (h >= lo) & (h < hi)
        if not inside.any():
            return obs.iloc[0:0].drop(columns="_t")
        pick_t = obs.loc[obs["_t"][inside].groupby(day[inside]).idxmin(), "_t"]
        keep = obs["_t"].isin(set(pick_t)) & cadence
    else:
        off = (obs["_t"] - (day + pd.Timedelta(hours=hour))).abs()
        pick_t = obs.loc[off.groupby(day).idxmin(), "_t"]
        keep = obs["_t"].isin(set(pick_t)) \
            & (off <= pd.Timedelta(hours=max_offset)) \
            & cadence
    return obs[keep].drop(columns="_t")


SIGMA_DEFAULTS = {"window_h": 27.3, "floor": 0.1, "min_frac": 0.5}


def add_sigma(obs, raw, window_h=27.3, floor=0.1, min_frac=0.5):
    """`obs` with a SIGMA column: max(floor, std of `raw`'s hourly means over the trailing
    `window_h` hours ending at each value's hour), after Baracchini et al. (2020, Sect. 2.4). Hours
    are load_obs's bins, so it reads no record beyond the value's own hour. `raw` is the measured
    record, or a model's (Baracchini et al. take a preliminary model run), also at a coarser
    spacing. A window holding less than `min_frac` of the samples it can hold at the record's
    spacing gives the floor."""
    keys = ([STATION] if has_stations(raw) else []) + ["depth"]
    n = int(round(window_h))
    parts = []
    for key, rows in bin_hourly(raw[keys + ["time", "value"]]).groupby(keys):
        s = rows.set_index("time")["value"].sort_index()
        step_h = max(1.0, s.index.to_series().diff().median() / pd.Timedelta(hours=1)) if len(s) > 1 else 1.0
        s = s.asfreq("1h")
        std = s.rolling(n, min_periods=max(2, int(min_frac * n / step_h))).std()
        part = pd.DataFrame({"_hour": std.index, "_std": std.values})
        for k, v in zip(keys, key if isinstance(key, tuple) else (key,)):
            part[k] = v
        parts.append(part)
    out = obs.drop(columns=[SIGMA], errors="ignore").copy()
    out["_hour"] = (pd.to_datetime(out["time"], utc=True, format="ISO8601")
                    + pd.Timedelta(minutes=30)).dt.floor("1h")
    if parts:
        out = out.merge(pd.concat(parts), on=keys + ["_hour"], how="left")
    else:
        out["_std"] = np.nan
    out[SIGMA] = np.maximum(floor, out["_std"].fillna(floor))
    return out.drop(columns=["_hour", "_std"])


def sigma_params(block):
    return {**SIGMA_DEFAULTS, **{k: v for k, v in (block or {}).items() if k in SIGMA_DEFAULTS}}


def lookback(cfg):
    """Record needed before `since` for preprocess(cfg, since) to match a full reprocess."""
    need = filter_lookback(filter_params(cfg["filter"])) if cfg.get("filter") else pd.Timedelta(days=1)
    if cfg.get("sigma") is not None:           # {} = the defaults
        need = max(need, pd.Timedelta(hours=sigma_params(cfg["sigma"])["window_h"] + 1)
                   + pd.Timedelta(days=1))
    return need


def preprocess(raw, cfg, since=None, variability=None):
    """raw (time, depth, value) -> the assimilated series, per the config block (module docstring).

    With `since` (a tz-aware timestamp at a day boundary), only rows at or after `since` are
    returned, computed from `raw` rows at or after since - lookback(cfg): identical to the
    corresponding rows of a full reprocess, so a host can append each day's tail to a stored
    series. In that mode missing depth-grid targets warn instead of raising. One profile only:
    preprocess each station on its own. `variability`: a model record (time, depth, value) at the
    observed depths, for the "sigma" block instead of the measured record."""
    if has_stations(raw) and raw[STATION].nunique(dropna=False) > 1:
        raise ValueError("preprocess takes one station at a time; split the record by 'station' "
                         "and add the column back afterwards")
    obs = raw[["time", "depth", "value"]].copy()
    obs["time"] = pd.to_datetime(obs["time"], utc=True, format="ISO8601")
    obs = obs.dropna(subset=["time", "depth", "value"])
    if since is not None:
        since = pd.Timestamp(since)
        since = since.tz_localize("UTC") if since.tzinfo is None else since.tz_convert("UTC")
        obs = obs[obs["time"] >= since - lookback(cfg)]
    if obs.empty:
        return obs.reset_index(drop=True)

    measured = obs                  # sigma: the variability of the record as measured, unfiltered,
    if variability is not None:     # or of a model's
        measured = variability[["time", "depth", "value"]].copy()
        measured["time"] = pd.to_datetime(measured["time"], utc=True, format="ISO8601")
        if since is not None:
            measured = measured[measured["time"] >= since - lookback(cfg)]
    if cfg.get("filter"):
        obs, _ = filter_seiche(obs, filter_params(cfg["filter"]), check_rate=since is None)
    if cfg.get("depths"):
        obs = select_depths(obs, cfg["depths"], tol=cfg.get("depth_tolerance_m", 0.5),
                            strict=since is None)
    schedule = cfg.get("schedule")
    if schedule:
        window = schedule.get("hour_window")
        obs = thin_daily(obs,
                         hour=None if window else schedule["hour"],
                         hour_window=tuple(window) if window else None,
                         max_offset=schedule.get("max_offset_h", 1.5),
                         every_days=schedule.get("every_days", 1))
    if since is not None:
        t = pd.to_datetime(obs["time"], utc=True)
        if schedule:
            # the thinning assigns a row to the day of its nearest hour, so cut on the same binning
            t = (t + pd.Timedelta(minutes=30)).dt.floor("1h")
        obs = obs[t >= since]
    cols = ["time", "depth", "value"]
    if cfg.get("sigma") is not None:           # {} = the defaults
        p = sigma_params(cfg["sigma"])
        obs = add_sigma(obs[cols], measured, p["window_h"], p["floor"], p["min_frac"])
        cols.append(SIGMA)
    return obs[cols].sort_values(["time", "depth"], kind="stable").reset_index(drop=True)


def preprocess_stations(raw, cfg, since=None, variability=None):
    """preprocess per station of a record with a STATION column (or the whole record without one);
    `variability` likewise, split by the same column."""
    if not has_stations(raw):
        return preprocess(raw, cfg, since, variability)
    parts = [preprocess(rows, cfg, since, None if variability is None
                        else variability[variability[STATION] == s]).assign(**{STATION: s})
             for s, rows in raw.groupby(STATION, sort=True)]
    out = pd.concat(parts, ignore_index=True)
    return out[[STATION] + [c for c in out.columns if c != STATION]]
