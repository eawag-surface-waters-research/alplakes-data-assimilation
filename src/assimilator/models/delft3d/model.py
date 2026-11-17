"""The Delft3D-FLOW model adapter: the 3D lake model, run under the OpenDA engine only.

Model inputs: a runnable Delft3D-FLOW setup (one <runid>.mdf), its warm start tri-rst.restart-in,
the map and history files trim-/trih-<runid>.nc (OpenDA's readers need valid ones before the first
run; the history file also gives the layer depths) and stations.json, the station table:

    {"Castagnola": [73, 55], "Figino": [21, 54], ...}       station -> grid cell (m, n)

Observations name their station (observations.STATION); each depth is assimilated at the model
layer nearest to it. A member's trajectory is stations_T.csv: time in Modified Julian Days, one
column per station and layer, '<station>@<depth>' (observations.station_column). The wrapper
appends each window's rows from the history file, which every window's run overwrites. With
cfg "surface_output" {"days": [...], "step_min": 60} it also keeps the surface field on those days
(surface_T.csv, see append_surface), asking Delft3D for map output at that step in their windows.

The members live in OpenDA's work dirs, so ensemble_base holds no copies, and the forcing noise is
made by OpenDA (openda.py), so the python-engine methods are not implemented.
"""
import os
import re
import glob
import json
import math
import logging
from datetime import datetime, timezone

import numpy as np

from ..base import ForwardModel

logger = logging.getLogger(__name__)

WARM_START = "tri-rst.restart-in"
STATIONS   = "stations.json"
TRAJECTORY = "stations_T.csv"
MJD_EPOCH  = datetime(1858, 11, 17, tzinfo=timezone.utc)
LOCALIZATION = "localization.json"     # in the template: the wrapper's map geometry scaling
DRY_SENTINEL = 1e12                     # a dry column's coordinate: far beyond any radius
SCALED_ATTR  = "openda_loc_alpha"
SURFACE       = "surface_output.json"   # in the template: the days whose surface the wrapper keeps
SURFACE_FIELD = "surface_T.csv"         # a member's surface temperature on those days


def find_mdf(folder):
    """The one <runid>.mdf in `folder`."""
    found = sorted(glob.glob(os.path.join(folder, "*.mdf")))
    if len(found) != 1:
        raise FileNotFoundError(f"expected one .mdf in {folder}, found {len(found)}")
    return found[0]


def runid(folder):
    return os.path.splitext(os.path.basename(find_mdf(folder)))[0]


def mdf_value(text, key):
    """The value of `key` in an mdf's text, without the #...# quotes; None if absent."""
    m = re.search(rf"^{key}\s*=\s*(.*?)\s*$", text, re.MULTILINE)
    return m.group(1).strip("#").strip() if m else None


def reference_date(text):
    """Itdate as a UTC datetime: the mdf's times are minutes after it (Tunit M, Tzone 0)."""
    if mdf_value(text, "Tunit") not in (None, "M"):
        raise ValueError(f"mdf Tunit {mdf_value(text, 'Tunit')!r}: only minutes (M) are supported")
    if float(mdf_value(text, "Tzone") or 0) != 0:
        raise ValueError("mdf Tzone must be 0: observations and run dates are UTC")
    return datetime.fromisoformat(mdf_value(text, "Itdate")).replace(tzinfo=timezone.utc)


def grid_size(text):
    """(M, N, K) from MNKmax."""
    return tuple(int(v) for v in mdf_value(text, "MNKmax").split())


def load_stations(model_inputs):
    """The station table: {station: (m, n)}."""
    with open(os.path.join(model_inputs, STATIONS), encoding="utf-8") as f:
        return {s: tuple(c) for s, c in json.load(f).items()}


def history_file(folder):
    return os.path.join(folder, f"trih-{runid(folder)}.nc")


def read_trih(path):
    """A history file: (times in MJD days, station names, layer centre depths in m below the
    reference level with layer 1 first, temperature[time, station, layer]; NaN below the bed)."""
    import netCDF4
    with netCDF4.Dataset(path) as d:
        t = d.variables["time"]
        ref = datetime.fromisoformat(t.units.split("since", 1)[1].strip()[:19]).replace(tzinfo=timezone.utc)
        days = (ref - MJD_EPOCH).total_seconds() / 86400.0 + np.asarray(t[:], dtype=float) / 86400.0
        names = [str(s).strip() for s in netCDF4.chartostring(d.variables["NAMST"][:])]
        depths = -np.asarray(d.variables["ZK_LYR"][:], dtype=float)
        temp = np.asarray(d.variables["GRO"][:, 0, :, :], dtype=float).transpose(0, 2, 1)
    temp[temp <= -999] = np.nan                 # Delft3D's value for dry (below-bed) layers
    return days, names, depths, temp


def cell_centres(model_inputs, cells):
    """{station: (x, y)}: the centre of each station's cell (m, n), in the map file's coordinates."""
    import netCDF4
    with netCDF4.Dataset(os.path.join(model_inputs, f"trim-{runid(model_inputs)}.nc")) as d:
        x, y = np.asarray(d.variables["XZ"][:], dtype=float), np.asarray(d.variables["YZ"][:], dtype=float)
    out = {}
    for s, (m, n) in cells.items():
        if not (0 < m <= x.shape[0] and 0 < n <= x.shape[1]) or x[m - 1, n - 1] == 0 or y[m - 1, n - 1] == 0:
            raise ValueError(f"station {s}: cell ({m}, {n}) is outside the grid or dry")
        out[s] = (float(x[m - 1, n - 1]), float(y[m - 1, n - 1]))
    return out


def layer_depths(model_inputs):
    """The layer centre depths (m below the reference level), layer 1 first, from the history file."""
    return list(read_trih(history_file(model_inputs))[2])


def nearest_layer(depths, depth):
    """The 1-based layer whose centre is nearest `depth` (m below the surface)."""
    return min(range(len(depths)), key=lambda i: abs(depths[i] - depth)) + 1


def history_record(path, series):
    """A history file at observed (station, depth) pairs: rows station, depth (the observed one),
    time (UTC), value at the station's layer nearest that depth. A model run's record for
    observations.add_sigma (Baracchini et al. 2020: the variability of a preliminary model run)."""
    import pandas as pd
    days, names, depths, temp = read_trih(path)
    time = pd.to_datetime(days, unit="D", origin=pd.Timestamp(MJD_EPOCH.replace(tzinfo=None))).tz_localize("UTC")
    parts = []
    for station, depth in series:
        if station not in names:
            logger.warning(f"[sigma] station {station} not in {os.path.basename(path)}: no model record")
            continue
        k = nearest_layer(list(depths), depth) - 1
        parts.append(pd.DataFrame({"station": station, "depth": float(depth), "time": time,
                                   "value": temp[:, names.index(station), k]}))
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["station", "depth", "time", "value"])
    return out.dropna(subset=["value"]).reset_index(drop=True)


def append_window(trih_path, csv_path):
    """Append a window's history to a member's trajectory: the rows after its last time (the
    window's first row repeats the previous window's last time)."""
    from ...observations import station_column      # not at import: it loads pandas
    days, names, depths, temp = read_trih(trih_path)
    columns = [station_column(s, d) for s in names for d in depths]
    new, last = not os.path.isfile(csv_path), -np.inf
    if not new:
        with open(csv_path) as f:
            rows = f.read().strip().split("\n")
        if rows[0].split(",")[1:] != columns:
            raise ValueError(f"{csv_path}: the stations or layers changed between windows")
        if len(rows) > 1:
            last = float(rows[-1].split(",", 1)[0])
    with open(csv_path, "a", newline="\n") as f:
        if new:
            f.write(",".join(["time"] + columns) + "\n")
        for day, row in zip(days, temp.reshape(len(days), -1)):
            if day > last + 1e-6:               # the CSV keeps 1e-8 d
                f.write(f"{day:.8f}," + ",".join(f"{v:.4f}" for v in row) + "\n")


def _mjd(units):
    """The MJD day of a netCDF time axis' reference ('seconds since <date>')."""
    ref = datetime.fromisoformat(units.split("since", 1)[1].strip()[:19]).replace(tzinfo=timezone.utc)
    return (ref - MJD_EPOCH).total_seconds() / 86400.0


def surface_map_step(mdf_text, spans, step_min):
    """The map output step (minutes) for this window when it overlaps one of `spans` ([start, end]
    MJD days): `step_min`, or a divisor of it that also hits the mdf's own map times. None outside."""
    itdate = (reference_date(mdf_text) - MJD_EPOCH).total_seconds() / 86400.0
    t0 = itdate + float(mdf_value(mdf_text, "Tstart")) / 1440.0
    t1 = itdate + float(mdf_value(mdf_text, "Tstop")) / 1440.0
    if not any(s0 < t1 and t0 < s1 for s0, s1 in spans):
        return None
    current = int(round(float(mdf_value(mdf_text, "Flmap").split()[1])))
    return math.gcd(current, int(step_min))


def append_surface(trim_path, csv_path, spans):
    """Append the map file's surface temperature at its times inside `spans` ([start, end] MJD
    days) to a CSV: time (MJD), then one column per wet cell '<m>_<n>' (1-based). The surface is
    each cell's topmost layer holding water (layer 1 is the deepest). Only rows after the CSV's last
    time. Returns the number of rows written."""
    import netCDF4
    with netCDF4.Dataset(trim_path) as d:
        t = d.variables["time"]
        days = _mjd(t.units) + np.asarray(t[:], dtype=float) / 86400.0
        keep = [i for i, day in enumerate(days) if any(s0 - 1e-6 <= day <= s1 + 1e-6 for s0, s1 in spans)]
        if not keep:
            return 0
        wet = np.argwhere(np.asarray(d.variables["KCS"][:]) == 1)
        rows = []
        for i in keep:
            r = np.ma.filled(d.variables["R1"][i, 0], np.nan).astype(float)[:, wet[:, 0], wet[:, 1]]
            r[r <= -999] = np.nan
            top = r.shape[0] - 1 - np.argmax(np.isfinite(r[::-1]), axis=0)
            rows.append((days[i], r[top, np.arange(r.shape[1])]))
    columns = [f"{m + 1}_{n + 1}" for m, n in wet]
    new, last = not os.path.isfile(csv_path), -np.inf
    if not new:
        with open(csv_path) as f:
            lines = f.read().strip().split("\n")
        if lines[0].split(",")[1:] != columns:
            raise ValueError(f"{csv_path}: the wet cells changed between windows")
        if len(lines) > 1:
            last = float(lines[-1].split(",", 1)[0])
    n = 0
    with open(csv_path, "a", newline="\n") as f:
        if new:
            f.write(",".join(["time"] + columns) + "\n")
        for day, values in rows:
            if day > last + 1e-6:
                f.write(f"{day:.8f}," + ",".join(f"{v:.4f}" for v in values) + "\n")
                n += 1
    return n


def scale_map_geometry(trim_path, alpha, sentinel=DRY_SENTINEL):
    """Make OpenDA's localization anisotropic. Its Hamill taper has one radius, over the plain
    distance sqrt(dx² + dy² + dz²) between the map file's cell coordinates (XZ, YZ, ZK_LYR), so
    scaling the layer depths by alpha gives a vertical radius of radius / alpha. OpenDA gives a
    dry column (XZ or YZ = 0) a NaN weight, which would put NaN into the restart: it moves to
    `sentinel`, weight 0. Returns the number of dry columns."""
    import netCDF4
    with netCDF4.Dataset(trim_path, "r+") as d:
        if SCALED_ATTR in d.ncattrs():
            raise RuntimeError(f"{trim_path} is already scaled (alpha {d.getncattr(SCALED_ATTR)}): "
                               "Delft3D did not rewrite it")
        z, x, y = d.variables["ZK_LYR"], d.variables["XZ"], d.variables["YZ"]
        xs, ys = np.array(x[:], dtype=float), np.array(y[:], dtype=float)
        dry = (xs == 0) | (ys == 0)
        if dry.all():
            raise ValueError(f"{trim_path}: every column is dry, the map file looks empty")
        z[:] = np.array(z[:], dtype=float) * alpha
        xs[dry] = ys[dry] = sentinel
        x[:], y[:] = xs, ys
        d.setncattr(SCALED_ATTR, alpha)
    return int(dry.sum())


def _python_engine_only(name):
    def method(self, *args, **kwargs):
        raise NotImplementedError(f"Delft3D runs only under the OpenDA engine ({name} is not implemented)")
    method.__name__ = name
    return method


class Delft3D(ForwardModel):
    """Delft3D-FLOW, the 3D lake model (eawag/delft3d-flow image)."""

    name    = "delft3d"
    spatial = True
    native  = False
    image      = "eawag/delft3d-flow:6.02.10.142612"
    entrypoint = "/delft3d_6_02_10_142612/entrypoint.sh"

    def run_config(self):
        return {"delft3d_image": self.image, "delft3d_entrypoint": self.entrypoint}

    def model_inputs_ready(self, model_inputs):
        try:
            rid = runid(model_inputs)
        except FileNotFoundError:
            return False
        return all(os.path.isfile(os.path.join(model_inputs, f))
                   for f in (WARM_START, STATIONS, f"trim-{rid}.nc", f"trih-{rid}.nc"))

    def warmup_snapshot(self, model_inputs):
        path = os.path.join(model_inputs, WARM_START)
        return path if os.path.isfile(path) else None

    # The members are OpenDA's work dirs: nothing to copy into ensemble_base.
    def instances_ready(self, ensemble_base, n_members):
        return True

    def copy_model_inputs(self, cfg):
        pass

    def set_output_depths(self, model_inputs, ensemble_base, n_members, obs_depths):
        return 0, None      # a station's output covers every layer

    def model_output_depths(self, ensemble_base):
        return []

    def member_output_file(self, ensemble_base, member_id, results_dir):
        return os.path.join(ensemble_base, results_dir, f"member{member_id}_{TRAJECTORY}")

    def mean_traj_path(self, ensemble_base, algorithm):
        return os.path.join(ensemble_base, f"{TRAJECTORY[:-4]}_{algorithm.lower()}_mean.csv")

    def read_output(self, path):
        """A trajectory -> (MJD days, column labels '<station>@<depth>', temperatures[time, column])."""
        import pandas as pd
        df = pd.read_csv(path)
        return df.iloc[:, 0].to_numpy(dtype=float), np.array(df.columns[1:]), df.iloc[:, 1:].to_numpy(dtype=float)

    def accumulate_mean(self, member_files, mean_path):
        """Write the members' mean trajectory, over the members present at each time."""
        import pandas as pd
        frames = [pd.read_csv(f) for f in member_files if os.path.exists(f)]
        if frames:
            pd.concat(frames).groupby("time", as_index=False).mean().to_csv(
                mean_path, index=False, float_format="%.8f")

    def output_epoch(self):
        return MJD_EPOCH

    def openda_binding(self):
        from .openda import Delft3DOpenDA
        return Delft3DOpenDA()

    # The python engine's methods.
    read_forcing         = _python_engine_only("read_forcing")
    write_forcing        = _python_engine_only("write_forcing")
    start_containers     = _python_engine_only("start_containers")
    stop_containers      = _python_engine_only("stop_containers")
    run_window           = _python_engine_only("run_window")
    read_ref_date        = _python_engine_only("read_ref_date")
    obs_to_sim_col       = _python_engine_only("obs_to_sim_col")
    sim_col_to_depth     = _python_engine_only("sim_col_to_depth")
    load_T_window        = _python_engine_only("load_T_window")
    clear_member_outputs = _python_engine_only("clear_member_outputs")
    read_snapshot_T      = _python_engine_only("read_snapshot_T")
    write_snapshot_T     = _python_engine_only("write_snapshot_T")
    clear_member_state   = _python_engine_only("clear_member_state")
    copy_member_state    = _python_engine_only("copy_member_state")
    write_mean_state     = _python_engine_only("write_mean_state")
