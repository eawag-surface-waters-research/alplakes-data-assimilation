"""The Delft3D-FLOW model adapter: the 3D lake model, run under the OpenDA engine only.

Model inputs: a runnable Delft3D-FLOW setup (one <runid>.mdf), its warm start tri-rst.restart-in,
the map file trim-<runid>.nc (OpenDA's map reader needs a valid one before the first run) and
stations.json, the station table:

    {"layer_depths": [280.3, ..., 1.115, -0.295],     layer centre depths (m), layer 1 first
     "stations": {"Castagnola": [73, 55], ...}}       station -> grid cell (m, n)

Observations name their station (observations.STATION); each depth is compared with the model
layer nearest to it. The members live in OpenDA's work dirs, so ensemble_base holds no copies, and
the forcing noise is made by OpenDA (openda.py), so the python-engine methods are not implemented.
"""
import os
import re
import glob
import json
import logging
from datetime import datetime, timezone

from ..base import ForwardModel

logger = logging.getLogger(__name__)

WARM_START = "tri-rst.restart-in"
STATIONS   = "stations.json"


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
    """The station table: (layer centre depths, {station: (m, n)})."""
    with open(os.path.join(model_inputs, STATIONS), encoding="utf-8") as f:
        table = json.load(f)
    return [float(d) for d in table["layer_depths"]], {s: tuple(c) for s, c in table["stations"].items()}


def nearest_layer(layer_depths, depth):
    """The 1-based layer whose centre is nearest `depth` (m below the surface)."""
    return min(range(len(layer_depths)), key=lambda i: abs(layer_depths[i] - depth)) + 1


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
                   for f in (WARM_START, STATIONS, f"trim-{rid}.nc"))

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
        return os.path.join(ensemble_base, results_dir, f"member{member_id}", "trih.nc")

    def mean_traj_path(self, ensemble_base, algorithm):
        return os.path.join(ensemble_base, f"mean_{algorithm.lower()}_stations.csv")

    def openda_binding(self):
        from .openda import Delft3DOpenDA
        return Delft3DOpenDA()

    # Not yet: reading the stations' output for the run summary.
    read_output     = _python_engine_only("read_output")
    accumulate_mean = _python_engine_only("accumulate_mean")
    output_epoch    = _python_engine_only("output_epoch")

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
