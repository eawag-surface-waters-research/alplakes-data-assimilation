"""Observations with a location: the optional `station` column."""
import pandas as pd
import pytest

import assimilator
from assimilator.observations import load_obs, bin_hourly, check_obs_locations, preprocess
from test_engine_toy_model import _cfg, toy_registered  # noqa: F401 (fixture)
from toy_model import ToyModel

ROWS = [("2025-07-01T05:50:00+00:00", 1.0, 10.0), ("2025-07-01T06:10:00+00:00", 1.0, 12.0),
        ("2025-07-01T06:00:00+00:00", 5.0, 8.0)]


def _csv(path, station=None):
    df = pd.DataFrame(ROWS, columns=["time", "depth", "value"])
    if station is not None:
        df = pd.concat([df.assign(station=s) for s in station], ignore_index=True)
    df.to_csv(path, index=False)
    return path


def test_without_stations_nothing_changes(tmp_path):
    obs = load_obs(_csv(tmp_path / "o.csv"))
    assert list(obs.columns) == ["depth", "time", "value"]
    assert obs.loc[obs.depth == 1.0, "value"].item() == 11.0     # both readings in the 06:00 bin


def test_stations_are_binned_separately(tmp_path):
    obs = load_obs(_csv(tmp_path / "o.csv", station=["A", "B"]))
    assert list(obs.columns) == ["station", "depth", "time", "value"]
    assert len(obs) == 4 and set(obs.station) == {"A", "B"}
    assert (obs[obs.depth == 1.0].value == 11.0).all()


def test_numeric_station_names_stay_text(tmp_path):
    obs = load_obs(_csv(tmp_path / "o.csv", station=["007"]))
    assert obs.station.iloc[0] == "007"


class _Spatial(ToyModel):
    name = "toy3d"
    spatial = True


def test_location_check():
    flat = bin_hourly(pd.DataFrame(ROWS, columns=["time", "depth", "value"]))
    located = flat.assign(station="A")
    check_obs_locations(flat, ToyModel())
    check_obs_locations(located, _Spatial())
    with pytest.raises(ValueError):
        check_obs_locations(located, ToyModel())                 # 1D model, stations given
    with pytest.raises(ValueError):
        check_obs_locations(flat, _Spatial())                    # 3D model, no stations
    with pytest.raises(ValueError):
        check_obs_locations(located.assign(station=[None, "A"]), _Spatial())


def test_1d_run_refuses_stations(tmp_path):
    cfg = _cfg(tmp_path, "EnKF")
    obs = pd.read_csv(cfg["obs_file"]).assign(station="A")
    obs.to_csv(cfg["obs_file"], index=False)
    with pytest.raises(ValueError, match="station"):
        assimilator.run(cfg)


def test_preprocess_takes_one_station_at_a_time():
    raw = pd.DataFrame(ROWS, columns=["time", "depth", "value"])
    preprocess(raw.assign(station="A"), {})
    with pytest.raises(ValueError):
        preprocess(pd.concat([raw.assign(station="A"), raw.assign(station="B")]), {})
