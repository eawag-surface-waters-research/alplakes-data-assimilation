"""Delft3D's members' trajectories, built window by window from the history file, and the run
summary scored at each observation's own station."""
import json

import numpy as np
import pandas as pd
import pytest

from assimilator.models import get_model
from assimilator.models.delft3d.model import append_window, history_record
from assimilator.summarize import report_summary
from test_delft3d_render import write_trih

MJD_2024 = 60310.0          # 2024-01-01 in Modified Julian Days
HOUR = 3600.0


def _member(tmp_path, k, north, south):
    """Member k over two windows (0-2 h, 2-3 h); north/south: the temperature of layers 1..3."""
    csv = tmp_path / f"member{k}.csv"
    for i, seconds in enumerate(([0, HOUR, 2 * HOUR], [2 * HOUR, 3 * HOUR])):
        trih = tmp_path / f"trih{k}_{i}.nc"
        write_trih(trih, seconds, ["North", "South"], [[north, south]] * len(seconds))
        append_window(trih, csv)
    return csv


def test_history_record_at_observed_stations_and_depths(tmp_path):
    trih = tmp_path / "free.nc"          # layers 20, 5, 1 m; North warmer than South
    write_trih(trih, [0, 3 * HOUR], ["North", "South"],
               [[[4, 5, 6], [1, 2, 3]], [[7, 8, 9], [1, 2, 3]]], ref="2025-03-01 00:00:00")
    rec = history_record(str(trih), [("North", 1.2), ("South", 18.0), ("Gone", 1.0)])
    assert list(rec.columns) == ["station", "depth", "time", "value"]
    north = rec[rec.station == "North"]
    assert list(north.depth) == [1.2, 1.2] and list(north.value) == [6, 9]      # nearest layer: 1 m
    assert list(rec[rec.station == "South"].value) == [1, 1]                     # 20 m
    assert north.time.iloc[1] == pd.Timestamp("2025-03-01 03:00", tz="UTC")
    assert "Gone" not in set(rec.station)


def test_trajectory_appends_windows(tmp_path):
    csv = _member(tmp_path, 1, [6, 10, 14], [-999, 8, 8])     # South's 20 m layer below the bed
    df = pd.read_csv(csv)
    assert df["South@20"].isna().all()
    assert list(df.columns) == ["time", "North@20", "North@5", "North@1", "South@20", "South@5", "South@1"]
    # the second window's first row repeats the first window's last time: kept once
    assert np.allclose(df["time"], MJD_2024 + np.arange(4) / 24)
    assert df["North@1"].tolist() == [14.0] * 4

    trih = tmp_path / "other.nc"
    write_trih(trih, [4 * HOUR], ["East"], [[[1, 2, 3]]])
    with pytest.raises(ValueError, match="stations or layers changed"):
        append_window(trih, csv)


def test_summary_at_each_station(tmp_path):
    model = get_model("delft3d")
    members = [_member(tmp_path, 1, [6, 10, 14], [8, 8, 8]),
               _member(tmp_path, 2, [8, 12, 16], [8, 8, 8])]
    obs = tmp_path / "obs.csv"
    pd.DataFrame([("North", "2024-01-01T01:00", 3.0, 12.5),     # between the 5 m and 1 m layers
                  ("South", "2024-01-01T02:00", 1.0, 9.0),
                  ("South", "2024-01-01T02:00", 30.0, 9.0)],    # below the deepest layer: not scored
                 columns=["station", "time", "depth", "value"]).to_csv(obs, index=False)

    out_csv, overall = report_summary("openda", "EnKF", [str(m) for m in members], "fake", str(obs),
                                      str(tmp_path / "out"), model)
    summary = json.loads(open(out_csv[:-4] + ".json").read())
    assert overall["n"] == 2
    assert summary["by_depth"]["North@3"]["bias"] == pytest.approx(0.5)        # mean 13 - 12.5
    assert summary["by_depth"]["South@1"]["bias"] == pytest.approx(-1.0)       # mean 8 - 9
    table = pd.read_csv(out_csv)
    assert list(table.columns) == ["time", "station", "depth", "T_mean", "T_std"]
    assert set(table["station"]) == {"North", "South"}

    mean_path = tmp_path / "mean.csv"
    model.accumulate_mean([str(m) for m in members], str(mean_path))
    assert pd.read_csv(mean_path)["North@1"].tolist() == [15.0] * 4
