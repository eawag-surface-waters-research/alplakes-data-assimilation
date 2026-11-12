"""The Delft3D binding's OpenDA files for a tiny fake setup (no Delft3D, no OpenDA run): the
observations as NOOS series at the nearest layer, the predictors, the wind noise on the wind file's
grid, and the run's times in the mdf with its Wstres line kept aside."""
import json

import numpy as np
import pandas as pd
import pytest

import assimilator
from assimilator.models.delft3d.model import scale_map_geometry, surface_map_step, append_surface

MDF = """Ident  = #Delft3D-FLOW 3.59.01.57433#
MNKmax = 10 8 3
Itdate = #2024-01-01#
Tunit  = #M#
Tstart = 0.0000000e+00
Tstop  = 1.0000000e+03
Tzone  = 0
Restid = #restart-in#
Filsta = #stations.obs#
Wstres =  6.3e-04 0 7.23e-03 100 7.23e-03 100
Filwu  = #WindU.amu#
Filwv  = #WindV.amv#
Flmap  = 0.0 1440 1000.0
Flrst  = 30
Flhis  = 0.0 30 1000.0
"""

WIND_HEADER = """FileVersion = 1.03
filetype = meteo_on_equidistant_grid
n_cols = 4
n_rows = 3
x_llcenter = 1000
y_llcenter = 2000
dx = 500
dy = 500
TIME = 0.0 hours since 2024-01-01 00:00:00 +00:00
"""

STATIONS = '{"North": [2, 3], "South": [7, 5]}'
LAYERS   = [20.0, 5.0, 1.0]                 # layer centre depths, layer 1 first

NOISE = {"variables": {"windu": {"sigma_mps": 1.1, "temporal_correlation_h": 6.0, "spatial_correlation_m": 5000},
                       "windv": {"sigma_mps": 1.1, "temporal_correlation_h": 6.0, "spatial_correlation_m": 5000}}}


def write_trih(path, seconds, names, temp, layers=LAYERS, ref="2024-01-01 00:00:00"):
    """A Delft3D history file with what is read from it: temp[time, station, layer]."""
    import netCDF4
    temp = np.asarray(temp, dtype=float)
    with netCDF4.Dataset(path, "w") as d:
        for dim, n in (("time", None), ("NOSTAT", len(names)), ("strlen20", 20), ("K_LYR", len(layers)),
                       ("KMAXOUT_RESTR", len(layers)), ("LSTSCI", 1)):
            d.createDimension(dim, n)
        t = d.createVariable("time", "f8", ("time",))
        t.units = f"seconds since {ref}"
        t[:] = seconds
        d.createVariable("NAMST", "S1", ("NOSTAT", "strlen20"))[:] = netCDF4.stringtochar(
            np.array([n.ljust(20) for n in names], dtype="S20"))
        d.createVariable("ZK_LYR", "f4", ("K_LYR",))[:] = -np.asarray(layers)
        d.createVariable("GRO", "f4", ("time", "LSTSCI", "KMAXOUT_RESTR", "NOSTAT"))[:] = \
            temp.transpose(0, 2, 1)[:, None, :, :]


def write_trim(path, m=10, n=8):
    """A map file with the cell centres: x = 1000 + 100 m, y = 2000 + 100 n (1-based)."""
    import netCDF4
    with netCDF4.Dataset(path, "w") as d:
        d.createDimension("M", m)
        d.createDimension("N", n)
        d.createVariable("XZ", "f8", ("M", "N"))[:] = (1000 + 100 * np.arange(1, m + 1))[:, None] * np.ones(n)
        d.createVariable("YZ", "f8", ("M", "N"))[:] = np.ones(m)[:, None] * (2000 + 100 * np.arange(1, n + 1))


def _setup(tmp_path, rows):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "Run.mdf").write_text(MDF)
    (inputs / "WindU.amu").write_text(WIND_HEADER)
    (inputs / "WindV.amv").write_text(WIND_HEADER)
    (inputs / "stations.json").write_text(STATIONS)
    for f in ("tri-rst.restart-in", "tri-rst.Run.20240101.000000"):
        (inputs / f).write_bytes(b"\0")
    write_trim(inputs / "trim-Run.nc")
    write_trih(inputs / "trih-Run.nc", [0.0], ["North", "South"], np.zeros((1, 2, 3)))
    pd.DataFrame(rows, columns=["station", "time", "depth", "value"]).to_csv(tmp_path / "obs.csv", index=False)
    return {"lake": "fake", "model": "delft3d", "engine": "openda", "algorithm": "EnKF", "n_members": 3,
            "start_date": "2024-10-06", "end_date": "2024-10-07", "sigma_obs": 0.1,
            "model_inputs_path": str(inputs), "ensemble_base": str(tmp_path / "run"),
            "obs_file": str(tmp_path / "obs.csv"), "perturbations": NOISE}


OBS = [("North", "2024-10-06T06:00", 1.1, 17.5), ("North", "2024-10-06T12:00", 1.1, 17.7),
       ("South", "2024-10-06T12:00", 4.0, 15.0), ("South", "2024-10-07T00:00", 4.0, 15.2),
       ("North", "2024-10-08T00:00", 1.1, 99.0)]           # after the run: left out


def test_delft3d_openda_files(tmp_path):
    assimilator.run(_setup(tmp_path, OBS), skip_oda=True)
    oda = tmp_path / "openda_delft3d_fake_enkf"
    stoch, tmpl, obs = oda / "stochModel", oda / "stochModel" / "template", oda / "stochObserver"

    assert "NoosTimeSeriesStochObserver" in (oda / "run.oda").read_text()
    assert "delft3dStochModel.gen.xml" in (oda / "parallel.gen.xml").read_text()
    assert (stoch / "D3DWrapper.xml").is_file() and (stoch / "bin" / "run_delft3d.py").is_file()

    # observations: one series per (station, depth), at the nearest layer (1.1 m -> 3, 4 m -> 2);
    # positioned at the cell centre and the layer centre, where OpenDA's localization measures from
    north = (obs / "North_1.1m.noo").read_text()
    assert "# Location    : North_1.1m" in north
    assert "# Position    : (1200.0, 2300.0)" in north and "# Height      : -1\n" in north
    assert north.splitlines()[-2:] == ["202410060600   17.5000", "202410061200   17.7000"]
    assert "# Height      : -5\n" in (obs / "South_4m.noo").read_text()
    noos = (obs / "noosObservations.xml").read_text()
    assert noos.count("<timeSeries") == 2 and 'standardDeviation="0.1"' in noos
    assert 'minDateTime="202410060000" maxDateTime="202410070000"' in noos

    # predictors: the station's history at that layer, in OpenDA's 0-based layer ids (layer 3 is
    # lay-2); R1 the state, the wind noise on windu/windv
    model = (stoch / "delft3dModel.gen.xml").read_text()
    assert '<vector id="North_1.1m.temperature" ioObjectId="trih-file" elementId="North.GRO.lay-2" />' in model
    assert '<vector id="South_4m.temperature" ioObjectId="trih-file" elementId="South.GRO.lay-1" />' in model
    assert '<alias key="runid"       value="Run" />' in model
    stochmodel = (stoch / "delft3dStochModel.gen.xml").read_text()
    assert '<vector id="R1" />' in stochmodel and stochmodel.count("<modelExchangeItem") == 2
    assert stochmodel.count('.temperature" />') == 2

    noise = (stoch / "noiseModelConfig.gen.xml").read_text()
    assert "202410060000,202410060030,...,202410070000" in noise
    assert "<x>1000.0,1500.0,...,2500.0</x>" in noise and "<y>2000.0,2500.0,...,3000.0</y>" in noise
    assert 'standardDeviation="1.1"' in noise and 'horizontalCorrelationScale="5000"' in noise

    # the mdf: Itdate moved to the run's first day (float32 output times stay precise), the run's
    # times in minutes after it, maps every 6 h, Wstres kept aside
    mdf = (tmpl / "Run.mdf").read_text()
    t0, t1 = 0, 1440
    assert "Itdate = #2024-10-06#" in mdf
    assert f"Tstart = {t0:.7e}" in mdf and f"Tstop  = {t1:.7e}" in mdf
    assert f"Flmap  = {t0:.7e} 360 {t1:.7e}" in mdf and "Flrst  = 360" in mdf and f"Flhis  = {t0:.7e} 30 {t1:.7e}" in mdf
    assert "Wstres" not in mdf and "\r" not in mdf
    assert (tmpl / "wstres.line").read_text().startswith("Wstres")
    assert (tmpl / "stations.obs").read_text().split() == ["North", "2", "3", "South", "7", "5"]

    # the template: no dated restart or station table; no member forcing (OpenDA makes the noise)
    assert (tmpl / "tri-rst.restart-in").is_file() and not (tmpl / "tri-rst.Run.20240101.000000").exists()
    assert not (tmpl / "stations.json").exists()
    assert not (oda / "forcings").exists()
    # OpenDA applies the noise to the members only
    algo = (oda / "algorithms" / "EnKF.gen.xml").read_text()
    assert '<ensembleModel stochParameter="false" stochForcing="true"' in algo
    assert '<mainModel stochParameter="false" stochForcing="false"' in algo
    assert "<localization>" not in algo and not (tmpl / "localization.json").exists()
    # the result file keeps the full state by default; "small" leaves out a 3D state
    assert 'maxSize="10000000"' in (oda / "run.oda").read_text()
    (tmp_path / "small").mkdir()
    assimilator.run(dict(_setup(tmp_path / "small", OBS), openda_results="small"), skip_oda=True)
    assert 'maxSize="100000"' in (tmp_path / "small" / "openda_delft3d_fake_enkf" / "run.oda").read_text()


def test_delft3d_localization(tmp_path):
    cfg = dict(_setup(tmp_path, OBS), localization={"horizontal_m": 280000, "vertical_m": 7})
    assimilator.run(cfg, skip_oda=True)
    oda = tmp_path / "openda_delft3d_fake_enkf"
    algo = (oda / "algorithms" / "EnKF.gen.xml").read_text()
    assert "<localization>hamill</localization>\n\t<distance>280000</distance>" in algo
    loc = json.loads((oda / "stochModel" / "template" / "localization.json").read_text())
    assert loc["alpha"] == pytest.approx(40000)
    # the observation's height in the same scaled coordinate as the patched map file
    assert "# Height      : -40000\n" in (oda / "stochObserver" / "North_1.1m.noo").read_text()

    with pytest.raises(ValueError, match="needs the EnKF filter"):
        assimilator.run(dict(cfg, algorithm="EnSR"), skip_oda=True)
    with pytest.raises(ValueError, match="missing"):
        assimilator.run(dict(cfg, localization={"horizontal_m": 5000}), skip_oda=True)


def test_delft3d_restart_chain(tmp_path):
    """Cold start: the warm start as usual, every member's restart saved at the end. Continuing: the
    saved ensemble restored over a template that keeps the warm start and its hash."""
    import hashlib
    cfg = dict(_setup(tmp_path, OBS), openda_restart={"dir": str(tmp_path / "chain")})
    assimilator.run(cfg, skip_oda=True)
    oda = tmp_path / "openda_delft3d_fake_enkf"
    tmpl = oda / "stochModel" / "template"
    assert "<restartInFile></restartInFile>" in (oda / "run.oda").read_text()
    assert "<modelStateFile>tri-rst.restart-in</modelStateFile>" in (oda / "stochModel" / "delft3dModel.gen.xml").read_text()
    assert not (tmpl / "RESTART_EXPECTED").exists() and not (tmpl / "restart-in.sha256").exists()

    (tmp_path / "chain").mkdir()
    (tmp_path / "chain" / "restart_20241006T0000Z.zip").write_bytes(b"PK")
    assimilator.run(cfg, skip_oda=True)
    assert "<restartInFile>../chain/restart_20241006T0000Z.zip</restartInFile>" in (oda / "run.oda").read_text()
    assert (tmpl / "RESTART_EXPECTED").is_file()
    assert (tmpl / "restart-in.sha256").read_text().strip() == \
        hashlib.sha256((tmpl / "tri-rst.restart-in").read_bytes()).hexdigest()

    # a plain run in the same folder drops the chain's files
    assimilator.run(dict(cfg, openda_restart=None), skip_oda=True)
    assert not (tmpl / "RESTART_EXPECTED").exists() and not (tmpl / "restart-in.sha256").exists()


def test_remove_work_dirs(tmp_path):
    """openda_results "small": the work dirs go, their wrapper logs are kept in log/."""
    from assimilator.openda.engine import remove_work_dirs
    from assimilator.models.delft3d.openda import Delft3DOpenDA
    for k in range(3):
        (tmp_path / "Results" / f"work{k}").mkdir(parents=True)
        (tmp_path / "Results" / f"work{k}" / "trim-Run.nc").write_bytes(b"\0")
        (tmp_path / "Results" / f"work{k}" / "delft3d_wrapper.log").write_text(f"member {k}")
    (tmp_path / "Results" / "member1_stations_T.csv").write_text("time\n")
    remove_work_dirs(str(tmp_path), 2, Delft3DOpenDA())
    assert sorted(p.name for p in (tmp_path / "Results").iterdir()) == ["member1_stations_T.csv"]
    assert (tmp_path / "log" / "wrapper_work2.log").read_text() == "member 2"


def test_scale_map_geometry(tmp_path):
    """The wrapper's patch: the layer depths scaled, the dry columns moved away, never twice."""
    import netCDF4
    trim = tmp_path / "trim-Run.nc"
    with netCDF4.Dataset(trim, "w") as d:
        d.createDimension("M", 2)
        d.createDimension("N", 2)
        d.createDimension("K_LYR", 3)
        d.createVariable("ZK_LYR", "f4", ("K_LYR",))[:] = -np.array(LAYERS)
        d.createVariable("XZ", "f8", ("M", "N"))[:] = [[0, 1000], [1500, 0]]
        d.createVariable("YZ", "f8", ("M", "N"))[:] = [[0, 2000], [2500, 3000]]
    assert scale_map_geometry(trim, 100.0) == 2
    with netCDF4.Dataset(trim) as d:
        assert np.allclose(d["ZK_LYR"][:], -np.array(LAYERS) * 100)
        assert d["XZ"][:].tolist() == [[1e12, 1000], [1500, 1e12]]
        assert d["YZ"][0, 1] == 2000
    with pytest.raises(RuntimeError, match="already scaled"):
        scale_map_geometry(trim, 100.0)


def test_delft3d_sigma_column(tmp_path, caplog):
    """A 'sigma' column gives each series its own error; several in one run -> their RMS, warned."""
    rows = [("North", "2024-10-06T06:00", 1.1, 17.5, 0.3), ("South", "2024-10-06T12:00", 4.0, 15.0, 2.0),
            ("South", "2024-10-07T00:00", 4.0, 15.2, 1.0)]
    cfg = _setup(tmp_path, [r[:4] for r in rows])
    pd.DataFrame(rows, columns=["station", "time", "depth", "value", "sigma"]).to_csv(cfg["obs_file"], index=False)
    assimilator.run(cfg, skip_oda=True)
    noos = (tmp_path / "openda_delft3d_fake_enkf" / "stochObserver" / "noosObservations.xml").read_text()
    assert 'standardDeviation="0.3"' in noos and "North_1.1m.noo" in noos
    assert f'standardDeviation="{np.sqrt(2.5):.4g}"' in noos            # South: RMS of 2 and 1
    assert "different sigma" in caplog.text


def test_simstrat_refuses_the_sigma_column(tmp_path):
    from assimilator.observations import load_obs, refuse_sigma
    path = tmp_path / "obs.csv"
    path.write_text("time,depth,value,sigma\n2024-10-06T06:00,1.0,17.5,0.3\n")
    with pytest.raises(ValueError, match="Delft3D only"):
        refuse_sigma(load_obs(path), path)


def test_delft3d_keeps_itdate_for_relative_series(tmp_path):
    """A boundary or discharge series counts from Itdate: then Itdate stays."""
    cfg = _setup(tmp_path, OBS)
    mdf = tmp_path / "inputs" / "Run.mdf"
    mdf.write_text(mdf.read_text() + "Fildis = #run.dis#\n")
    assimilator.run(cfg, skip_oda=True)
    out = (tmp_path / "openda_delft3d_fake_enkf" / "stochModel" / "template" / "Run.mdf").read_text()
    assert "Itdate = #2024-01-01#" in out and f"Tstart = {279 * 1440:.7e}" in out


def test_openda_algorithm_error_fails_the_run(tmp_path, monkeypatch):
    """OpenDA logs an algorithm error yet ends with 'Application Done' and exit 0: the run fails."""
    from assimilator.openda import launch
    log = tmp_path / "openda_logfile.txt"
    script = tmp_path / "oda_run.sh"
    script.write_text("#!/bin/sh\nprintf 'Error running algorithm step.\\nError message: No computed values XX "
                      "available for A.temperature\\nApplication Done\\n' > openda_logfile.txt\n")
    script.chmod(0o755)
    with pytest.raises(RuntimeError, match="Error running algorithm step"):
        launch.run_oda(str(script), "run.oda", str(tmp_path), dict(__import__("os").environ), 1, False, None)
    assert log.is_file()


def test_surface_output(tmp_path):
    """surface_output: the days go to the template; a window over one gets hourly maps, and the
    surface (topmost wet layer) at that day's map times is appended once per time."""
    import netCDF4
    cfg = dict(_setup(tmp_path, OBS), surface_output={"days": ["2024-10-06"]})
    assimilator.run(cfg, skip_oda=True)
    surface = json.loads((tmp_path / "openda_delft3d_fake_enkf" / "stochModel" / "template" /
                          "surface_output.json").read_text())
    mjd = 60589.0                                                   # 2024-10-06
    assert surface == {"spans": [[mjd, mjd + 1]], "step_min": 60}
    # another run's day (a restart chain runs one day at a time): no surface output in this one
    assimilator.run(dict(cfg, surface_output={"days": ["2024-10-09"]}), skip_oda=True)
    assert not (tmp_path / "openda_delft3d_fake_enkf" / "stochModel" / "template" / "surface_output.json").exists()

    # the window 2024-10-05 18:00 -> 10-06 06:00 (Itdate 2024-10-05) overlaps the day, a later one not
    mdf = MDF.replace("2024-01-01", "2024-10-05").replace("Tstart = 0.0000000e+00", "Tstart = 1080") \
             .replace("Tstop  = 1.0000000e+03", "Tstop  = 1800")
    assert surface_map_step(mdf, surface["spans"], 60) == 60
    assert surface_map_step(mdf.replace("Tstart = 1080", "Tstart = 2880").replace("Tstop  = 1800", "Tstop  = 3000"),
                            surface["spans"], 60) is None

    # map file: 3 times (05 23:00, 06 00:00, 06 01:00), layers 1 (deep) .. 3 (top); cell (1, 2) dry,
    # cell (2, 1) has no water in the top layer
    trim, csv = tmp_path / "trim-Run.nc", tmp_path / "surface_T.csv"
    r1 = np.zeros((3, 1, 3, 2, 2))
    r1[:, 0, 0], r1[:, 0, 1] = 5.0, 10.0
    r1[:, 0, 2] = np.arange(3)[:, None, None] + 20.0
    r1[:, 0, 2, 1, 0] = -999.0
    with netCDF4.Dataset(trim, "w") as d:
        for dim, n in (("time", None), ("LSTSCI", 1), ("KMAXOUT_RESTR", 3), ("M", 2), ("N", 2)):
            d.createDimension(dim, n)
        t = d.createVariable("time", "f8", ("time",))
        t.units = "seconds since 2024-10-05 00:00:00"
        t[:] = np.array([23, 24, 25]) * 3600.0
        d.createVariable("R1", "f4", ("time", "LSTSCI", "KMAXOUT_RESTR", "M", "N"))[:] = r1
        d.createVariable("KCS", "i4", ("M", "N"))[:] = [[1, 0], [1, 1]]
    assert append_surface(trim, csv, surface["spans"]) == 2
    assert append_surface(trim, csv, surface["spans"]) == 0          # the times are already in
    rows = csv.read_text().splitlines()
    assert rows[0] == "time,1_1,2_1,2_2"
    assert rows[1] == f"{mjd:.8f},21.0000,10.0000,21.0000"


def test_delft3d_refuses_the_python_engine(tmp_path):
    with pytest.raises(ValueError, match="only with engine 'openda'"):
        assimilator.run(dict(_setup(tmp_path, OBS), engine="python"))


def test_delft3d_station_not_in_table(tmp_path):
    with pytest.raises(ValueError, match=r"\['East'\].*not in the station table"):
        assimilator.run(_setup(tmp_path, OBS + [("East", "2024-10-06T12:00", 1.0, 16.0)]), skip_oda=True)


def test_delft3d_noise_unknown_variable(tmp_path):
    cfg = dict(_setup(tmp_path, OBS), perturbations={"variables": {"U": {"sigma": 1.0}}})
    with pytest.raises(ValueError, match="unknown variable 'U'"):
        assimilator.run(cfg, skip_oda=True)
