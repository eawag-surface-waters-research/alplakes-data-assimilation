#!/usr/bin/env python3
"""OpenDA black-box wrapper for Delft3D-FLOW: runs one member over one window.

OpenDA runs it in the member's work dir once per window, after writing the window's Tstart/Tstop,
the member's noisy wind and the analysed restart; it reads the predictors and the state back from
the model's output itself (D3DWrapper.xml). This script only runs Delft3D, inside the engine's
persistent container (template/model.json), with the mdf's wind drag put back for the run:
OpenDA's mdf writer corrupts a Wstres line, so the binding keeps it in wstres.line and the mdf
OpenDA sees never has one. After the run it appends the window's station temperatures to the
member's trajectory (stations_T.csv): the next window's run overwrites the history file. With
localization (localization.json) it then scales the map file's layer depths, from which OpenDA
takes the distances. With surface output (surface_output.json) a window over one of its days
writes hourly maps, and their surface goes to Results/member<k>_surface_T.csv. In a restart chain it stops a member whose restart is still the template's
warm start: OpenDA did not restore it. The engine side of this contract is
assimilator/models/delft3d/openda.py.

Usage: run_delft3d.py <runid>
"""
import glob
import hashlib
import json
import logging
import os
import subprocess
import sys
import time

# This file lives at <openda_dir>/stochModel/bin/; the assimilator package is found through
# PYTHONPATH, set by the engine.
OPENDA_DIR  = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from assimilator.models.delft3d.model import (TRAJECTORY, LOCALIZATION, SURFACE, SURFACE_FIELD,  # noqa: E402
                                              append_window, append_surface, scale_map_geometry,
                                              surface_map_step)

WSTRES_FILE = "wstres.line"
RESTART_IN  = "tri-rst.restart-in"
# restart chain: openda/adapter.py's marker, and the warm start's hash (Delft3DOpenDA.UNRESTORED)
RESTART_MARKER = "RESTART_EXPECTED"
UNRESTORED     = "restart-in.sha256"

logger = logging.getLogger(__name__)


def _read(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read().replace("\r\n", "\n").split("\n")


def _write(path, lines):
    with open(path, "w", encoding="utf-8", newline="\n") as f:      # LF: OpenDA's mdf reader breaks on CRLF
        f.write("\n".join(lines))


def strip_wstres(mdf):
    _write(mdf, [ln for ln in _read(mdf) if not ln.lstrip().lower().startswith("wstres")])


def inject_wstres(mdf):
    """Put the wstres.line back before the wind files (Filwu), else at the end. False if there is none."""
    wstres = [ln for ln in _read(WSTRES_FILE) if ln.strip()] if os.path.isfile(WSTRES_FILE) else []
    if not wstres:
        return False
    lines = _read(mdf)
    at = next((i for i, ln in enumerate(lines) if ln.lstrip().lower().startswith("filwu")), len(lines))
    _write(mdf, lines[:at] + wstres + lines[at:])
    return True


def set_flmap_step(mdf, step):
    """Delft3D's map output every `step` minutes for this run. Returns the mdf's own Flmap line."""
    lines = _read(mdf)
    i = next(i for i, ln in enumerate(lines) if ln.lstrip().startswith("Flmap"))
    original = lines[i]
    t0, _, t1 = original.split("=", 1)[1].split()
    lines[i] = f"Flmap  = {t0} {step} {t1}"
    _write(mdf, lines)
    return original


def restore_line(mdf, key, original):
    lines = _read(mdf)
    _write(mdf, [original if ln.lstrip().startswith(key) else ln for ln in lines])


def not_restored():
    """In a restart chain, whether this member's restart is still the template's warm start."""
    if not (os.path.isfile(RESTART_MARKER) and os.path.isfile(UNRESTORED)):
        return False
    with open(RESTART_IN, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    with open(UNRESTORED) as f:
        return digest == f.read().strip()


def run_delft3d():
    """Run Delft3D in this work dir, as the invoking user: OpenDA copies the model's restart output
    over tri-rst.restart-in keeping its permissions, and a root-owned one cannot be reopened."""
    with open(os.path.join(OPENDA_DIR, "stochModel", "template", "model.json")) as f:
        container = json.load(f)
    rel = os.path.relpath(os.getcwd(), OPENDA_DIR).replace("\\", "/")
    cmd = ["docker", "exec", "-w", f"{container['mount_base']}/{rel}"]
    if hasattr(os, "getuid"):
        cmd += ["--user", f"{os.getuid()}:{os.getgid()}"]
    cmd += [container["container"], container["binary"]]
    result = subprocess.run(cmd, capture_output=True, text=True)
    logger.debug("stdout: %s", result.stdout)
    if result.returncode != 0:
        logger.error("Delft3D stderr: %s", result.stderr)
    return result.returncode


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: run_delft3d.py <runid>")
    mdf = f"{sys.argv[1]}.mdf"
    logging.basicConfig(filename="delft3d_wrapper.log", filemode="a",
                        format="%(asctime)s %(levelname)s %(message)s", level=logging.DEBUG)
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(levelname)-8s %(message)s"))
    logging.getLogger().addHandler(console)
    t0 = time.perf_counter()

    if not_restored():
        logger.error("restart chain: %s is still the warm start, OpenDA did not restore this member",
                     RESTART_IN)
        sys.exit(3)
    # OpenDA overwrites the restart with the analysis: a read-only one (kept by the dir clone) fails.
    if os.path.isfile(RESTART_IN):
        os.chmod(RESTART_IN, os.stat(RESTART_IN).st_mode | 0o200)
    # The previous window's dated restarts (11 MB each for Lugano): OpenDA has already copied the
    # one it needs over tri-rst.restart-in.
    for old in glob.glob(f"tri-rst.{sys.argv[1]}.*"):
        os.remove(old)

    strip_wstres(mdf)                           # a clean mdf, also after a crashed run
    if not inject_wstres(mdf):
        logger.warning("no %s: Delft3D runs with its default wind drag", WSTRES_FILE)
    # Surface output: a window over one of its days writes maps every step_min (OpenDA still
    # takes the state at the window end); the mdf's own Flmap goes back after the run.
    surface, flmap = None, None
    if os.path.isfile(SURFACE):
        with open(SURFACE) as f:
            surface = json.load(f)
        with open(mdf, encoding="utf-8", errors="replace") as f:
            step = surface_map_step(f.read(), surface["spans"], surface["step_min"])
        if step:
            flmap = set_flmap_step(mdf, step)
    try:
        code = run_delft3d()
    finally:
        strip_wstres(mdf)                       # the mdf OpenDA reads back never has Wstres
        if flmap:
            restore_line(mdf, "Flmap", flmap)
    if code == 0:
        append_window(f"trih-{sys.argv[1]}.nc", TRAJECTORY)
        # work<k> is member k (work0 is OpenDA's main model); Results/ outlives the work dirs
        member = os.path.basename(os.getcwd())[len("work"):]
        if flmap and member.isdigit() and int(member) > 0:
            out = os.path.join(OPENDA_DIR, "Results", f"member{member}_{SURFACE_FIELD}")
            n = append_surface(f"trim-{sys.argv[1]}.nc", out, surface["spans"])
            logger.info("surface output: %d time(s) -> %s", n, out)
        # Localization: OpenDA reads the cell coordinates from this map file next. Not caught: a
        # failure here would give a run without localization that looks healthy.
        if os.path.isfile(LOCALIZATION):
            with open(LOCALIZATION) as f:
                loc = json.load(f)
            n_dry = scale_map_geometry(f"trim-{sys.argv[1]}.nc", loc["alpha"], loc["sentinel"])
            logger.debug("map geometry: depths x %g, %d dry columns moved", loc["alpha"], n_dry)
    logger.info("Model finished (exit %d)", code)   # counted by the engine
    logger.info("[TIMING] %s | %.1f s", os.path.basename(os.getcwd()), time.perf_counter() - t0)
    if code != 0:
        sys.exit(code)


if __name__ == "__main__":
    main()
