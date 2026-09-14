"""OpenDA restart chain: one run per cycle, each continuing from the previous cycle's ensemble.

Opt-in through the run config

    "openda_restart": {"dir": "<restart dir>"}      # dir optional, default <openda_dir>/restart

Absent, nothing here runs and run_openda behaves exactly as before.

NAMING IS OURS, NOT OPENDA'S. OpenDA tags its restart with a time in its own format, and our model
times are Simstrat days it may read as MJD, so that tag is not trusted. After a successful run the
single rst_*.zip OpenDA wrote is committed as restart_<end_day>.zip, with end_day from
config.run_window_days. The next cycle's start_day is that same number, so it selects the file
by exact name.

NO SILENT GAPS. An empty chain cold-starts (from the warmup, loudly). A chain whose files do not
include this cycle's start stops: starting from the warmup there would quietly begin a new chain,
which is the bug the restart exists to fix.

A sidecar restart_<end_day>.json records lake, filter and ensemble size; a restart from a different
set-up is refused rather than restored into the wrong ensemble.
"""
import os
import re
import glob
import json
import fnmatch
import shutil
import logging
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

PREFIX = "restart_"
OPENDA_GLOB = "rst_*.zip"        # what config._ODA_RESTART asks OpenDA to write


def cycle_seed(rng_seed, end_iso):
    """OpenDA initialSeed for one restart cycle, keyed like functions.time_keyed_rng on
    (rng_seed, stream "openda_obs", unix seconds of the cycle END).

    Why: without it OpenDA seeds every run "fixed", so each chained cycle, which has exactly one
    analysis, perturbed its observations with the SAME random vector (F7). Keyed on the cycle end,
    draws are independent across cycles and identical when a cycle is re-run. Chained still won't
    be bitwise equal to one continuous run (one stream there, one per cycle here).
    OpenDA's StochVector takes a Java int, hence 31 bits."""
    import numpy as np
    from datetime import datetime, timezone
    from assimilator.functions import RNG_STREAMS
    dt = datetime.fromisoformat(re.sub(r"\.\d+", "", str(end_iso)))
    dt = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    ss = np.random.SeedSequence([int(rng_seed), RNG_STREAMS["openda_obs"], int(dt.timestamp())])
    return int(ss.generate_state(1, dtype=np.uint32)[0] & 0x7FFFFFFF)


def _key(day):
    """Filename key for a Simstrat day. Fixed precision so the same float always names the same file."""
    return f"{float(day):.10f}"


def restart_path(restart_dir, day):
    return os.path.join(restart_dir, f"{PREFIX}{_key(day)}.zip")


def _sidecar(zip_path):
    return zip_path[:-len(".zip")] + ".json"


def in_chain(restart_dir, day):
    """True when a restart for `day` is committed. By NAME, never by float: a day parsed back from
    a filename is the rounded key (16072.0416666667), not the exact time (16072.041666666666)."""
    return os.path.isfile(restart_path(restart_dir, day))


def chain_days(restart_dir):
    """Committed restart times in the chain, ascending — ROUNDED to the filename key, so compare
    them with float(_key(day)), not with an exact time (see in_chain)."""
    days = []
    for p in glob.glob(os.path.join(restart_dir, f"{PREFIX}*.zip")):
        try:
            days.append(float(os.path.basename(p)[len(PREFIX):-len(".zip")]))
        except ValueError:
            continue
    return sorted(days)


def select_restart(restart_dir, start_day, identity):
    """The restart file this cycle starts from: a path, or "" for the cold start of a new chain.

    `identity` is {"lake", "filter", "n_members"}; a committed restart whose sidecar disagrees is
    refused."""
    days = chain_days(restart_dir)
    if not days:
        logger.warning(f"[restart] chain {restart_dir} is empty — COLD START from the warmup at "
                       f"Simstrat day {start_day:g}")
        return ""
    path = restart_path(restart_dir, start_day)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"[restart] no restart for Simstrat day {_key(start_day)} in {restart_dir}; the chain holds "
            f"{_key(days[0])} .. {_key(days[-1])} ({len(days)} file(s)). Start the cycle at a committed time, "
            f"or empty the directory to begin a new chain from the warmup.")
    side = _sidecar(path)
    meta = json.load(open(side)) if os.path.isfile(side) else {}
    wrong = {k: (meta.get(k), v) for k, v in identity.items() if k in meta and meta[k] != v}
    if wrong:
        raise ValueError(f"[restart] {os.path.basename(path)} was written by a different set-up "
                         f"(restart vs this run): {wrong}")
    later = [d for d in days if d > float(_key(start_day))]
    if later:
        logger.warning(f"[restart] re-running from day {_key(start_day)}: {len(later)} later restart(s) "
                       f"(up to {_key(later[-1])}) exist and the next commit will overwrite {_key(later[0])}")
    logger.info(f"[restart] continuing from {path}")
    return path


def clear_openda_output(openda_dir, restart_dir):
    """Remove rst_*.zip left in openda_dir by an earlier or failed run, so the commit after this run
    can only find the file this run wrote. The chain directory itself is never touched."""
    for p in _openda_restarts(openda_dir, restart_dir):
        os.remove(p)
        logger.info(f"[restart] removed stale {os.path.relpath(p, openda_dir)}")


def _openda_restarts(openda_dir, restart_dir):
    restart_dir = os.path.abspath(restart_dir)
    found = []
    for d, subdirs, files in os.walk(openda_dir):
        if os.path.abspath(d).startswith(restart_dir):
            subdirs[:] = []
            continue
        found += [os.path.join(d, f) for f in files if fnmatch.fnmatch(f, OPENDA_GLOB)]
    return found


# Row-time tolerance for merging trajectories, in days (~86 s): far above T_out.dat's 4-decimal
# print step (8.6 s), far below any output interval.
TIME_TOL = 1e-3


def _row_day(line):
    return float(line.split(",", 1)[0])


def append_trajectory(accum_path, cycle_path, start_day):
    """Merge one cycle's T_out.dat into the chain's accumulated one; returns (rows kept, rows added).

    Accumulated rows at or before the cycle start are kept, then the cycle's rows after it. So a
    cycle re-run from an earlier restart REPLACES everything the superseded run wrote past its
    start rather than leaving it behind, and running the same cycle twice is idempotent. Lines are
    copied verbatim (no float reformatting). A missing cycle file (member failed) leaves the
    accumulated file untouched; a header that differs (other output depths) is an error."""
    if not os.path.isfile(cycle_path):
        logger.warning(f"[restart] {cycle_path} missing — {accum_path} left unchanged")
        return 0, 0
    with open(cycle_path) as f:
        header, *rows = [ln for ln in f.read().splitlines() if ln.strip()]
    new = [r for r in rows if _row_day(r) > start_day + TIME_TOL]
    kept = []
    if os.path.isfile(accum_path):
        with open(accum_path) as f:
            old_header, *old = [ln for ln in f.read().splitlines() if ln.strip()]
        if old_header != header:
            raise ValueError(f"[restart] {cycle_path} has a different header (output depths) than "
                             f"{accum_path}; the trajectories cannot be concatenated")
        kept = [r for r in old if _row_day(r) <= start_day + TIME_TOL]
    os.makedirs(os.path.dirname(accum_path), exist_ok=True)
    tmp = accum_path + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join([header] + kept + new) + "\n")
    os.replace(tmp, accum_path)
    return len(kept), len(new)


def archive_cycle(openda_dir, end_day, paths):
    """Copy this cycle's per-run outputs to cycles/<end_day>/, since the next run overwrites them
    (result file, OpenDA log) or re-clones their dir (the members' wrapper logs). Each entry is a
    path, or (path, archive name) where basenames would collide. Missing files are skipped.
    Returns the archive dir."""
    dst = os.path.join(openda_dir, "cycles", _key(end_day))
    os.makedirs(dst, exist_ok=True)
    for p in paths:
        src, name = p if isinstance(p, tuple) else (p, os.path.basename(p))
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(dst, name))
    return dst


def commit_restart(openda_dir, restart_dir, end_day, identity, start_from, extra=None):
    """After a successful run: move the one restart OpenDA wrote into the chain as restart_<end_day>.

    Written to a temporary name first and moved into place, so a chain file is either complete or
    absent. Exactly one rst_*.zip must exist; zero or several is an error, not a guess. `extra` goes
    into the sidecar; run_openda records the cycle's exact start/end instants there, since the
    filename only carries the rounded day and the next cycle has to start at the exact one."""
    found = _openda_restarts(openda_dir, restart_dir)
    if len(found) != 1:
        raise RuntimeError(f"[restart] expected exactly one {OPENDA_GLOB} under {openda_dir} after the "
                           f"run, found {len(found)}: {[os.path.relpath(p, openda_dir) for p in found]}")
    os.makedirs(restart_dir, exist_ok=True)
    target = restart_path(restart_dir, end_day)
    tmp = target + ".tmp"
    shutil.move(found[0], tmp)
    os.replace(tmp, target)
    meta = {**identity, **(extra or {}), "end_day": float(end_day), "started_from": start_from or None,
            "openda_file": os.path.basename(found[0]),
            "committed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with open(_sidecar(target) + ".tmp", "w") as f:
        json.dump(meta, f, indent=1)
    os.replace(_sidecar(target) + ".tmp", _sidecar(target))
    logger.info(f"[restart] committed {os.path.basename(found[0])} -> {target}")
    return target
