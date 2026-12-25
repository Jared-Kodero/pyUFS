"""Finish a case after the regrid of its last segment: archive and run summary.

Run by launchers/stage.sh finalize once per segment; every segment but the last
returns at once. Everything it needs is in state.yaml, which the regrid step has
just saved, plus a few variables of the job environment:

    CASE_RUN_START_TIME   epoch seconds of the first job of the case
    CASE_DATA_SYMLINK     ``run`` or ``memNN`` link, pointed at the archive

The driver log of the job (CASE_LOG_FILE) is copied to the archive last, so that
it holds the run summary.
"""

from __future__ import annotations

import logging
import os
import shutil
import tarfile
import time
from pathlib import Path

from fv3_scheduler import scheduler
from fv3_state import load_fv3_state, setup_logging
from fv3_utils import SURFACE_TOOLS, parse_datetime

log = logging.getLogger("FINALIZE")


def point_link(link: Path, target: Path) -> None:
    """Point ``link`` at ``target``, replacing an existing link (ln -sfn)."""
    tmp = link.with_name(f"{link.name}.tmp")
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(target)
    os.replace(tmp, link)


def clear_output(case_dir: Path, archive_dir: Path) -> None:
    """Remove the netCDF files of OUTPUT once their archived copies are in place."""
    for nc_file in (case_dir / "OUTPUT").glob("*.nc"):
        copy = archive_dir / nc_file.name
        if not copy.is_file() or copy.stat().st_size != nc_file.stat().st_size:
            raise RuntimeError(
                f"Archived copy of {nc_file} missing or incomplete; OUTPUT kept"
            )
        nc_file.unlink()


def archive_case(case_dir: Path, archive_dir: Path, submit_dir: Path) -> None:
    """Copy the results of a finished case to ``archive_dir``.

    Only the final restart, state.yaml, run_config.yaml and the surface tool
    configs are kept in restart.tar.gz; the grid, orography and ICs are rebuilt
    from them (case_continue.sh --restart-dir). run_config.yaml is the copy taken
    at the cold start and is also placed beside the archive.
    """
    archive_dir.mkdir(parents=True, exist_ok=True)

    for nc_file in (case_dir / "OUTPUT").glob("*.nc"):
        shutil.copy2(nc_file, archive_dir)
    shutil.copy2(case_dir / "state.yaml", archive_dir)

    tool_configs = [
        f"{name}.yaml" for name in SURFACE_TOOLS if (case_dir / f"{name}.yaml").exists()
    ]
    if (case_dir / "plugins.yaml").exists():
        tool_configs.append("plugins.yaml")
    for name in tool_configs:
        shutil.copy2(case_dir / name, archive_dir)

    for name in ("shield", "regrid"):
        archived = archive_dir / f"{name}_log"
        archived.mkdir(exist_ok=True)
        if (case_dir / "LOGS" / name).is_dir():
            shutil.copytree(case_dir / "LOGS" / name, archived, dirs_exist_ok=True)

    # A case started before the cold-start copy existed has none yet.
    if not (case_dir / "run_config.yaml").exists():
        shutil.copy2(submit_dir / "run_config.yaml", case_dir)
    shutil.copy2(case_dir / "run_config.yaml", archive_dir)
    # Level 1: restart files are netCDF, which compress little for the time spent.
    with tarfile.open(archive_dir / "restart.tar.gz", "w:gz", compresslevel=1) as tar:
        for name in ("RESTART", "state.yaml", "run_config.yaml", *tool_configs):
            tar.add(case_dir / name, arcname=name)


def finalize_run() -> None:
    state = load_fv3_state()

    if state.restart_no != state.total_restarts - 1:
        return

    case_dir = Path(state.case_dir)
    archive = bool(state.archive_data)
    archive_dir = Path(state.archive_dir) if state.archive_dir else None

    if archive:
        archive_case(case_dir, archive_dir, Path(state.submit_dir))
        point_link(Path(os.environ["CASE_DATA_SYMLINK"]), archive_dir)
        clear_output(case_dir, archive_dir)

    # Segment times are recorded by the regrid step, so this excludes the archive.
    walltime = sum(h for h in state.used_walltime if h is not None)
    taken = (time.time() - int(os.environ["CASE_RUN_START_TIME"])) / 3600
    # Only segments with a timed SHiELD run enter the mean SYPD.
    timed = [i for i, h in enumerate(state.shield_run_hours) if h]
    shield = sum(state.shield_run_hours[i] for i in timed)
    shield_days = sum(
        (
            parse_datetime(state.model_end_time[i], cycle=False)
            - parse_datetime(state.model_start_time[i], cycle=False)
        ).total_seconds()
        / 86400
        for i in timed
    )
    name = scheduler.get_jobname() or state.case_name

    cores = state.n_cpus * state.n_cpus_per_task  # allocated (CPMIP)
    log.info("Case completed: %s", name)
    log.info("Segments: %s", state.total_restarts)
    if shield:
        sypd = shield_days / 365 / (shield / 24)
        log.info("Simulated years per day: %.1f", sypd)
        log.info("Core-hours per simulated year: %.0f", 24 * cores / sypd)
    log.info("Walltime: %.2f h", walltime)
    log.info("Elapsed: %.2f h", taken)
    log.info("Core-hours: %.0f", cores * walltime)
    if archive:
        log.info("Archived to: %s", archive_dir)
        # CASE_LOG_FILE is relative to the submission directory.
        shutil.copy2(Path(state.submit_dir) / os.environ["CASE_LOG_FILE"], archive_dir)


if __name__ == "__main__":
    setup_logging()
    finalize_run()
