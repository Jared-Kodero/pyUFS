"""Case directories: clearing what a segment rewrites and promoting RESTART to INPUT."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from fv3_state import CASE_SUBDIRS, FV3State


def configure_directories(state: FV3State) -> None:
    state.fix_src = Path(os.path.expandvars(state.fix_src)).expanduser().absolute()

    config_restart_dir(state)

    def _clear(path: Path) -> None:
        if not path.exists():
            return
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()

    if state.warm_start:
        # A resumed segment (case_continue.sh) clears nothing: HIST and RESTART
        # may hold the finished work of the failed segment.
        if not state.resume_run:
            _clear(state.restarts)
            _clear(state.hist)

    else:
        if any(state.output.glob("*.*_[0-9]*.nc")):
            raise RuntimeError(
                f"{state.output} holds regridded output of earlier segments, which a cold "
                + "start would delete. Run case_continue.sh to resume the case, or "
                + "remove the case directory to start over."
            )
        _clear(state.output)
        _clear(state.hist)
        _clear(state.restarts)

    if state.restart_no == 0:
        # A cold start writes INPUT afresh: from the generated ICs, or from an
        # external bundle copied in by fv3_external_ic. Without either, the
        # case's own INPUT holds the ICs and is kept.
        external = state.model_input_dir
        in_place = not state.generate_ic_data and (
            not external or Path(external).resolve() == state.case_dir.resolve()
        )
        if not in_place:
            _clear(state.input)
            _clear(state.ic_data / "INPUT")
            for archived_input in state.ic_data.glob("R*_INPUT"):
                _clear(archived_input)
        elif (state.input / "coupler.res").exists():
            # INPUT then holds a promoted restart: the coupler would start the
            # clock at its date while the atmosphere is cold started.
            raise RuntimeError(
                f"{state.input} holds a model restart (coupler.res) from earlier "
                + "segments; the cold-start inputs are archived in IC/INPUT. Restore "
                + "them to INPUT, set model_input_dir, or set generate_ic_data: true."
            )

    for name in CASE_SUBDIRS:
        state[name].mkdir(parents=True, exist_ok=True)


def config_restart_dir(state: FV3State) -> None:
    """
    Archive the previous INPUT directory and promote RESTART to INPUT
    for warm-start continuation runs.

    Archive naming convention:
    - restart_no == 1  -> IC/INPUT
    - restart_no >= 2  -> IC/RXX_INPUT, where XXX = restart_no - 1
    """

    if not state.warm_start or state.restart_no == 0:
        return

    archive_dir = state.ic_data
    archive_dir.mkdir(parents=True, exist_ok=True)

    prev_input_data = state.input
    prev_model_restart = state.restarts
    curr_input_data = state.case_dir / "INPUT"

    archive_index = state.restart_no - 1

    if archive_index == 0:
        prev_ic_data = archive_dir / "INPUT"
    else:
        prev_ic_data = archive_dir / f"R{archive_index:03d}_INPUT"

    # A resumed segment (case_continue.sh) whose failed attempt already promoted
    # its restart: INPUT holds it, and IC/R<n>_INPUT the input it replaced.
    if (
        state.resume_run
        and prev_ic_data.exists()
        and (curr_input_data / "coupler.res").exists()
    ):
        return

    if not prev_model_restart.exists() or not any(prev_model_restart.iterdir()):
        raise FileNotFoundError(
            f"Restart directory missing or empty: {prev_model_restart}"
        )

    if prev_ic_data.exists():
        raise FileExistsError(
            f"{prev_ic_data} already exists; restart counter inconsistent."
        )

    if not prev_input_data.exists():
        raise FileNotFoundError(
            f"Expected INPUT directory not found: {prev_input_data}"
        )

    # Archive previous INPUT
    prev_input_data.rename(prev_ic_data)

    # Promote RESTART -> INPUT
    prev_model_restart.rename(curr_input_data)

    relink_static_inputs(archive_dir / "INPUT", curr_input_data)


# Cold-start inputs that a warm start must not reuse: the initial conditions
# (replaced by RESTART) and the regional boundary files (relinked from
# state.bc_data by fv3_regional_bc.link_bc_to_input).
COLD_START_ONLY = ("gfs_data", "sfc_data", "gfs_bndy")


def relink_static_inputs(initial_input: Path, input_dir: Path) -> None:
    """Link the static inputs of the cold-start INPUT into a promoted INPUT.

    RESTART holds only the model state. The files the model also reads at a
    warm start (oro_data*, the GSL oro_data_ls/ss tiles, grid and mosaic
    links, gfs_ctrl.nc for regional boundaries, fix-file links) live in the
    cold-start INPUT, archived as IC/INPUT. Without them the physics sets the
    orographic fields to zero (FV3GFS_io.F90, sfc_prop_restart_read). Files
    already provided by RESTART are kept.

    Symbolic links are copied verbatim: INPUT and IC/INPUT links are relative
    to the original INPUT directory, which the promoted INPUT replaces.
    Regular files are linked to their archived copy.
    """
    if not initial_input.exists():
        return

    for f in sorted(initial_input.iterdir()):
        if f.name.startswith(COLD_START_ONLY):
            continue

        target = input_dir / f.name
        if target.exists() or target.is_symlink():
            continue

        if f.is_symlink():
            target.symlink_to(os.readlink(f))
        else:
            target.symlink_to(os.path.relpath(f, start=input_dir))
