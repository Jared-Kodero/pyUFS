from __future__ import annotations

import os
import shutil
from pathlib import Path

import fv3_plugins
from fv3_diag_files import update_table_files
from fv3_fixed_files import update_fixed_files
from fv3_namelists import restart_config
from fv3_paths import configure_directories
from fv3_regional_bc import link_bc_to_input
from fv3_runscripts import gen_shield_run_sh
from fv3_state import (
    load_fv3_state,
    log,
    record_segment_start,
    save_fv3_state,
    state,
)
from fv3_utils import (
    FlowListDumper,
    dump_yaml,
    hours_since,
    open_yaml,
    require_minimum_cpus,
    runtime_env_vars,
)


def _load_restart_state() -> None:
    require_minimum_cpus()

    runtime_env = runtime_env_vars()
    restart_index = int(runtime_env["resubmit_idx"])

    if restart_index <= 0:
        raise RuntimeError(
            "Restart driver requires CASE_RESUBMIT_INDEX to be greater than zero."
        )

    load_fv3_state()

    state.update(runtime_env)

    state.restart_no = restart_index
    state.resubmit_idx = restart_index
    state.total_restarts = state.resubmit + 1
    state.warm_start = True

    if not 0 <= state.resubmit_idx <= state.resubmit:
        raise ValueError(
            f"Invalid resubmit state: {state.resubmit_idx=} {state.resubmit=}"
        )

    state.update(configure_directories(state))
    record_segment_start()


def restart_driver() -> None:
    _load_restart_state()
    log.info("Starting restart preprocessing")

    if state.resume_run:  # set by case_continue.sh for the segment it resumes
        log.info(
            "Resuming %s at segment %d (%d segments in total)",
            state.case_name,
            state.restart_no,
            state.total_restarts,
        )

    for file in state.case_dir.glob("*.out"):
        file.unlink()

    restart_config()
    if state.plugins:
        log.info("Applying plugins: %s", ", ".join(state.plugins))
    fv3_plugins.apply_plugins()
    update_fixed_files()
    log.info("Staging diag, field and data tables")
    update_table_files()

    # Promoting RESTART to INPUT drops the previous segment's boundary links, so
    # relink the full sequence from state.bc_data (no-op for non-regional grids).
    link_bc_to_input()

    gen_shield_run_sh()

    state.resume_run = False  # applies to this segment only
    hours = hours_since(os.environ["SESSION_START_TIME"])
    state.preprocess_hours[state.restart_no] = round(hours, 2)
    save_fv3_state()
    log.info("Restart preprocessing finished in %.2f h", hours)


def stage_restart(restart_dir: Path, state_file: Path) -> None:
    """Continue the archived case in the freshly preprocessed case directory.

    The preprocess has rebuilt the grid, orography and initial conditions. The
    archived state.yaml is installed with the values that follow from the
    current run_config.yaml (resubmit and the run length) and the restart files
    are copied to RESTART, which the restart driver promotes to INPUT.
    """
    log.info("Staging restart files from %s", restart_dir)
    restart_files = Path(restart_dir) / "RESTART"
    if not (restart_files / "coupler.res").exists():
        raise FileNotFoundError(f"{restart_files / 'coupler.res'} not found")

    data = open_yaml(state_file)
    for key in (
        "resubmit",
        "total_run_hours",
        "forecast_length",
        "run_config_includes",
        "plugins_config_includes",
    ):
        data[key] = state[key]
    dump_yaml(
        data,
        Path(state.case_dir) / "state.yaml",
        Dumper=FlowListDumper,
        default_flow_style=None,
        width=float("inf"),
    )

    shutil.copytree(restart_files, state.restarts, dirs_exist_ok=True)

    # From the second restart the driver relinks the static inputs from IC/INPUT,
    # the cold-start INPUT, which it would otherwise archive as IC/R<n>_INPUT.
    if int(os.environ["CASE_RESUBMIT_INDEX"]) >= 2:
        shutil.move(state.input, Path(state.ic_data) / "INPUT")
        Path(state.input).mkdir()
