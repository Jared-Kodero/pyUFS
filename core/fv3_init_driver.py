from __future__ import annotations

import os
from pathlib import Path

import fv3_plugins
import pandas as pd
from chgres_cube import run_chgres_cube
from cpld_gridgen import gridgen_res, run_cpld_gridgen
from fv3_diag_files import update_table_files
from fv3_driver_grid import run_driver
from fv3_ensemble_driver import ensemble_config
from fv3_external_ic import init_external_ic
from fv3_fixed_files import update_fixed_files
from fv3_ic_data import preprocess_only, validate_ic_grib_files
from fv3_namelists import create_namelists
from fv3_nesting import get_centers, nest_info, validate_nests
from fv3_paths import CONTAINER_UFS_BIN_DIR, configure_directories, paths
from fv3_pes_config import calc_cpu_alloc, get_grid_info
from fv3_plot_grid import plot_grid
from fv3_regional_bc import BC_INTERVAL_HOURS
from fv3_restart_driver import restart_driver, stage_restart
from fv3_runscripts import gen_shield_run_sh
from fv3_runtime import log, log_release
from fv3_state import (
    record_segment_start,
    save_fv3_state,
    state,
)
from fv3_utils import (
    SURFACE_TOOLS,
    cres_to_deg,
    dump_yaml,
    format_forecast_length,
    hours_since,
    load_config,
    load_tool_config,
    parse_datetime,
    parse_resolution,
    require_minimum_cpus,
    runtime_env_vars,
    segment_hours,
    to_list,
)
from global_cycle_driver import GLOBAL_GTYPES, run_surface_cycle
from release import resolve_release

# Files the user may supply; logged with their full path when set.
USER_FILES = {
    "ims_snow_file": "IMS snow file",
    "ims_ice_file": "IMS ice file",
    "five_min_ice_file": "Five-minute ice file",
    "global_cycle_sst_file": "Global cycle SST file",
    "global_cycle_ice_file": "Global cycle ice file",
    "global_cycle_snow_file": "Global cycle snow file",
}


def _log_initial_state(
    plugins_path: Path | None, tool_configs: dict[str, dict]
) -> None:
    if state.generate_ic_data:
        mode = "cold start, generating grid and initial conditions"
    elif state.model_input_dir:
        mode = "cold start, grid and initial conditions from model_input_dir"
    else:
        mode = "cold start, grid and initial conditions from the case directory"
    if state.preprocess_only:
        mode += ", preprocess only"

    log.info("Case: %s", os.getenv("SLURM_JOB_NAME") or state.case_name)
    log.info("Description: %s", state.description)
    log.info("Mode: %s", mode)
    if state.ensemble_run:
        log.info("Ensemble member: %s", f"{state.ensemble_id}/{state.n_ensembles}")

    log.info("Configuration file: %s", state.run_config)
    log.info("Included files: %s", ", ".join(state.run_config_includes) or "none")
    log.info("Plugins file: %s", plugins_path or "none")
    # Labels end in file, directory or executable; files, then directories, then executables.
    log.info("Submit directory: %s", state.submit_dir)
    log.info("Case directory: %s", state.case_dir)
    log.info("Logs directory: %s", state.logs)
    if state.archive_data:
        log.info("Archive directory: %s", state.archive_dir)
    else:
        log.info("Archive directory: none (archive_data is false)")
    log.info("Model input directory: %s", state.model_input_dir or "none")
    log.info("Fix directory: %s", state.fix_src)
    if state.preprocess_use_container:
        log.info("UFS_UTILS directory: %s", f"container image ({state.ufs_bin_dir})")
    else:
        log.info("UFS_UTILS directory: %s", state.ufs_bin_dir)
    if state.shield_use_container:
        log.info("SHiELD executable: container image (SHiELD)")
    else:
        log.info("SHiELD executable: %s", state.shield_exe)
    log.info("Python executable: %s", state.python)
    settings = {k: v for cfg in tool_configs.values() for k, v in cfg.items()}
    for key, label in USER_FILES.items():
        if settings.get(key):
            path = Path(settings[key])
            modified = pd.Timestamp(path.stat().st_mtime, unit="s")
            log.info("%s: %s", label, f"{path} ({modified:%Y-%m-%d})")

    log.info(
        "Job: %s",
        f"partition {state.partition}, {state.n_nodes} nodes, {state.n_cpus} tasks, "
        + f"{state.n_cpus_per_task} CPU per task, walltime {state.walltime} h",
    )
    log.info(
        "Grid: %s",
        f"{state.gtype}, C{state.c_res} ({state.res_km[0]:.2f} km), {state.levels} levels",
    )
    if state.gtype == "nest":
        for message in nest_info:
            log.info(message)
        log.info("Number of nests: %s", state.n_nests)
        log.info("Refinement ratio: %s", state.refine_ratio)
    if state.gtype != "uniform":
        log.info("Target: %s", f"lon {state.target_lon}, lat {state.target_lat}")

    cycle = state.init_datetime - pd.Timedelta(hours=state.forecast_hour)
    log.info("IC cycle: %s", f"{cycle:%Y-%m-%d %HZ} (f{state.forecast_hour:03d})")
    log.info("Model start: %s", f"{state.init_datetime:%Y-%m-%d %HZ}")
    end = parse_datetime(state.model_end_time[-1], cycle=False)
    log.info(
        "Segments: %s",
        f"{state.total_restarts} x {state.run_length} {state.run_length_units}, "
        + f"total {state.forecast_length}, ending {end:%Y-%m-%d %HZ}",
    )


def validate_pyufs_options() -> dict[str, dict]:
    """Check ic_grib_files and load the config of each enabled surface tool.

    A <tool>.yaml in the submit directory is used; without one, a --restart-dir
    case uses the <tool>.yaml unpacked there from restart.tar.gz.
    Returns {tool: settings}, with file paths expanded and checked.
    """
    validate_ic_grib_files()
    submit_dir = Path(paths["submit_dir"])
    config_dir = Path(paths["configs"])
    restart_dir = os.environ.get("CASE_RESTART_DIR")
    configs = {}
    for name in SURFACE_TOOLS:
        if not state[f"run_{name}"]:
            continue
        source = submit_dir
        if restart_dir and not (submit_dir / f"{name}.yaml").exists():
            source = Path(restart_dir)
        configs[name] = load_tool_config(name, source, config_dir)
    # (tool, its required keys, the global_cycle input it builds)
    for name, needs, output in (
        ("emcsfc_snow", ("ims_snow_file",), "global_cycle_snow_file"),
        (
            "emcsfc_ice_blend",
            ("ims_ice_file", "five_min_ice_file"),
            "global_cycle_ice_file",
        ),
    ):
        if name not in configs:
            continue
        if "global_cycle" not in configs:
            raise ValueError(
                f"run_{name} builds a global_cycle input; set run_global_cycle"
            )
        for key in needs:
            if not configs[name][key]:
                raise ValueError(f"run_{name} requires {key} in {name}.yaml")
        if configs["global_cycle"][output]:
            raise ValueError(
                f"run_{name} would replace {output}; unset it in global_cycle.yaml"
            )
    for name, config in configs.items():
        for key, value in config.items():
            if not key.endswith("_file") or not value:
                continue
            path = Path(os.path.expandvars(str(value))).expanduser().resolve()
            if not path.exists():
                raise FileNotFoundError(f"{name}.yaml: {key} not found: {path}")
            config[key] = str(path)
    for name in ("global_cycle", "cpld_gridgen"):
        if name in configs and state.gtype not in GLOBAL_GTYPES:
            raise ValueError(f"run_{name} supports gtype {', '.join(GLOBAL_GTYPES)}")
    if "cpld_gridgen" in configs:
        res = gridgen_res(configs["cpld_gridgen"]["cpld_gridgen_res"])
        configs["cpld_gridgen"]["cpld_gridgen_res"] = res
    return configs


def _load_initial_state() -> None:

    release = log_release()
    runtime_env = runtime_env_vars()
    runtime_config_path = Path(paths["submit_dir"]) / "run_config.yaml"
    run_config_includes: list[str] = []
    merged_config = load_config(
        runtime_config_path,
        includes=run_config_includes,
        defaults=Path(paths["configs"]) / "run_config.yaml",
    )
    merged_config["shield_release"] = resolve_release(
        merged_config.get("shield_release")
    )

    plugins_file = merged_config.pop("plugins_config", None)
    plugins_path = None
    state.clear()
    state.update(release)
    state.update(merged_config)
    state.run_config_includes = run_config_includes
    state.update(runtime_env)
    # case_submit.py (release.resolve_runtime) checked the native paths. The use_container
    # switches alone choose the mode; the path of a containerized side is ignored.
    state.shield_exe = (
        None if state.shield_use_container else os.path.expandvars(state.shield_exe)
    )
    _ufs_bin_dir = (
        CONTAINER_UFS_BIN_DIR if state.preprocess_use_container else state.ufs_bin_dir
    )
    state.ufs_bin_dir = Path(os.path.expandvars(str(_ufs_bin_dir)))

    for key in ("init_datetime", "run_length"):
        if state[key] is None:
            raise ValueError(f"run_config.yaml must set {key}")
    state.case_description = state.get("description", "")
    description = [state.init_datetime, state.case_name]
    state.description = "_".join(str(value).upper() for value in description if value)
    # init_datetime names the source cycle; the ICs are its forecast_hour
    # forecast, so the model clock (coupler_nml current_date, the chgres_cube
    # date and the regional boundary hours) starts forecast_hour hours later.
    state.forecast_hour = int(state.forecast_hour or 0)
    if state.forecast_hour < 0:
        raise ValueError(f"forecast_hour must be >= 0, got {state.forecast_hour}")
    state.init_datetime = parse_datetime(state.init_datetime) + pd.Timedelta(
        hours=state.forecast_hour
    )
    state.run_config = runtime_config_path
    state.c_res = parse_resolution(state.c_res)
    if plugins_file:
        plugins_path = (Path(os.path.expandvars(plugins_file)).expanduser()).resolve()
        plugins_config_includes: list[str] = []
        # Validates the plugins, so a bad setting fails before grid and IC generation
        state.plugins = fv3_plugins.load(plugins_path, plugins_config_includes)
        state.plugins_config_includes = plugins_config_includes
    tool_configs = validate_pyufs_options() if state.generate_ic_data else {}
    state.warm_start = False
    state.restart_no = 0
    state.resubmit_idx = 0
    state.total_restarts = state.resubmit + 1
    state.merged_files = []

    state.total_run_hours = sum(
        segment_hours(
            state.init_datetime,
            state.run_length,
            state.run_length_units,
            state.total_restarts,
        )
    )
    state.forecast_length = format_forecast_length(state.total_run_hours)
    record_segment_start()

    state.update(configure_directories(state))
    if state.generate_ic_data:
        # Resolved settings, read by the surface tools and archived with the case
        for name in SURFACE_TOOLS:
            (state.case_dir / f"{name}.yaml").unlink(missing_ok=True)
        for name, config in tool_configs.items():
            dump_yaml(config, state.case_dir / f"{name}.yaml")
    refine_ratio = state.refine_ratio
    state.refine_ratio = to_list(refine_ratio)

    if len(state.refine_ratio) == 1:
        state.res_km = [cres_to_deg(state.c_res).km]
    else:
        state.res_km = [0.0] * (len(state.refine_ratio) + 1)
        state.res_km[0] = cres_to_deg(state.c_res).km

    if state.gtype == "nest":
        state.n_nests = len(state.refine_ratio)
        # With external ICs the nest layout comes from the bundle
        # (fv3_external_ic), so the case's own boxes are not used.
        if state.generate_ic_data:
            validate_nests(state)
    else:
        state.n_nests = 0
        # A regional_gfdl domain is refined from its parent tile; other
        # non-nested grids have no refinement.
        state.refine_ratio = (
            int(state.refine_ratio[0]) if state.gtype == "regional_gfdl" else 1
        )

        # The model reads the boundary grid and orography under the fixed names
        # grid.tile7.halo4.nc and oro_data.tile7.halo4.nc (fv_regional_bc.F90),
        # which a halo of 3 rows produces.
        if state.gtype in ("regional_gfdl", "regional_esg") and state.halo != 3:
            raise ValueError(f"Regional grids require halo: 3, got {state.halo}")

        # A regional restart reads the boundary file of its start hour
        # (fv_regional_bc.F90: bc_hour = nint(current_time / 3600)), and
        # boundary files exist every BC_INTERVAL_HOURS.
        if state.gtype in ("regional_gfdl", "regional_esg"):
            hours = segment_hours(
                state.init_datetime,
                state.run_length,
                state.run_length_units,
                state.total_restarts,
            )
            if state.forecast_hour % BC_INTERVAL_HOURS:
                raise ValueError(
                    "Regional runs need forecast_hour to be a multiple of "
                    + f"{BC_INTERVAL_HOURS} h (boundary file interval); "
                    + f"got {state.forecast_hour}"
                )
            starts = [sum(hours[:i]) for i in range(1, len(hours))]
            if any(h % BC_INTERVAL_HOURS for h in starts):
                raise ValueError(
                    "Regional restart segments must start on multiples of "
                    + f"{BC_INTERVAL_HOURS} h (boundary file interval); "
                    + f"segments start at {starts} h"
                )

        if state.gtype == "regional_gfdl" and state.generate_ic_data:
            # A regional_gfdl domain is carved from tile 6 like a single
            # length-1 nest. The bounding box is coerced to length-1 lists so
            # get_nest_indices consumes it as nested runs do, and the cube is
            # centred on it as for nests, so the box lies inside tile 6. The
            # domain is standalone in the model, so n_nests stays 0 and no
            # fv_nest_nml is written. regional_esg is defined by idim, jdim,
            # delx and dely and does not use the box.
            for key in ("lon_min", "lon_max", "lat_min", "lat_max"):
                state[key] = to_list(state[key])
            bounds = state.lon_min + state.lon_max + state.lat_min + state.lat_max
            if len(bounds) != 4 or any(v is None for v in bounds):
                raise ValueError(
                    "regional_gfdl requires one bounding box: set lon_min, lon_max, "
                    + "lat_min and lat_max in run_config.yaml."
                )
            get_centers(state)

    available_cpus = require_minimum_cpus()
    if available_cpus < 32 and not os.environ.get("CASE_MEMORY_FLAG"):
        state.preprocess_dask_scheduler = "synchronous"
    else:
        state.preprocess_dask_scheduler = "processes"

    _log_initial_state(plugins_path, tool_configs)


def init_driver() -> None:
    _load_initial_state()

    restart_dir = os.environ.get("CASE_RESTART_DIR")
    restart_state = os.environ.get("CASE_RESTART_STATE")

    if not state.generate_ic_data:
        init_external_ic()
    else:
        log.info("Generating grid and initial conditions")

        run_driver(
            c_res=state.c_res,
            gtype=state.gtype,
            add_lake=state.add_lake,
            lake_cutoff=state.lake_cutoff,
            make_gsl_orog=state.make_gsl_orog,
            stretch_factor=state.stretch_factor,
            target_lon=state.target_lon,
            target_lat=state.target_lat,
            refine_ratio=state.refine_ratio,
            istart_nest=state.istart_nest,
            jstart_nest=state.jstart_nest,
            iend_nest=state.iend_nest,
            jend_nest=state.jend_nest,
            parent_tile=state.parent_tile,
            lon_min=state.lon_min,
            lon_max=state.lon_max,
            lat_min=state.lat_min,
            lat_max=state.lat_max,
            n_nests=state.n_nests,
            halo=state.halo,
            idim=state.idim,
            jdim=state.jdim,
            delx=state.delx,
            dely=state.dely,
            orog_dir=state.fix_src / "orog",
            tmp=state.tmp,
            exe_dir=state.ufs_bin_dir,
            fix_dir=state.fix_src,
        )

        get_grid_info(state.tmp / "grid")
        run_chgres_cube()
        run_surface_cycle()
        run_cpld_gridgen()
        ensemble_config()
        log.info("Plotting grid")
        plot_grid()

        log.info("Generated grid and initial conditions")
        if state.preprocess_only:
            preprocess_only()
            save_fv3_state()
            return

    log.info("Computing domain decomposition")
    calc_cpu_alloc(state.grid)
    create_namelists()
    if state.plugins:
        log.info("Applying plugins: %s", ", ".join(state.plugins))
    fv3_plugins.apply_plugins()
    log.info("Staging diag, field and data tables")
    update_table_files()
    update_fixed_files()
    gen_shield_run_sh()

    hours = hours_since(os.environ["SESSION_START_TIME"])
    state.preprocess_hours[0] = round(hours, 2)
    save_fv3_state()
    log.info(
        "Time step: %s",
        f"dt_atmos {state.dt_atmos} s, k_split {','.join(map(str, state.k_split))}, "
        + f"n_split {','.join(map(str, state.n_split))}",
    )
    log.info(
        "Decomposition: %s",
        f"{state.total_pes} PEs, layout {', '.join(f'{x}x{y}' for x, y in state.layout)}, "
        + f"io_layout {', '.join(f'{x}x{y}' for x, y in state.io_layout)}, "
        + f"blocksize {','.join(map(str, state.blocksize))}",
    )
    log.info("Preprocessing finished in %.2f h", hours)

    if restart_dir:
        stage_restart(Path(restart_dir), Path(restart_state))
        restart_driver()
