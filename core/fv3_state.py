import dataclasses
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from fv3_paths import case_paths, paths
from fv3_utils import (
    FlowListDumper,
    dump_yaml,
    open_yaml,
    parse_datetime,
    parse_resolution,
    segment_hours,
)

log_format = "%(asctime)s - %(name)-10s - %(levelname)-7s - %(message)s"


def setup_logging() -> None:
    """Configure the root logger of the workflow processes.

    Times are UTC, marked Z. Called by the entry points (driver.py, fv3_regrid.py,
    fv3_finalize_run.py, fv3_shield_hook.py), not
    at import, so importing a module never replaces the handlers of the importing
    program.
    """
    logging.Formatter.converter = time.gmtime  # log times in UTC
    logging.basicConfig(
        format=log_format,
        datefmt="%Y-%m-%d %H:%M:%SZ",
        level=logging.INFO,
        handlers=[logging.StreamHandler()],
        force=True,
    )
    # pyshp logs an INFO line for each Natural Earth file without a trailing .dbf EOF byte.
    logging.getLogger("shapefile").setLevel(logging.WARNING)


log = logging.getLogger("PREPROCESS")

# Fields stored as pathlib.Path. Strings assigned to them, for example from
# state.yaml, are converted on assignment.
PATH_FIELDS = frozenset(
    {
        "fix_src",
        "ufs_bin_dir",
        "submit_dir",
        "case_dir",
        "archive_dir",
        "pyufs",
        "configs",
        "tmp",
        "hist",
        "grid",
        "logs",
        "fix",
        "input",
        "output",
        "restarts",
        "ic_data",
        "bc_data",
        "run_config",
        "model_input_dir",
    }
)


@dataclass
class FV3State:
    """Run state shared by the preprocessing, model and regridding stages.

    Every key is a declared field. Assigning an undeclared key raises, so a
    misspelled key fails at the point of use instead of reading as None.

    Fields in the configuration group default to None; their default values
    are defined once, in config/run_config.yaml, and merged by the init
    driver. The remaining fields are derived during the run and carry typed
    defaults. Mapping-style access (state["key"], get, update, items) is kept
    for the existing call sites.
    """

    # --- Configuration (config/run_config.yaml, same sections and order) ---
    # 0. Job environment
    fix_src: Path | None = None
    case_root: str | None = None
    archive_root: str | None = None
    archive_subdir: str | None = None
    shield_use_container: bool = False  # run SHiELD from shield_image (single node)
    preprocess_use_container: bool = False  # run UFS_UTILS from preprocess_image
    ufs_bin_dir: Path | None = None  # UFS_UTILS executables
    shield_image: str | None = None
    preprocess_image: str | None = None
    containers_root: str | None = None
    container_bindpath: list[str] | None = None
    modules: list[str] | None = None
    shield_release: str | None = None
    shield_exe: str | None = None
    # 1. SLURM submission
    constraint_node: str | None = None
    exclusive_node: bool | None = None
    walltime: int | None = None
    n_nodes: int | None = None
    n_cpus: int | None = None
    partition: str | None = None
    n_cpus_per_task: int | None = None
    job_mem_gb: int | None = None
    sbatch_options: str | None = None
    logfile: str | None = None
    # 2. Case metadata and diagnostics
    case_name: str | None = None
    description: str | None = None
    fv3_debug: bool | None = None
    archive_data: bool | None = None
    merge_freq: int = -1  # -1: merge at end; 0: no merging; n: every n segments
    use_modern_diag: bool | None = None
    pack_output: bool | None = None
    diagnostic_interval_hours: int | None = None
    fv3_print_freq: int | None = None
    # 3. Execution control
    init_datetime: pd.Timestamp | None = None  # model start
    run_length: int | None = None
    run_length_units: str | None = None
    # The source cycle is init_datetime - forecast_hour.
    forecast_hour: int | None = None
    resubmit: int | None = None
    # 4. Ensembles
    ensemble_run: bool | None = None
    n_ensembles: int | None = None
    skip_ensembles: list[int] | int | None = None
    run_ensembles: list[int] | int | None = None
    # 5. Initial conditions and preprocessing
    model_input_dir: Path | None = None
    generate_ic_data: bool | None = None
    # GRIB2 source files for chgres_cube by model, {"GFS": path(s), "HRRR": path(s)};
    # globs allowed. A listed model is read from these files, not downloaded.
    ic_grib_files: dict[str, list[str] | str] | None = None
    preprocess_only: bool | None = None
    preprocess_grid_only: bool | None = None
    preprocess_orog_only: bool | None = None
    # 5a. Surface analyses and coupled grids; settings in <tool>.yaml
    run_global_cycle: bool | None = None
    run_emcsfc_snow: bool | None = None
    run_emcsfc_ice_blend: bool | None = None
    run_cpld_gridgen: bool | None = None
    # 6. Horizontal grid
    c_res: int | None = None
    gtype: str | None = None
    target_lon: float | None = None
    target_lat: float | None = None
    stretch_factor: float | None = None
    # 6a. Nested grids (gtype: nest)
    refine_ratio: list[int] | int | None = None
    parent_tile: list[int] | int | None = None
    halo: int | None = None
    lon_min: list[float] | float | None = None
    lon_max: list[float] | float | None = None
    lat_min: list[float] | float | None = None
    lat_max: list[float] | float | None = None
    # 6b. Regional ESG grids (gtype: regional_esg)
    idim: int | None = None
    jdim: int | None = None
    delx: float | None = None
    dely: float | None = None
    # 7. Vertical grid and physics
    levels: int | None = None
    do_deep: bool | None = None
    # 8. Time stepping
    dt_atmos: int | None = None
    dt_cpld: int | None = None
    k_split: list[int] | None = None
    n_split: list[int] | None = None
    # 9. Surface and orography
    lake_cutoff: float | None = None
    add_lake: bool | None = None
    make_gsl_orog: bool | None = None
    # 10. Plugins: {plugin name: settings} from the plugins file
    plugins: dict[str, dict] = field(default_factory=dict)

    # --- Set once at the cold start ---
    # Provenance
    pyufs_branch: str | None = None
    ufs_utils_version: str | None = None
    python_version: str | None = None
    # Resolved paths of the files included by run_config.yaml and by the plugins
    # file, in the order they were read; set at the cold start
    run_config_includes: list[str] = field(default_factory=list)
    plugins_config_includes: list[str] = field(default_factory=list)
    # Case
    case_description: str = ""
    ensemble_seed: int = 0  # seed of the ensemble perturbation, from the checksum
    total_run_hours: int = 0
    forecast_length: str = ""
    # Grid geometry and nesting
    res_km: list[float] = field(default_factory=list)
    n_nests: int = 0
    nest_type: str | None = None
    istart_nest: list[int] = field(default_factory=list)
    iend_nest: list[int] = field(default_factory=list)
    jstart_nest: list[int] = field(default_factory=list)
    jend_nest: list[int] = field(default_factory=list)
    nest_ioffsets: list[int] = field(default_factory=list)
    nest_joffsets: list[int] = field(default_factory=list)
    # Decomposition
    ngrid_cells: list[int] = field(default_factory=list)
    ntiles: list[int] = field(default_factory=list)
    npx: list[int] = field(default_factory=list)
    npy: list[int] = field(default_factory=list)
    layout: list[list[int]] = field(default_factory=list)
    io_layout: list[list[int]] = field(default_factory=list)
    blocksize: list[int] = field(default_factory=list)
    grid_pes: list[int] = field(default_factory=list)
    total_pes: int = 0

    # Model supplying each field group per domain, in the order of ic_domains
    # ("global", "nest02", ..., or "regional"); None when a group was not
    # converted. Set by chgres_cube.run_chgres when ICs are generated.
    ic_domains: list[str] = field(default_factory=list)
    ic_source_atm: list[str | None] = field(default_factory=list)
    ic_source_sfc: list[str | None] = field(default_factory=list)
    ic_source_nst: list[str | None] = field(default_factory=list)

    # --- Job environment (fv3_utils.runtime_env_vars) ---
    multi_node: bool = False
    ensemble_id: int = 0
    resubmit_idx: int = 0
    # Set by case_continue.sh for the one segment it resumes; never saved as True.
    resume_run: bool = False
    # Preprocessing node, set at the cold start.
    preprocess_dask_scheduler: str | None = None

    # --- Progress, updated every segment ---
    restart_no: int = 0
    total_restarts: int = 1  # resubmit + 1, which a restart may raise
    warm_start: bool = False
    shield_start_time: float | None = None  # epoch s of the current SHiELD run
    # Merged output files already finalized by the regridder, by file name.
    merged_files: list[str] = field(default_factory=list)
    # Diag_table file handles (streams) of the current segment, set when staged.
    diag_handles: list[str] = field(default_factory=list)
    # Segments: index = segment, latest attempt; None until reached
    job_id: list[int | None] = field(default_factory=list)
    attempt: list[int | None] = field(default_factory=list)
    start_time: list[str | None] = field(default_factory=list)  # wall clock, UTC
    model_start_time: list[str | None] = field(default_factory=list)
    model_end_time: list[str | None] = field(default_factory=list)
    exit_code: list[int | None] = field(default_factory=list)  # SHiELD
    preprocess_hours: list[float | None] = field(default_factory=list)
    shield_run_hours: list[float | None] = field(default_factory=list)
    regrid_hours: list[float | None] = field(default_factory=list)
    used_walltime: list[float | None] = field(default_factory=list)  # job hours
    sypd: list[float | None] = field(default_factory=list)

    # --- Case paths (fv3_paths), not configuration ---
    pyufs: Path | None = None  # derived: the checkout containing this file
    run_config: Path | None = None
    submit_dir: Path | None = None
    case_dir: Path | None = None
    archive_dir: Path | None = None
    configs: Path | None = None
    tmp: Path | None = None
    hist: Path | None = None
    grid: Path | None = None
    logs: Path | None = None
    fix: Path | None = None
    python: Path | None = None
    input: Path | None = None
    output: Path | None = None
    restarts: Path | None = None
    ic_data: Path | None = None
    bc_data: Path | None = None

    # --- Field access ---------------------------------------------------------

    def __setattr__(self, name: str, value: Any) -> None:
        if name not in _FIELD_NAMES:
            raise AttributeError(f"FV3State has no field {name!r}")
        if name in PATH_FIELDS and isinstance(value, str) and not value.strip():
            value = None
        if name in PATH_FIELDS and value is not None and not isinstance(value, Path):
            value = Path(value)
        object.__setattr__(self, name, value)

    def __getitem__(self, name: str) -> Any:
        if name not in _FIELD_NAMES:
            raise KeyError(name)
        return getattr(self, name)

    def __setitem__(self, name: str, value: Any) -> None:
        if name not in _FIELD_NAMES:
            raise KeyError(f"FV3State has no field {name!r}")
        setattr(self, name, value)

    def __contains__(self, name: object) -> bool:
        return name in _FIELD_NAMES

    def get(self, name: str, default: Any = None) -> Any:
        if name not in _FIELD_NAMES:
            raise KeyError(f"FV3State has no field {name!r}")
        value = getattr(self, name)
        return default if value is None else value

    def keys(self) -> list[str]:
        return list(_FIELD_NAMES)

    def items(self) -> list[tuple[str, Any]]:
        return [(name, getattr(self, name)) for name in _FIELD_NAMES]

    def update(self, other: dict | None = None, **kwargs: Any) -> None:
        for source in (other or {}, kwargs):
            for name, value in source.items():
                self[name] = value

    def to_dict(self) -> dict[str, Any]:
        return dict(self.items())

    def reset(self) -> None:
        """Restore every field to its default."""
        for f in dataclasses.fields(self):
            if f.default_factory is not dataclasses.MISSING:
                value = f.default_factory()
            else:
                value = f.default
            object.__setattr__(self, f.name, value)

    clear = reset


_FIELD_NAMES = tuple(f.name for f in dataclasses.fields(FV3State))

state = FV3State()

# Per-segment lists of FV3State
SEGMENT_FIELDS = (
    "job_id",
    "attempt",
    "start_time",
    "model_start_time",
    "model_end_time",
    "exit_code",
    "preprocess_hours",
    "shield_run_hours",
    "regrid_hours",
    "used_walltime",
    "sypd",
)


def compute_checksum(data: dict | FV3State, hash_keys: list | None = None) -> str:
    if not isinstance(hash_keys, list) and hash_keys is not None:
        raise ValueError("hash_keys must be a list of keys to include in the hash")

    _hash_keys = [
        "c_res",
        "gtype",
        "levels",
        "target_lon",
        "target_lat",
        "stretch_factor",
        "refine_ratio",
        "lon_min",
        "lon_max",
        "lat_min",
        "lat_max",
        "init_datetime",
    ]

    if hash_keys is not None:
        _hash_keys += list(hash_keys)

    # Hashed only when set, so checksums of existing cases remain valid.
    if data.get("forecast_hour"):
        _hash_keys.append("forecast_hour")
    plugins = data.get("plugins")

    def _normalize_for_hash(value):
        if isinstance(value, dict):
            return {
                str(k): _normalize_for_hash(v)
                for k, v in sorted(value.items(), key=lambda item: str(item[0]))
            }
        if isinstance(value, list):
            return [_normalize_for_hash(v) for v in value]
        if isinstance(value, pd.Timestamp):
            return str(value)

        if isinstance(value, tuple):
            return [_normalize_for_hash(v) for v in value]
        return value

    payload = {key: _normalize_for_hash(data.get(key, None)) for key in _hash_keys}
    if plugins:
        payload["plugins"] = _normalize_for_hash(plugins)
    # "C96" and 96 are the same grid, and checksums of existing cases hold 96.
    try:
        payload["c_res"] = parse_resolution(payload["c_res"])
    except (TypeError, ValueError):
        pass

    hash_data_str = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(hash_data_str.encode("utf-8")).hexdigest()


def record_segment_start() -> None:
    """Record the start of this job's segment: model dates, job and attempt."""
    n = state.restart_no
    # Pad to the segment count, which case_continue.sh --restart-dir can raise.
    for name in SEGMENT_FIELDS:
        state[name] += [None] * (state.total_restarts - len(state[name]))
    # Results of an earlier attempt of this segment are cleared.
    for name in (
        "exit_code",
        "preprocess_hours",
        "shield_run_hours",
        "regrid_hours",
        "sypd",
    ):
        state[name][n] = None
    hours = segment_hours(
        state.init_datetime,
        state.run_length,
        state.run_length_units,
        state.total_restarts,
    )
    edges = [
        state.init_datetime + pd.Timedelta(hours=sum(hours[:i]))
        for i in range(len(hours) + 1)
    ]
    state.model_start_time = [f"{t:%Y%m%d%HZ}" for t in edges[:-1]]
    state.model_end_time = [f"{t:%Y%m%d%HZ}" for t in edges[1:]]
    state.attempt[n] = (state.attempt[n] or 0) + 1
    state.job_id[n] = int(os.environ["SLURM_JOB_ID"])
    start = time.gmtime(int(os.environ["SESSION_START_TIME"]))
    state.start_time[n] = time.strftime("%Y%m%d%HZ", start)


def update_walltime() -> None:
    """Record this completed segment's elapsed job time [hours].

    Call once, at the end of the segment (after the regrid).
    """
    start = int(os.environ["SESSION_START_TIME"])
    state.used_walltime[state.restart_no] = round((time.time() - start) / 3600, 2)


def save_fv3_state(cfg: FV3State | None = None, path: Path | None = None) -> None:
    """Save the state to a YAML file, excluding the per-run case paths."""

    _cfg = state if cfg is None else cfg

    if path is None:
        path = Path(paths["case_dir"]) / "state.yaml"

    data = {}
    for k, v in _cfg.items():
        if k in case_paths:
            continue
        if isinstance(v, Path):
            v = str(v)
        data[k] = v

    if data.get("init_datetime") is not None:
        data["init_datetime"] = pd.Timestamp(data["init_datetime"]).strftime(
            "%Y%m%d%HZ"
        )

    dump_yaml(
        data,
        path,
        Dumper=FlowListDumper,
        default_flow_style=None,
        width=float("inf"),
    )


def load_fv3_state() -> FV3State:
    """Load the persisted state, then apply the current environment paths."""
    path = Path(paths["case_dir"]) / "state.yaml"

    if not path.exists():
        raise FileNotFoundError(f"Restart state file not found: {path}")

    data = open_yaml(path)

    if not data or not isinstance(data, dict):
        raise TypeError("Invalid state file format")

    # The model start is a cycle plus forecast_hour, so any hour.
    data["init_datetime"] = parse_datetime(data["init_datetime"], cycle=False)

    state.reset()
    state.update(data)
    state.update(paths)

    return state
