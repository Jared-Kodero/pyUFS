# ruff: noqa: RUF009
from __future__ import annotations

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
from fv3_utils import (
    PYUFS_DIR,
    FlowListDumper,
    dump_yaml,
    format_forecast_length,
    open_yaml,
    parse_datetime,
    parse_resolution,
    segment_hours,
)

log_format = "%(asctime)s - %(name)-10s - %(levelname)-7s - %(message)s"
date_format = "%Y-%m-%d %H:%M:%S %Z"


def setup_logging(name: str | None = None) -> None:
    """Configure the root logger of the workflow processes, in the local time of the
    node (zone abbreviation shown).

    With ``name``, only that logger gets a handler, on the current stderr, and its
    records do not propagate to the root logger.

    Called by the entry points, not at import, so importing a module never replaces
    the handlers of the importing program.
    """
    if name:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(log_format, date_format))
        logger = logging.getLogger(name)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        return
    logging.basicConfig(
        format=log_format,
        datefmt=date_format,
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
        "model_input_dir",
    }
)


# Subdirectories of the case directory, by FV3State attribute.
CASE_SUBDIRS = {
    "tmp": "TMP",
    "hist": "HIST",
    "grid": "GRID",
    "logs": "LOGS",
    "fix": "FIXED",
    "input": "INPUT",
    "output": "OUTPUT",
    "restarts": "RESTART",
    "ic_data": "IC",
    "bc_data": "BC",
}


def _list() -> Any:
    return field(default_factory=list)


def _dict() -> Any:
    return field(default_factory=dict)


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
    preprocess_use_container: bool = False  # run UFS_UTILS from preprocess_image
    ufs_bin_dir: Path | None = None  # UFS_UTILS executables
    preprocess_image: str | None = None
    containers_root: str | None = None
    container_bindpath: list[str] | None = None
    modules: list[str] | None = None
    shield_release: str | None = None
    shield_exe: str | None = None
    # Job submission
    scheduler: str = "slurm"
    account: str | None = None
    mpi_launcher: str | None = None
    constraint_node: str | None = None
    exclusive_node: bool | None = None
    walltime: int | None = None
    n_nodes: int | None = None
    n_cpus: int | None = None
    partition: str | None = None
    n_cpus_per_task: int | None = None
    job_mem_gb: int | None = None
    submit_options: str | None = None
    logfile: str | None = None
    # Case metadata and diagnostics
    case_name: str | None = None
    case_description: str | None = None
    fv3_debug: bool | None = None
    archive_data: bool | None = None
    merge_freq: int = -1  # -1: merge at end; 0: no merging; n: every n segments
    use_modern_diag: bool | None = None
    pack_output: bool | None = None
    diagnostic_interval_hours: int | None = None
    fv3_print_freq: int | None = None
    # Execution control
    init_datetime: pd.Timestamp | None = None  # model start
    run_length: int | None = None
    run_length_units: str | None = None
    # The source cycle is init_datetime - forecast_hour.
    forecast_hour: int | None = None
    resubmit: int | None = None
    # Ensembles
    ensemble_run: bool | None = None
    n_ensembles: int | None = None
    skip_ensembles: list[int] | int | None = None
    run_ensembles: list[int] | int | None = None
    # Initial conditions and preprocessing
    model_input_dir: Path | None = None
    generate_ic_data: bool | None = None
    # GRIB2 source files for chgres_cube by model, {"GFS": path(s), "HRRR": path(s)};
    # globs allowed. A listed model is read from these files, not downloaded.
    ic_grib_files: dict[str, list[str] | str] | None = None
    preprocess_only: bool | None = None
    preprocess_grid_only: bool | None = None
    preprocess_orog_only: bool | None = None
    # Surface analyses and coupled grids; settings in <tool>.yaml
    run_global_cycle: bool | None = None
    run_emcsfc_snow: bool | None = None
    run_emcsfc_ice_blend: bool | None = None
    run_cpld_gridgen: bool | None = None
    # Horizontal grid
    c_res: int | None = None
    gtype: str | None = None
    target_lon: float | None = None
    target_lat: float | None = None
    stretch_factor: float | None = None
    # Nested grids (gtype: nest)
    refine_ratio: list[int] | int | None = None
    parent_tile: list[int] | int | None = None
    halo: int | None = None
    lon_min: list[float] | float | None = None
    lon_max: list[float] | float | None = None
    lat_min: list[float] | float | None = None
    lat_max: list[float] | float | None = None
    # Regional ESG grids (gtype: regional_esg)
    idim: int | None = None
    jdim: int | None = None
    delx: float | None = None
    dely: float | None = None
    # Vertical grid and physics
    levels: int | None = None
    do_deep: bool | None = None
    # Time stepping
    dt_atmos: int | None = None
    dt_cpld: int | None = None
    k_split: list[int] | None = None
    n_split: list[int] | None = None
    # Surface and orography
    lake_cutoff: float | None = None
    add_lake: bool | None = None
    make_gsl_orog: bool | None = None
    plugins_config: str | None = None

    # --- Set once at the cold start ---
    # Provenance
    pyufs_branch: str | None = None
    ufs_utils_version: str | None = None
    shield_version: str | None = None
    python_version: str | None = None
    # Case
    ensemble_seed: int = 0  # seed of the ensemble perturbation, from the checksum
    # Grid geometry and nesting
    res_km: list[float] = _list()
    n_nests: int = 0
    nest_type: str | None = None
    istart_nest: list[int] = _list()
    iend_nest: list[int] = _list()
    jstart_nest: list[int] = _list()
    jend_nest: list[int] = _list()
    nest_ioffsets: list[int] = _list()
    nest_joffsets: list[int] = _list()
    # Decomposition
    ngrid_cells: list[int] = _list()
    ntiles: list[int] = _list()
    npx: list[int] = _list()
    npy: list[int] = _list()
    layout: list[list[int]] = _list()
    io_layout: list[list[int]] = _list()
    blocksize: list[int] = _list()
    grid_pes: list[int] = _list()

    # Model supplying each field group per domain, in the order of ic_domains
    # ("global", "nest02", ..., or "regional"); None when a group was not
    # converted. Set by chgres_cube.run_chgres when ICs are generated.
    ic_domains: list[str] = _list()
    ic_source_atm: list[str | None] = _list()
    ic_source_sfc: list[str | None] = _list()
    ic_source_nst: list[str | None] = _list()

    # --- Progress, updated every segment ---
    restart_no: int = 0  # segment of this job, 0 at the cold start
    warm_start: bool = False
    shield_start_time: float | None = None  # epoch s of the current SHiELD run
    # Merged output files already finalized by the regridder, by file name.
    merged_files: list[str] = _list()
    # Segments: index = segment, latest attempt; None until reached
    preprocess_hours: list[float | None] = _list()
    shield_run_hours: list[float | None] = _list()
    regrid_hours: list[float | None] = _list()
    used_walltime: list[float | None] = _list()  # job hours
    sypd: list[float | None] = _list()

    # --- Derived values, never stored ---------------------------------------

    @property
    def pyufs(self) -> Path:
        """The checkout containing this file."""
        return PYUFS_DIR

    @property
    def configs(self) -> Path:
        return self.pyufs / "config"

    @property
    def submit_dir(self) -> Path:
        """Directory the case was submitted from (SUBMIT_DIR, set by the launchers)."""
        return Path(os.environ["SUBMIT_DIR"])

    @property
    def case_dir(self) -> Path:
        """Run directory of the case (CASE_DIR, set by the launchers)."""
        return Path(os.environ["CASE_DIR"])

    @property
    def archive_dir(self) -> Path | None:
        """Archive directory of the case, None when it is not archived."""
        value = os.getenv("ARCHIVE_DIR")
        return Path(value) if value else None

    # Per-job values from the environment that the launchers set (case_run.sh).
    # They belong to this job, not to the case, so they are never saved.

    @property
    def restart_index(self) -> int:
        """Segment this job continues, 0 at the cold start."""
        return int(os.getenv("CASE_RESUBMIT_INDEX", "0"))

    @property
    def resume_run(self) -> bool:
        """Whether case_continue.sh resumes a failed segment."""
        return bool(int(os.getenv("CASE_CONTINUE_RUN", "0")))

    @property
    def ensemble_id(self) -> int:
        """Ensemble member of this job, 0 when not an ensemble; members start at 1."""
        return int(os.getenv("CASE_ENSEMBLE_ID", "0"))

    @property
    def memory_flag(self) -> bool:
        """Whether the job has the memory to run the preprocessing in parallel."""
        return bool(os.getenv("CASE_MEM_GB_PER_NODE"))

    @property
    def dask_scheduler(self) -> str:
        """Dask scheduler of the preprocessing: processes need 32 CPUs or the memory flag."""
        few_cpus = len(os.sched_getaffinity(0)) < 32 and not self.memory_flag
        return "synchronous" if few_cpus else "processes"

    @property
    def tmp(self) -> Path:
        """TMP: scratch of the preprocessing tools."""
        return self.case_dir / CASE_SUBDIRS["tmp"]

    @property
    def hist(self) -> Path:
        """HIST: model history output of the segment."""
        return self.case_dir / CASE_SUBDIRS["hist"]

    @property
    def grid(self) -> Path:
        """GRID: grid and mosaic files."""
        return self.case_dir / CASE_SUBDIRS["grid"]

    @property
    def logs(self) -> Path:
        """LOGS: logs of the stages."""
        return self.case_dir / CASE_SUBDIRS["logs"]

    @property
    def fix(self) -> Path:
        """FIXED: static fix files of the case."""
        return self.case_dir / CASE_SUBDIRS["fix"]

    @property
    def input(self) -> Path:
        """INPUT: model inputs, promoted RESTART at a warm start."""
        return self.case_dir / CASE_SUBDIRS["input"]

    @property
    def output(self) -> Path:
        """OUTPUT: regridded output."""
        return self.case_dir / CASE_SUBDIRS["output"]

    @property
    def restarts(self) -> Path:
        """RESTART: model restart files."""
        return self.case_dir / CASE_SUBDIRS["restarts"]

    @property
    def ic_data(self) -> Path:
        """IC: initial conditions, and archived earlier INPUT."""
        return self.case_dir / CASE_SUBDIRS["ic_data"]

    @property
    def bc_data(self) -> Path:
        """BC: regional boundary conditions."""
        return self.case_dir / CASE_SUBDIRS["bc_data"]

    @property
    def total_restarts(self) -> int:
        """Number of segments."""
        return self.resubmit + 1

    @property
    def segment_label(self) -> str:
        """``Segment <n>/<total>`` of the current segment, counted from 1, for the logs."""
        return f"Segment {self.restart_no + 1}/{self.total_restarts}"

    @property
    def total_pes(self) -> int:
        return sum(self.grid_pes)

    @property
    def total_run_hours(self) -> int:
        return sum(
            segment_hours(
                self.init_datetime,
                self.run_length,
                self.run_length_units,
                self.total_restarts,
            )
        )

    @property
    def forecast_length(self) -> str:
        return format_forecast_length(self.total_run_hours)

    @property
    def model_start_time(self) -> list[str]:
        """Model time at the start of each segment, ``YYYYMMDDHHZ``."""
        return [f"{t:%Y%m%d%HZ}" for t in self._segment_edges()[:-1]]

    @property
    def model_end_time(self) -> list[str]:
        """Model time at the end of each segment, ``YYYYMMDDHHZ``."""
        return [f"{t:%Y%m%d%HZ}" for t in self._segment_edges()[1:]]

    @property
    def tag(self) -> str:
        """``<init_datetime>_<case_name>`` in upper case, which titles the outputs."""
        return "_".join(
            str(value).upper()
            for value in (self.init_datetime, self.case_name)
            if value
        )

    def _segment_edges(self) -> list[pd.Timestamp]:
        hours = segment_hours(
            self.init_datetime,
            self.run_length,
            self.run_length_units,
            self.total_restarts,
        )
        return [
            self.init_datetime + pd.Timedelta(hours=sum(hours[:i]))
            for i in range(len(hours) + 1)
        ]

    # --- Field access ---------------------------------------------------------

    def __setattr__(self, name: str, value: Any) -> None:
        if name not in _FIELD_NAMES:
            derived = " (derived, not settable)" if name in _DERIVED_NAMES else ""
            raise AttributeError(f"FV3State has no field {name!r}{derived}")
        if name in PATH_FIELDS and isinstance(value, str) and not value.strip():
            value = None
        if name in PATH_FIELDS and value is not None and not isinstance(value, Path):
            value = Path(value)
        object.__setattr__(self, name, value)

    def __getitem__(self, name: str) -> Any:
        if name not in _FIELD_NAMES and name not in _DERIVED_NAMES:
            raise KeyError(name)
        return getattr(self, name)

    def __setitem__(self, name: str, value: Any) -> None:
        if name not in _FIELD_NAMES:
            raise KeyError(f"FV3State has no field {name!r}")
        setattr(self, name, value)

    def __contains__(self, name: object) -> bool:
        return name in _FIELD_NAMES or name in _DERIVED_NAMES

    def get(self, name: str, default: Any = None) -> Any:
        if name not in _FIELD_NAMES and name not in _DERIVED_NAMES:
            raise KeyError(f"FV3State has no field {name!r}")
        value = getattr(self, name)
        return default if value is None else value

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


_FIELD_NAMES = tuple(f.name for f in dataclasses.fields(FV3State))
_DERIVED_NAMES = frozenset(
    name for name, value in vars(FV3State).items() if isinstance(value, property)
)

state = FV3State()


# Per-segment lists of FV3State
SEGMENT_FIELDS = (
    "preprocess_hours",
    "shield_run_hours",
    "regrid_hours",
    "used_walltime",
    "sypd",
)


def compute_checksum(data: dict | FV3State, hash_keys: list | None = None) -> str:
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
        "forecast_hour",
    ]

    if hash_keys is not None:
        _hash_keys += list(hash_keys)

    def _normalize_for_hash(value):
        if isinstance(value, dict):
            return {
                str(k): _normalize_for_hash(v)
                for k, v in sorted(value.items(), key=lambda item: str(item[0]))
            }
        if isinstance(value, (list, tuple)):
            return [_normalize_for_hash(v) for v in value]
        if isinstance(value, pd.Timestamp):
            return str(value)
        return value

    payload = {key: _normalize_for_hash(data.get(key, None)) for key in _hash_keys}
    # "C96" and 96 are the same grid.
    try:
        payload["c_res"] = parse_resolution(payload["c_res"])
    except (TypeError, ValueError):
        pass

    hash_data_str = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(hash_data_str.encode("utf-8")).hexdigest()


def record_segment_start() -> None:
    """Clear the results of an earlier attempt of this job's segment."""
    n = state.restart_no
    # Pad to the segment count, which case_continue.sh --restart-dir can raise.
    for name in SEGMENT_FIELDS:
        state[name] += [None] * (state.total_restarts - len(state[name]))
    # Results of an earlier attempt of this segment are cleared.
    for name in (
        "preprocess_hours",
        "shield_run_hours",
        "regrid_hours",
        "sypd",
    ):
        state[name][n] = None


def update_walltime() -> None:
    """Record this completed segment's elapsed job time [hours].

    Call once, at the end of the segment (after the regrid).
    """
    start = int(os.environ["SESSION_START_TIME"])
    state.used_walltime[state.restart_no] = round((time.time() - start) / 3600, 2)


def save_fv3_state(cfg: FV3State | None = None, path: Path | None = None) -> None:
    """Save the state to a YAML file, without the paths of this job."""

    _cfg = state if cfg is None else cfg

    if path is None:
        path = state.case_dir / "state.yaml"

    data = {}
    for k, v in _cfg.items():
        if isinstance(v, Path):
            v = str(v)
        data[k] = v

    if not data["merged_files"]:  # only kept while a merge is under way
        del data["merged_files"]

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
    """Load the persisted state."""
    path = state.case_dir / "state.yaml"

    if not path.exists():
        raise FileNotFoundError(f"Restart state file not found: {path}")

    data = open_yaml(path)

    if not data or not isinstance(data, dict):
        raise TypeError("Invalid state file format")

    # The model start is a cycle plus forecast_hour, so any hour.
    data["init_datetime"] = parse_datetime(data["init_datetime"], cycle=False)

    state.reset()
    state.update(data)

    return state
