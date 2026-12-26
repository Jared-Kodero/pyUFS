import logging
import os
import platform
import shutil
import sys
import time
from pathlib import Path

from fv3_scheduler import mpi_rank, mpi_size, scheduler
from fv3_state import state
from fv3_update_fix import ensure_fix_file, missing_message
from fv3_utils import (
    dump_yaml,
    handle_errors,
    load_config,
    open_yaml,
    parse_resolution,
    to_builtin,
    ufs_utils_version,
)
from release import resolve_release

log = logging.getLogger("PREPROCESS")


MPI_SIZE = mpi_size()  # number of MPI ranks
MPI_RANK = mpi_rank()  # this rank
MPI_ROOT = MPI_RANK == 0


def mpi_barrier(name: str) -> None:
    """Wait until every rank has reached `name`, using one marker file per rank.

    The markers are in TMP, on the shared case directory, which each job empties.
    """
    folder = state.tmp / "mpi" / f"{state.restart_no}.{name}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / str(MPI_RANK)).touch()
    while len(os.listdir(folder)) < MPI_SIZE:
        if (folder.parent / "failed").exists():
            raise RuntimeError(f"A rank failed before barrier {name}; see LOGS/regrid")
        time.sleep(1)


def rank_share(items: list) -> list:
    """The items of this rank, dealt back and forth (0 1 1 0), so that no rank gets
    all the large ones that come first."""
    turn = 2 * MPI_SIZE
    return items[MPI_RANK::turn] + items[turn - 1 - MPI_RANK :: turn]


# Release


def release_info() -> dict[str, str | None]:
    """The pyUFS branch and the UFS_UTILS, SHiELD and Python versions of this case.

    Called by the initial run, which stores them in state.yaml; log_release logs them.
    The branch is read from .git/HEAD of
    the pyUFS checkout (no git binary is needed inside the containers) and the
    shield_exe with the shield_release from the run configuration. Returns the values for state.yaml.
    """
    branch = "unknown"
    try:
        head = (state.pyufs / ".git" / "HEAD").read_text().strip()
        if head.startswith("ref:"):
            branch = head.removeprefix("ref: refs/heads/")
        else:
            branch = f"detached at {head[:12]}"
    except OSError:
        pass

    config = load_config(
        state.submit_dir / "run_config.yaml",
        defaults=state.configs / "run_config.yaml",
    )
    if config.get("preprocess_use_container"):
        image = config.get("preprocess_image")
        name = Path(str(image)).name if image else ""
        ufs_utils = f"container image {name}".strip()
    else:
        ufs_utils = ufs_utils_version(config.get("ufs_bin_dir"))

    shield_exe = os.path.expandvars(str(config.get("shield_exe") or "")).strip()
    release = resolve_release(config.get("shield_release"))
    version = f"{Path(shield_exe).name}, release {release}"

    return {
        "pyufs_branch": branch,
        "ufs_utils_version": ufs_utils,
        "shield_version": version,
        "python_version": platform.python_version(),
    }


def log_release() -> None:
    """Log the versions stored by the initial run."""
    log.info("pyUFS branch: %s", state.pyufs_branch)
    log.info("UFS_UTILS version: %s", state.ufs_utils_version)
    log.info("SHiELD version: %s", state.shield_version)
    log.info("Python version: %s", state.python_version)


# Reuse of the staged grid and orography


# run_config.yaml keys that determine the grid and its orography. Files staged
# in IC/grid or IC/orography are reused only while these are unchanged.
GRID_KEYS = (
    "c_res",
    "gtype",
    "stretch_factor",
    "target_lon",
    "target_lat",
    "refine_ratio",
    "parent_tile",
    "lon_min",
    "lon_max",
    "lat_min",
    "lat_max",
    "halo",
    "idim",
    "jdim",
    "delx",
    "dely",
)


# The staged orography also depends on whether the GSL files were made.
OROGRAPHY_KEYS = (*GRID_KEYS, "make_gsl_orog")


STAGED_RECORD = ".grid_settings.yaml"


def _grid_settings(keys: tuple = OROGRAPHY_KEYS) -> dict:
    cfg = load_config(
        state.submit_dir / "run_config.yaml",
        defaults=state.configs / "run_config.yaml",
    )
    settings = {k: to_builtin(cfg.get(k)) for k in keys}
    if "c_res" in settings:
        # "C96" and 96 name the same grid; staged records store the integer.
        try:
            settings["c_res"] = parse_resolution(settings["c_res"])
        except (TypeError, ValueError):
            pass
    return settings


def staged_files(mod_dir: Path | None) -> list[Path]:
    """Files to reuse from IC/grid or IC/orography, or [] to generate them.

    The directories hold the output of a preprocess_grid_only or
    preprocess_orog_only run, possibly edited, or files supplied by the user.
    Raises when they were staged for different grid settings, since a grid
    of another resolution, box or grid type would be reused silently.
    """
    if mod_dir is None or not Path(mod_dir).is_dir():
        return []
    files = sorted(f for f in Path(mod_dir).iterdir() if f.name != STAGED_RECORD)
    if not files:
        return []

    record = Path(mod_dir) / STAGED_RECORD
    if record.exists():
        saved = open_yaml(record)
        current = _grid_settings(tuple(saved))
        changed = sorted(k for k in saved if saved[k] != current[k])
        if changed:
            raise ValueError(
                f"{mod_dir} holds files staged for other grid settings "
                + f"({', '.join(changed)} changed). Remove the directory to "
                + "regenerate them, or restore the settings."
            )
    else:
        log.warning(
            "Reusing %s without a record of its grid settings; "
            + "the files must match run_config.yaml",
            mod_dir,
        )
    return files


def stage_for_reuse(src_dir: Path, mod_dir: Path, keys: tuple = GRID_KEYS) -> None:
    """Copy src_dir to mod_dir and record the settings (`keys`) it was made for."""
    mod_dir = Path(mod_dir)
    mod_dir.mkdir(parents=True, exist_ok=True)
    for f in Path(src_dir).iterdir():
        dest = mod_dir / f.name
        if f.is_dir():
            shutil.copytree(f, dest, dirs_exist_ok=True)
        else:
            shutil.copy2(f, dest)
    dump_yaml(_grid_settings(keys), mod_dir / STAGED_RECORD)


# MPI launch


def get_launcher(n_procs: int, serial: bool = False) -> list:
    """Command prefix for the preprocessing executables.

    Native preprocessing (preprocess_use_container false) launches MPI steps with the
    launcher of the scheduler (scheduler.get_launcher): srun steps of the Slurm
    allocation, which Slurm places on any node of the job, or mpiexec under PBS. In the container
    the MPI steps use mpirun on this node: the rank count follows the CPUs visible to
    the process, which can exceed the Slurm task slots (n_cpus_per_task > 1), so
    oversubscription is allowed; Open MPI then does not bind ranks to cores.

    ``serial`` marks a program that is not MPI (orog, lakefrac, make_solo_mosaic).
    It runs bare, with no prefix, in both modes, so it can use the memory of the
    whole job (a one-task srun step is limited to its own share and can be OOM killed).
    """
    if serial:
        return []
    if state.preprocess_use_container:
        return [
            "mpirun",
            "--oversubscribe",
            "-np",
            str(n_procs),
            "--host",
            f"localhost:{n_procs}",
        ]
    return scheduler.get_launcher(n_procs, state.mpi_launcher)


# Fix files


def fix_file(rel: str, required: bool = True) -> Path | None:
    """Path of a fix_src file, fetched from the NOAA fix bucket when missing.

    `rel` is relative to fix_src, for example "am/global_glacier.2x2.grb".
    Raises FileNotFoundError when a required file is unavailable locally and
    remotely; returns None for an optional one.
    """
    return ensure_fix_file(state.fix_src, rel, required=required)


def require_fix_files(files: list[Path]) -> None:
    """Ensure `files` exist, fetching any missing from fix_src's remote source.

    Raises FileNotFoundError naming every file that cannot be found. Paths
    outside fix_src (for example executables) cannot be fetched and are
    reported directly.
    """
    fix_src = Path(state.fix_src)
    unresolved = []
    for f in files:
        if Path(f).exists():
            continue
        try:
            rel = Path(f).relative_to(fix_src).as_posix()
        except ValueError:
            unresolved.append(str(f))
            continue
        if fix_file(rel, required=False) is None:
            unresolved.append(rel)

    if unresolved:
        raise FileNotFoundError(missing_message(fix_src, unresolved))


# Exit code and error handling


def exit_code(code: int = 0) -> None:
    """Write the exit code to a file in the case directory"""
    (state.case_dir / "exit_code").write_text(str(code))


sys.excepthook = handle_errors
