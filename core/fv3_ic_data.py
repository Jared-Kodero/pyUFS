from __future__ import annotations

import fcntl
import glob
import os
import time
from pathlib import Path
from typing import Literal

import eccodes
import numpy as np
import pandas as pd
import xarray as xr
from fv3_runtime import log
from fv3_state import save_fv3_state, state
from fv3_utils import find_tool, remove_path, run_cmd
from pyproj import Proj

# Models get_ic_data can supply, by download or from state.ic_grib_files.
IC_MODELS = ("GFS", "HRRR")


def validate_ic_grib_files() -> None:
    """Check ic_grib_files before any work: known models, path lists, files present."""
    if state.ic_grib_files is None:
        return
    if not isinstance(state.ic_grib_files, dict):
        raise TypeError(
            "ic_grib_files must map models to paths, e.g. {GFS: /data/gfs/*.grib2}"
        )

    unknown = set(state.ic_grib_files) - set(IC_MODELS)
    if unknown:
        raise ValueError(
            f"ic_grib_files: unsupported models {sorted(unknown)}; "
            + f"use {', '.join(IC_MODELS)}"
        )

    for model, patterns in state.ic_grib_files.items():
        if isinstance(patterns, str):
            patterns = [patterns]
        if not isinstance(patterns, (list, tuple)) or not patterns:
            raise ValueError(
                f"ic_grib_files {model}: give a path, glob or list of them"
            )
        if not all(isinstance(p, (str, Path)) and str(p) for p in patterns):
            raise ValueError(f"ic_grib_files {model}: every entry must be a path")

        missing = [
            p
            for p in patterns
            if not glob.glob(os.path.expandvars(os.path.expanduser(str(p))))
        ]
        if missing:
            raise FileNotFoundError(
                f"ic_grib_files {model}: no files match {', '.join(map(str, missing))}"
            )


def staged_ic_file(
    external_model: str, datetime: pd.Timestamp, forecast_hour: int
) -> tuple[str, str]:
    """(directory, name) of the ic_grib_files entry for this model, cycle and lead."""
    unknown = set(state.ic_grib_files) - {"GFS", "HRRR"}
    if unknown:
        raise ValueError(
            f"ic_grib_files: unsupported models {sorted(unknown)}; use GFS, HRRR"
        )

    patterns = state.ic_grib_files[external_model]
    found = {}
    for pattern in [patterns] if isinstance(patterns, str) else patterns:
        for name in glob.glob(os.path.expandvars(os.path.expanduser(pattern))):
            with open(name, "rb") as file:
                gid = eccodes.codes_grib_new_from_file(file)
                eccodes.codes_set(gid, "stepUnits", "h")
                cycle = pd.to_datetime(
                    f"{eccodes.codes_get(gid, 'dataDate')}{eccodes.codes_get(gid, 'dataTime'):04d}",
                    format="%Y%m%d%H%M",
                )
                found[Path(name).resolve()] = (cycle, eccodes.codes_get(gid, "endStep"))
                eccodes.codes_release(gid)

    wanted = (pd.Timestamp(datetime), forecast_hour)
    matches = [path for path, key in found.items() if key == wanted]
    if len(matches) != 1:
        listed = "\n".join(
            f"  {p}: {c:%Y%m%d%H} f{h:03d}" for p, (c, h) in found.items()
        )
        raise FileNotFoundError(
            f"{len(matches)} files in ic_grib_files {external_model} for the "
            + f"{wanted[0]:%Y%m%d%H} cycle, f{forecast_hour:03d}. Files given:\n{listed}"
        )

    return str(matches[0].parent), matches[0].name


def wget(url: str, output_path: Path, attempts: int = 5) -> bool:
    """
    Attempt to download a single URL. Returns True on success, False on failure.
    Does not raise; caller is responsible for fallback logic.

    Transient network errors are retried by wget itself; whole attempts are
    repeated with a capped backoff, so a source that does not hold the file
    (for example NOAA S3 before 2021 for GFS) falls through to the next source
    within minutes rather than hours.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Download to a temporary name and rename on success, so a job killed
    # mid-download never leaves a truncated file that a rerun would reuse.
    partial = output_path.parent / ".tmp" / output_path.name
    partial.parent.mkdir(exist_ok=True)
    cmd = [
        find_tool("wget"),
        "-q",
        "--no-check-certificate",
        "--tries=3",
        "--waitretry=10",
        "--timeout=60",
        url,
        "-O",
        str(partial),
    ]

    for attempt in range(attempts):
        result, _ = run_cmd(cmd, warn_on_error=False)

        if result == 0 and partial.exists() and partial.stat().st_size > 0:
            os.replace(partial, output_path)
            return True

        partial.unlink(missing_ok=True)
        if attempt + 1 < attempts:
            time.sleep(min(60.0, 10.0 * 2**attempt))

    return False


def download_data(
    urls: list[str],
    output_path: Path,
    external_model: str,
    datetime: str,
    sources: list[str],
) -> None:
    for url, source in zip(urls, sources):
        if wget(url, output_path):
            log.info("Retrieved %s IC data from %s", external_model, source)
            return external_model
        log.warning("Failed to retrieve %s IC data from %s", external_model, source)

    raise RuntimeError(
        f"All download sources failed for {external_model} at {datetime}.\nAttempted URLs:\n{urls}"
    )


def get_ic_data(
    external_model: Literal["GFS", "HRRR"], datetime: pd.Timestamp, forecast_hour: int
) -> tuple[str, str]:
    """
    Get initialization data for the specified external model

    URL Sources:
        - GFS: NOAA AWS S3, NCAR GDEX
        - HRRR: NOAA AWS S3, Google Cloud Storage

    Example URL formats:

    https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.YYYYMMDD/HH/atmos/gfs.tHHz.pgrb2.0p25.fFFF => NOAA AWS S3 GFS

    https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.YYYYMMDD/conus/hrrr.tHHz.wrfnatfFF.grib2 => NOAA AWS S3 HRRR

    https://tds.gdex.ucar.edu/thredds/fileServer/files/g/d084001/YYYYMMDD/gfs.0p25.YYYYMMDDHH.f000.grib2 => NCAR GDEX

    https://storage.googleapis.com/high-resolution-rapid-refresh/hrrr.YYYYMMDD/conus/hrrr.tHHz.wrfsfcf00.grib2 => Google Cloud Storage HRRR

    """

    if external_model in (state.ic_grib_files or {}):
        staged = staged_ic_file(external_model, datetime, forecast_hour)
        return staged

    date = datetime.strftime("%Y%m%d")
    year = datetime.strftime("%Y")
    hour = datetime.strftime("%H")
    # Downloads are kept beside fix_src, shared by all cases and members, and
    # linked into the case's IC directory.

    cache_dir = state.fix_src.resolve().parent / "IC" / external_model
    cache_dir.mkdir(parents=True, exist_ok=True)
    root_dir = state.ic_data / external_model
    root_dir.mkdir(parents=True, exist_ok=True)

    if external_model == "GFS":
        fh = f"f{forecast_hour:03d}"

        # Primary: NOAA AWS S3
        noaa_base = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
        noaa_url = f"{noaa_base}/gfs.{date}/{hour}/atmos/gfs.t{hour}z.pgrb2.0p25.{fh}"

        # Fallback: NCAR GDEX
        # Format: gfs.0p25.{YYYYMMDD}{HH}.f{FFF}.grib2
        ncar_base = "https://tds.gdex.ucar.edu/thredds/fileServer/files/g/d084001"
        ncar_url = f"{ncar_base}/{year}/{date}/gfs.0p25.{date}{hour}.{fh}.grib2"

        urls = [noaa_url, ncar_url]
        sources = ["NOAA AWS S3", "NCAR GDEX"]
        local_file = f"GFS.{date}{hour}Z.{fh}.0p25deg.grib2"

    elif external_model == "HRRR":
        fh = f"f{forecast_hour:02d}"
        product = f"wrfnat{fh}"

        # Primary: NOAA AWS S3
        noaa_base = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
        noaa_url = f"{noaa_base}/hrrr.{date}/conus/hrrr.t{hour}z.{product}.grib2"

        # Fallback: Google Cloud Storage
        gcs_base = "https://storage.googleapis.com/high-resolution-rapid-refresh"
        gcs_url = f"{gcs_base}/hrrr.{date}/conus/hrrr.t{hour}z.{product}.grib2"

        urls = [noaa_url, gcs_url]
        sources = ["NOAA AWS S3", "Google Cloud Storage"]
        local_file = f"HRRR.{date}{hour}Z.{fh}.3km.grib2"

    else:
        raise ValueError(f"Unsupported external model: {external_model}")

    output_path = cache_dir / local_file
    lock_dir = cache_dir / ".lock"
    lock_dir.mkdir(exist_ok=True)
    # One job downloads while the others block here, then find the file.
    # POSIX (lockf) locks are honoured across nodes on GPFS.
    lockfile = lock_dir / output_path.with_suffix(".lock").name
    with open(lockfile, "w") as lock:
        fcntl.lockf(lock, fcntl.LOCK_EX)
        if not output_path.exists():
            download_data(
                urls=urls,
                sources=sources,
                output_path=output_path,
                external_model=external_model,
                datetime=datetime,
            )

    link = root_dir / local_file
    link.unlink(missing_ok=True)
    link.symlink_to(output_path)

    return str(root_dir), local_file


def validate_hrrr_bounds(tile: int) -> str:
    with (
        xr.open_dataset(state.fix_src / "am" / "geo_em.d01.nc_HRRRX") as geo_hrrr,
        xr.open_dataset(
            state.tmp / "grid" / f"C{state.c_res}_grid.tile{tile}.nc"
        ) as grid,
    ):
        proj_hrrr = Proj(
            proj="lcc",
            lat_1=float(geo_hrrr.attrs["TRUELAT1"]),
            lat_2=float(geo_hrrr.attrs["TRUELAT2"]),
            lat_0=float(geo_hrrr.attrs["MOAD_CEN_LAT"]),
            lon_0=float(geo_hrrr.attrs["STAND_LON"]),
            a=6_370_000.0,
            b=6_370_000.0,
        )

        # Derive the projected HRRR mass-grid bounds from geo_em corners.
        hrrr_lon = np.array(
            [
                geo_hrrr["XLONG_M"].isel(Time=0, south_north=0, west_east=0),
                geo_hrrr["XLONG_M"].isel(Time=0, south_north=0, west_east=-1),
                geo_hrrr["XLONG_M"].isel(Time=0, south_north=-1, west_east=0),
                geo_hrrr["XLONG_M"].isel(Time=0, south_north=-1, west_east=-1),
            ],
            dtype=np.float64,
        )

        hrrr_lat = np.array(
            [
                geo_hrrr["XLAT_M"].isel(Time=0, south_north=0, west_east=0),
                geo_hrrr["XLAT_M"].isel(Time=0, south_north=0, west_east=-1),
                geo_hrrr["XLAT_M"].isel(Time=0, south_north=-1, west_east=0),
                geo_hrrr["XLAT_M"].isel(Time=0, south_north=-1, west_east=-1),
            ],
            dtype=np.float64,
        )

        hrrr_x, hrrr_y = proj_hrrr(hrrr_lon, hrrr_lat, errcheck=True)

        hrrr_x_min = float(np.min(hrrr_x))
        hrrr_x_max = float(np.max(hrrr_x))
        hrrr_y_min = float(np.min(hrrr_y))
        hrrr_y_max = float(np.max(hrrr_y))

        grid_lon = np.asarray(grid["x"].values, dtype=np.float64)
        grid_lat = np.asarray(grid["y"].values, dtype=np.float64)

        grid_lon = (grid_lon + 180.0) % 360.0 - 180.0

        if grid_lon.ndim == 1 and grid_lat.ndim == 1:
            grid_lon, grid_lat = np.meshgrid(grid_lon, grid_lat, indexing="xy")
        else:
            grid_lon, grid_lat = np.broadcast_arrays(grid_lon, grid_lat)

        grid_x, grid_y = proj_hrrr(grid_lon, grid_lat, errcheck=True)

    tolerance_m = 2.0

    is_contained = (
        np.all(grid_x >= hrrr_x_min - tolerance_m)
        and np.all(grid_x <= hrrr_x_max + tolerance_m)
        and np.all(grid_y >= hrrr_y_min - tolerance_m)
        and np.all(grid_y <= hrrr_y_max + tolerance_m)
    )

    return "HRRR" if is_contained else "GFS"


def preprocess_only():
    files_to_rm = []
    for pattern in ["*.out", "*table*"]:
        files_to_rm.extend(state.case_dir.glob(pattern))
    remove_path(*files_to_rm)
    state.resubmit_idx = 0
    state.restart_no = 0
    state.preprocess_only = False
    log.info("Completed preprocess-only run")

    save_fv3_state()
