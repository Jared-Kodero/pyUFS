"""Perturbations of the soil state in the surface files of the cold start and of the
restart segments."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import xarray as xr
from fv3_utils import copy_path, ic_filename, segment_hours
from latlon_to_fv3 import load_grid, to_fv3_grid

if TYPE_CHECKING:
    from fv3_state import FV3State

log = logging.getLogger("PLUGINS")

# Physical bounds for valid volumetric soil moisture (m3 m-3). Used for both
# the validity mask and the clip so the two are guaranteed consistent.
SM_MIN = 0.01
SM_MAX = 0.99

# Volumetric soil-moisture variables; stc (soil temperature, K) is not clipped
# to these bounds.
MOISTURE_VARS = ("smc", "slc")

METHODS = ("std_shift", "mean_shift", "anom_shift", "constant_fill", "climo_mean")
# The setting each method needs
NEEDS = {
    "std_shift": "n_sigma",
    "mean_shift": "mean_scale",
    "anom_shift": "anom_scale",
    "constant_fill": "fill_value",
}


@dataclass
class Config:
    """The `sm_perturbations` section."""

    target_var: str  # smc, slc or stc
    soil_layers: int | list[int]
    tiles: list[int]
    method: str | list[str]  # one or more of METHODS, applied in order
    mean_scale: float | None = None
    anom_scale: float | None = None
    n_sigma: float | None = None
    fill_value: float | str | None = None  # a value or "mean"
    use_climo: bool = False
    climo_file: str | None = None
    tau_hours: float = 24
    do_hold: bool = False
    do_nudge: bool = False
    apply_on_restarts: str | int | list[int] | None = None  # "all", a segment or a list

    def __post_init__(self) -> None:
        if isinstance(self.method, str):
            self.method = [self.method]
        if isinstance(self.soil_layers, (int, float)):
            self.soil_layers = [int(self.soil_layers)]
        for method in self.method:
            if method not in METHODS:
                raise ValueError(f"`method` must be one of {METHODS}. Got `{method}`")
            if method in NEEDS and getattr(self, NEEDS[method]) is None:
                raise KeyError(
                    f"If method includes '{method}', you must provide key '{NEEDS[method]}'"
                )
        if self.do_hold and self.do_nudge:
            raise ValueError("only one of `do_hold` and `do_nudge` can be true")


def _clip(v: str, da: xr.DataArray) -> xr.DataArray:
    """Clip soil moisture to [SM_MIN, SM_MAX]; other variables pass through."""
    return da.clip(SM_MIN, SM_MAX) if v in MOISTURE_VARS else da


def _valid_mask(ds: xr.Dataset, v: str, z: int) -> xr.DataArray:
    """Soil points of layer z: valid volumetric soil moisture.

    Soil temperature is perturbed on the same points, identified from smc,
    since it has no bounded range of its own over land.
    """
    ref = "smc" if "smc" in ds else v
    layer = ds[ref].isel(zaxis_1=z)
    return (layer >= SM_MIN) & (layer <= SM_MAX)


def segment_start(restart_no: int, *, state) -> pd.Timestamp:
    """Start time of segment `restart_no` (0 is the cold start)."""
    hours = segment_hours(
        state.init_datetime, state.run_length, state.run_length_units, restart_no
    )
    return state.init_datetime + pd.Timedelta(hours=sum(hours))


def load_climo(path: Path, data_var: str, *, state) -> xr.Dataset:
    """Climatology of the calendar month in which the current segment starts.

    Points outside the valid soil-moisture range (ocean, missing) become NaN
    and are skipped when regridding, so they do not bias coastal soil points.
    """
    if not path.exists():
        raise FileNotFoundError(f"Climatology file not found: {path}")

    cdate = segment_start(state.restart_no, state=state)
    ds = xr.open_dataset(path, engine="netcdf4")

    if data_var not in ds.data_vars:
        raise KeyError(f"Variable {data_var} not found in climatology file {path}")

    ds = ds.sel(time=ds.time.dt.month == cdate.month)

    if ds.sizes["time"] == 0:
        msg = f"No climatology data found for month {cdate.month} in file {path}"
        raise ValueError(msg)

    ds = ds.sortby(["lat", "lon"])
    if data_var in MOISTURE_VARS:
        ds = ds.where((ds[data_var] >= SM_MIN) & (ds[data_var] <= SM_MAX))

    return ds


def _write_layers(
    ds: xr.Dataset,
    p: Any,
    in_path: Path,
    backup_path: Path,
    ice: xr.DataArray | None,
) -> None:
    """Rebuild slc after an smc edit, then write the backup and the input.

    The frozen content (smc - slc) is held fixed. Variable attributes,
    including the FMS restart checksums, are dropped, since the data no
    longer match them (FMS2 verifies a checksum only when the attribute is
    present).
    """
    if ice is not None and p.target_var == "smc":
        smc_new = ds["smc"]
        slc_new = smc_new - ice
        slc_new = xr.where(slc_new < 0, 0, slc_new)
        slc_new = xr.where(slc_new > smc_new, smc_new, slc_new)
        ds["slc"] = slc_new
    elif p.target_var == "slc" and "smc" in ds:
        # Liquid water cannot exceed the total soil moisture.
        ds["slc"] = xr.where(ds["slc"] > ds["smc"], ds["smc"], ds["slc"])

    for v in ds.data_vars:
        ds[v] = ds[v].drop_attrs(deep=True).drop_encoding()

    ds.to_netcdf(backup_path)
    ds.close()
    in_path.unlink()
    copy_path(backup_path, in_path)


def _open_input(tile: int, backup_dir: Path, restart_no: int, *, state):
    """Open a tile's surface input after saving an unmodified copy."""
    filename = ic_filename("sfc", tile, state.gtype)
    in_path = Path(state.input) / filename
    backup_path = backup_dir / f"{filename.stem}.r{restart_no:03d}.perturbed.nc"
    orig_path = backup_dir / f"{filename.stem}.r{restart_no:03d}.original.nc"

    if not in_path.exists():
        raise FileNotFoundError(f"Input file not found: {in_path}")

    copy_path(in_path, orig_path)

    ds = xr.open_dataset(in_path, decode_cf=False, engine="netcdf4").load()
    ds.close()
    ice = ds["smc"] - ds["slc"] if "smc" in ds and "slc" in ds else None
    return filename, in_path, backup_path, ds, ice


def do_hold(p: Any, backup_dir: Path, restart_no: int, *, state):
    """Carry the perturbed target layers of the previous segment forward.

    Only target_var in soil_layers is replaced; every other surface field
    keeps the state the model wrote at the end of the previous segment.
    """
    if restart_no == 0:
        return

    prev_restart = restart_no - 1
    v = p.target_var

    log.info("do_hold is true: using %s from restart %d", v, prev_restart)

    for tile in p.tiles:
        filename, in_path, backup_path, ds, ice = _open_input(
            tile,
            backup_dir,
            restart_no,
            state=state,
        )
        prev_path = backup_dir / f"{filename.stem}.r{prev_restart:03d}.perturbed.nc"
        if not prev_path.exists():
            raise FileNotFoundError(f"Previous perturbed file not found: {prev_path}")

        with xr.open_dataset(prev_path, decode_cf=False, engine="netcdf4") as prev:
            prev = prev.load()

        for z in p.soil_layers:
            if v not in ds.data_vars:
                continue
            is_valid = _valid_mask(ds, v, z)
            held = prev[v].isel(zaxis_1=z).values
            layer = ds[v].isel(zaxis_1=z)
            coord_val = ds.zaxis_1.values[z]
            ds[v].loc[{"zaxis_1": coord_val}] = xr.where(is_valid, held, layer)

        _write_layers(ds, p, in_path, backup_path, ice)


def do_nudge_soil_moisture(
    p: Any,
    backup_dir: Path,
    restart_no: int,
    sm_clim_path: Path,
    *,
    state: Any,
):
    """Relax target_var toward the previous segment or the climatology."""
    tau_hours = p.tau_hours
    # Length of the segment that ended at this restart
    dt_hours = segment_hours(
        state.init_datetime, state.run_length, state.run_length_units, restart_no
    )[-1]
    use_climo = p.use_climo
    climo_path = Path(p.climo_file) if p.climo_file else sm_clim_path
    v = p.target_var

    alpha = dt_hours / tau_hours
    if alpha > 1.0:
        log.info(
            "dt_hours (%s) >= tau_hours (%s): clipping alpha to 1.0, so the nudge "
            + "is a full replacement",
            dt_hours,
            tau_hours,
        )
    alpha = min(max(alpha, 0.0), 1.0)

    for tile in p.tiles:
        filename, in_path, backup_path, ds, ice = _open_input(
            tile,
            backup_dir,
            restart_no,
            state=state,
        )
        source = (
            in_path if restart_no == 0 else Path(state.ic_data) / "INPUT" / filename
        )
        grid = load_grid(source, backup_dir / f"tile.{tile}.grid.nc")

        if use_climo:
            log.info("Nudging %s towards the climatological mean: %s", v, climo_path)
            ds_ref = load_climo(climo_path, v, state=state)
            ds_ref = ds_ref.mean(dim="time", skipna=True)
            ds_ref = ds_ref.squeeze(drop=True)
            ds_ref = to_fv3_grid(ds_ref, grid)
            ds_ref = ds_ref.load()
        else:
            log.info("Nudging %s towards the state of the last restart", v)
            ref_path = (
                backup_dir / f"{filename.stem}.r{restart_no - 1:03d}.perturbed.nc"
            )
            if not ref_path.exists():
                raise FileNotFoundError(
                    f"Previous perturbed file not found: {ref_path}"
                )
            with xr.open_dataset(ref_path, decode_cf=False, engine="netcdf4") as ds_ref:
                ds_ref = ds_ref.load()

        for z in p.soil_layers:
            if v not in ds.data_vars:
                continue

            layer = ds[v].isel(zaxis_1=z)
            ref_layer = ds_ref[v].isel(zaxis_1=z)
            is_valid = _valid_mask(ds, v, z) & ref_layer.notnull()

            updated = _clip(v, (1.0 - alpha) * layer + alpha * ref_layer)

            coord_val = ds.zaxis_1.values[z]
            ds[v].loc[{"zaxis_1": coord_val}] = xr.where(is_valid, updated, layer)

        # Persist the nudged state so that a subsequent restart can use it as
        # its reference, then overwrite the live input.
        _write_layers(ds, p, in_path, backup_path, ice)


def std_shift(
    v: str,
    z: int,
    layer: xr.DataArray,
    climo_path: Path,
    is_valid: xr.DataArray,
    grid: xr.Dataset,
    mean_scale: float,
    anom_scale: float,
    n_sigma: float,
    constant_value: float,
    pert_logs: list,
    *,
    state,
) -> xr.DataArray:

    if climo_path is not None:
        climo_ds = load_climo(climo_path, v, state=state)
        climo_layer = climo_ds[v].isel(zaxis_1=z, drop=False)
        std = climo_layer.std(dim="time", skipna=True).load()
        std = to_fv3_grid(std, grid)
    else:
        data = layer.where(is_valid)
        std = float(data.std(skipna=True))

    updated = layer + (std * n_sigma)
    updated = _clip(v, updated)
    layer = xr.where(is_valid, updated, layer)

    pert_logs.append(f"Applied std_shift to {v} with n_sigma={n_sigma}")
    return layer


def climo_mean(
    v: str,
    z: int,
    layer: xr.DataArray,
    climo_path: Path,
    is_valid: xr.DataArray,
    grid: xr.Dataset,
    mean_scale: float,
    anom_scale: float,
    n_sigma: float,
    constant_value: float,
    pert_logs: list,
    *,
    state,
) -> xr.DataArray:

    if climo_path is None:
        raise ValueError("`climo_file` must be provided when using `climo_mean` method")

    climo_ds = load_climo(climo_path, v, state=state)
    climo_layer = climo_ds[v].isel(zaxis_1=z, drop=False)
    climo = climo_layer.mean(dim="time", skipna=True).load()
    climo = to_fv3_grid(climo, grid)

    layer = xr.where(is_valid, climo, layer)

    pert_logs.append(f"Applied climo_mean to {v} ")

    return layer


def anom_shift(
    v: str,
    z: int,
    layer: xr.DataArray,
    climo_path: Path,
    is_valid: xr.DataArray,
    grid: xr.Dataset,
    mean_scale: float,
    anom_scale: float,
    n_sigma: float,
    constant_value: float,
    pert_logs: list,
    **_,
) -> xr.DataArray:

    data = layer.where(is_valid)
    mu = data.mean(skipna=True)
    anomaly = layer - mu

    updated = mu + (1.0 + anom_scale) * anomaly
    updated = _clip(v, updated)

    layer = xr.where(is_valid, updated, layer)

    pert_logs.append(f"Applied anom_shift to {v} with anom_scale={anom_scale}")

    return layer


def mean_shift(
    v: str,
    z: int,
    layer: xr.DataArray,
    climo_path: Path,
    is_valid: xr.DataArray,
    grid: xr.Dataset,
    mean_scale: float,
    anom_scale: float,
    n_sigma: float,
    constant_value: float,
    pert_logs: list,
    **_,
) -> xr.DataArray:

    data = layer.where(is_valid)
    updated = data * (1.0 + mean_scale)
    updated = _clip(v, updated)

    layer = xr.where(is_valid, updated, layer)

    pert_logs.append(f"Applied mean_shift to {v} with mean_scale={mean_scale}")

    return layer


def constant_fill(
    v: str,
    z: int,
    layer: xr.DataArray,
    climo_path: Path,
    is_valid: xr.DataArray,
    grid: xr.Dataset,
    mean_scale: float,
    anom_scale: float,
    n_sigma: float,
    constant_value: float,
    pert_logs: list,
    **_,
) -> xr.DataArray:

    if constant_value == "mean":
        data = layer.where(is_valid)
        mean_val = data.mean(skipna=True)
        updated = xr.full_like(layer, fill_value=mean_val)
    else:
        updated = xr.full_like(layer, fill_value=constant_value)

    layer = xr.where(is_valid, updated, layer)
    pert_logs.append(f"Applied constant_fill to {v} with fill_value={constant_value}")
    return layer


def adjust_soil_moisture(
    p: Any,
    backup_dir: Path,
    methods,
    restart_no: int,
    sm_clim_path: Path,
    *,
    state: FV3State,
):
    pert_logs = []
    mean_scale = p.mean_scale
    anom_scale = p.anom_scale
    n_sigma = p.n_sigma
    use_climo = p.use_climo
    constant_value = p.fill_value
    climo_file = p.climo_file

    perturbation_methods = {
        "std_shift": std_shift,
        "climo_mean": climo_mean,
        "anom_shift": anom_shift,
        "mean_shift": mean_shift,
        "constant_fill": constant_fill,
    }

    if isinstance(methods, str):
        methods = [methods]

    climo_path = None
    if use_climo:
        if climo_file is not None:
            climo_path = Path(climo_file)
        else:
            climo_path = sm_clim_path

        state.plugins["sm_perturbations"]["climo_file"] = str(climo_path)

    v = p.target_var
    for tile in p.tiles:
        filename, in_path, backup_path, ds, ice = _open_input(
            tile,
            backup_dir,
            restart_no,
            state=state,
        )
        source = (
            in_path if restart_no == 0 else Path(state.ic_data) / "INPUT" / filename
        )
        grid = load_grid(source, backup_dir / f"tile.{tile}.grid.nc")

        for z in p.soil_layers:
            if v not in ds.data_vars:
                continue

            layer = ds[v].isel(zaxis_1=z)
            is_valid = _valid_mask(ds, v, z)

            new_layer = layer.copy()

            for m in methods:
                new_layer = perturbation_methods[m](
                    v,
                    z,
                    new_layer,
                    climo_path,
                    is_valid,
                    grid,
                    mean_scale,
                    anom_scale,
                    n_sigma,
                    constant_value,
                    pert_logs,
                    state=state,
                )

            # Points without climatological data keep their value.
            new_layer = xr.where(new_layer.notnull(), new_layer, layer)

            # Write the layer once, after all methods have been chained.
            coord_val = ds.zaxis_1.values[z]
            ds[v].loc[{"zaxis_1": coord_val}] = new_layer

        _write_layers(ds, p, in_path, backup_path, ice)

    for log_entry in dict.fromkeys(pert_logs):
        log.info(log_entry)


def main(config: Config, state: FV3State) -> None:
    """Apply soil moisture perturbations to the current input state according to the
    `sm_perturbations` section of the plugins file."""
    p = config
    sm_clim_path = Path(state.fix_src) / "external" / "ERA5" / "sm_monthly_1950_2025.nc"

    restart_no = state.restart_no
    max_restart_index = state.total_restarts - 1
    methods = p.method
    hold = p.do_hold
    do_nudge = p.do_nudge

    # Determine whether this perturbation applies to the current restart.
    apply_on_restarts = p.apply_on_restarts

    if apply_on_restarts is None:
        return
    elif apply_on_restarts == "all":
        apply_on_restarts = list(range(restart_no, max_restart_index + 1))
    elif isinstance(apply_on_restarts, int):
        apply_on_restarts = [apply_on_restarts]
    else:
        apply_on_restarts = [int(r) for r in apply_on_restarts]

    if restart_no not in apply_on_restarts:
        return

    log.info("Applying soil moisture perturbations to restart %d", restart_no)

    backup_dir = Path(state.ic_data) / "perts"
    backup_dir.mkdir(parents=True, exist_ok=True)

    if restart_no >= 1:
        if do_nudge:
            do_nudge_soil_moisture(
                p,
                backup_dir,
                restart_no,
                sm_clim_path,
                state=state,
            )
        elif hold:
            do_hold(
                p,
                backup_dir,
                restart_no,
                state=state,
            )
        else:
            adjust_soil_moisture(
                p,
                backup_dir,
                methods,
                restart_no,
                sm_clim_path,
                state=state,
            )
    else:
        adjust_soil_moisture(
            p,
            backup_dir,
            methods,
            restart_no,
            sm_clim_path,
            state=state,
        )

    log.info("Applied soil moisture perturbations")
