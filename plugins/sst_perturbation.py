"""Apply mean and meridional-gradient SST anomalies to open-water climatology."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import xarray as xr
from fv3_utils import open_nml
from grib_io import open_grib, save_grib
from latlon_to_fv3 import ll_regrid

if TYPE_CHECKING:
    from fv3_state import FV3State

log = logging.getLogger("PLUGINS")

AISLIM = 0.01  # Effectively ice-free, rather than the 15% sea-ice-extent threshold.
SST_MIN_K, SST_MAX_K = 271.2, 313.0
TINY = 1e-9


@dataclass
class Config:
    """The `sst_perturbation` section."""

    delta: float  # K added to open-water SST; negative cools
    months: list[int] = field(default_factory=lambda: [6, 7, 8])  # calendar months
    lat: list[float] = field(default_factory=lambda: [50.0, 80.0])  # [south, north]
    # [west, east], 0 to 360, west > east wraps the date line; None: all
    lon: list[float] | None = None
    taper: float = 5.0  # degrees over which the change rises from 0 at the box edge
    gradient_k_per_degree: float = 0.0  # K per degree latitude, zero area mean
    seasonal_weights: list[float] | None = None  # 12 monthly amplitudes, replace months


def _ramp(edge: xr.DataArray, taper: float) -> xr.DataArray:
    """Smoothly rise from 0 at the boundary to 1 a `taper` distance inside."""
    fraction = (edge / max(taper, TINY)).clip(0, 1)
    return xr.where(edge >= 0, 0.5 * (1 - np.cos(np.pi * fraction)), 0.0)


def perturb_sst(
    sst: xr.DataArray,
    sic: xr.DataArray,
    land: xr.DataArray,
    *,
    delta: float,
    months: list[int],
    lat: list[float],
    lon: list[float] | None,
    taper: float,
    gradient_k_per_degree: float = 0.0,
    seasonal_weights: list[float] | None = None,
) -> xr.DataArray:
    """Perturb ice-free SST by a mean anomaly and a zero-area-mean meridional tilt.

    Positive `gradient_k_per_degree` warms the northern part relative to the
    southern part. It therefore weakens an initially negative SST gradient.
    The gradient component has zero cosine-latitude-weighted spatial mean in
    each month, after geographic tapering and masking. `delta` independently
    controls the uniform-in-the-box component. `seasonal_weights`, if supplied,
    gives 12 monthly amplitudes in place of the binary `months` selection.
    """
    weight = _ramp(np.minimum(sst.lat - lat[0], lat[1] - sst.lat), taper)
    if lon is not None and (lon[1] - lon[0]) % 360:
        east = (sst.lon - lon[0]) % 360
        weight = weight * _ramp(np.minimum(east, (lon[1] - lon[0]) % 360 - east), taper)
    weight = weight * ((land < 0.5) & (sic <= AISLIM))

    area = weight * np.cos(np.deg2rad(sst.lat))
    area_total = area.sum(("lat", "lon"))
    mean_lat = xr.where(
        area_total > 0,
        (area * sst.lat).sum(("lat", "lon")) / area_total,
        0.0,
    )
    anomaly = weight * (delta + gradient_k_per_degree * (sst.lat - mean_lat))

    if seasonal_weights is None:
        seasonal = sst.month.isin(months).astype(float)
    else:
        seasonal = xr.DataArray(
            seasonal_weights,
            dims=("month",),
            coords={"month": np.arange(1, 13)},
        ).sel(month=sst.month)
    anomaly = anomaly * seasonal
    new = sst + anomaly

    changed = abs(anomaly) > TINY
    out_of_bounds = changed & ((new < SST_MIN_K) | (new > SST_MAX_K))
    if gradient_k_per_degree and bool(out_of_bounds.any()):
        raise ValueError(
            "The imposed SST anomaly exceeds the prescribed temperature bounds; "
            + "reduce its amplitude or change the forced region. Clipping would "
            + "change the gradient and violate zero-mean compensation."
        )
    # Without a gradient the anomaly is uniform, so it is clipped to the bounds.
    new = xr.where(changed, new.clip(SST_MIN_K, SST_MAX_K), sst)
    return new.transpose(*sst.dims)


def _monthly(path: Path):
    tree = open_grib(path)
    node = tree.leaves[0]
    variable = next(iter(node.data_vars))
    native = node[variable]
    field = (
        native.squeeze(drop=True)
        .assign_coords(month=native.time.dt.month)
        .swap_dims(time="month")
        .rename(latitude="lat", longitude="lon")
        .load()
    )
    return tree, node, variable, native, field


def _on_grid(field: xr.DataArray, grid: xr.DataArray) -> xr.DataArray:
    """field on the lat/lon grid of `grid` (which has longitudes in 0 to 360)."""
    lon = field.lon % 360.0
    same = all(
        a.size == b.size and np.allclose(a, b, atol=1e-3)
        for a, b in ((field.lat, grid.lat), (lon, grid.lon))
    )
    if not same:
        field = ll_regrid(field.assign_coords(lon=lon).sortby(["lat", "lon"]), grid)
    return field.assign_coords(lat=grid.lat, lon=grid.lon)


def write_perturbed_sst(config: Any, *, state: Any, namsfc: dict) -> str:
    """Write the perturbed SST climatology to FIXED/sst_perturbation and return the
    namsfc path of the new file. The source is never modified."""
    case = Path(state.case_dir)
    source = case / namsfc["fntsfc"]
    tree, node, variable, native, sst = _monthly(source)
    sst = sst.assign_coords(lon=sst.lon % 360.0)
    sic = _on_grid(_monthly(case / namsfc["fnaisc"])[-1], sst)
    mask = open_grib(case / namsfc["fnmskh"]).leaves[0]
    land = next(iter(mask.data_vars.values())).squeeze(drop=True)
    land = _on_grid(land.rename(latitude="lat", longitude="lon").load(), sst)

    new = perturb_sst(
        sst,
        sic,
        land,
        delta=config.delta,
        months=config.months,
        lat=config.lat,
        lon=config.lon,
        taper=config.taper,
        gradient_k_per_degree=config.gradient_k_per_degree,
        seasonal_weights=config.seasonal_weights,
    )
    node[variable] = native.copy(data=new.values[:, np.newaxis])

    name = Path(namsfc["fntsfc"]).with_suffix("").name + ".sstpert.grb"
    destination = Path(state.fix) / "sst_perturbation" / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.unlink(missing_ok=True)
    save_grib(tree, destination, source)
    log.info(
        "SST climatology perturbed, largest change %.2f K: %s",
        float(abs(new - sst).max()),
        destination,
    )
    return f"FIXED/sst_perturbation/{name}"


def main(config: Config, state: FV3State) -> dict[str, dict]:
    """At the cold start, write a perturbed copy of the SST climatology the namelist
    points at and point namsfc at the copy. Restart segments keep the file and the
    namelist."""
    namsfc = open_nml(Path(state.case_dir) / "input.nml")["namsfc"]
    fntsfc = write_perturbed_sst(config, state=state, namsfc=namsfc)
    return {"namsfc": {"fntsfc": fntsfc}}
