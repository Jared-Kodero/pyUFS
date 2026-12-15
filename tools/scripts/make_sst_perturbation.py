#!/usr/bin/env python3
"""Add an anomaly to the ice-free open-water SST of a monthly SST climatology.

The anomaly is a mean (`--delta`) plus a meridional tilt of zero area mean
(`--gradient`) over a latitude and longitude box with tapered edges, in the months
`--months` or the monthly amplitudes `--seasonal-weights`. Only ocean points that
are ice free in that month of the sea-ice file change. The SST is limited to 271.2
to 313 K; a tilt that would leave these bounds is an error.

The files are GRIB files in the format of the SHiELD climatologies. Output, in
<root>/external/SST_PERTURBATION and written through the messages of the SST file::

    <SST file name>.<tag>.grb

Usage::

    python tools/scripts/make_sst_perturbation.py --root /path/to/fix_src --sst-file sst.grb \
        --sic-file sic.grb --mask-file mask.grb --delta 2 --tag jja_p2K

Point sst_file of the sst_sic_forcing plugin at the output.
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "core"))
from grib_io import open_grib, save_grib
from latlon_to_fv3 import ll_regrid

log = logging.getLogger(__name__)

FIX = Path(__file__).resolve().parent.parent.parent / "fix"
ESA_FILES = {
    "sst": "sst.ESACCI_1991_2020.monthly.clim.grb",
    "sic": "sic.ESACCI_1991_2020.monthly.clim.grb",
    "mask": "landmask.ESACCI.grb",
}

AISLIM = 0.01  # Effectively ice-free, rather than the 15% sea-ice-extent threshold.
SST_MIN_K, SST_MAX_K = 271.2, 313.0
TINY = 1e-9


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--root",
        type=Path,
        default=FIX,
        help="fix_src directory (default: <pyUFS>/fix)",
    )
    parser.add_argument(
        "--sst-file", type=Path, help="default: <root>/external/ESA/<ESA sst file>"
    )
    parser.add_argument(
        "--sic-file", type=Path, help="default: <root>/external/ESA/<ESA sic file>"
    )
    parser.add_argument(
        "--mask-file", type=Path, help="default: <root>/external/ESA/<ESA mask file>"
    )
    parser.add_argument("--tag", required=True, help="added to the output file name")
    parser.add_argument("--delta", type=float, required=True, help="K, negative cools")
    parser.add_argument("--months", type=int, nargs="+", default=[6, 7, 8])
    parser.add_argument("--lat", type=float, nargs=2, default=[50.0, 80.0])
    parser.add_argument("--lon", type=float, nargs=2, help="west east, 0 to 360")
    parser.add_argument("--taper", type=float, default=5.0, help="degrees")
    parser.add_argument("--gradient", type=float, default=0.0, help="K per degree")
    parser.add_argument("--seasonal-weights", type=float, nargs=12)
    args = parser.parse_args()
    args.root = args.root.resolve()
    for key, name in ESA_FILES.items():
        if getattr(args, f"{key}_file") is None:
            setattr(args, f"{key}_file", args.root / "external" / "ESA" / name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")

    tree, node, variable, native, sst = _monthly(args.sst_file)
    sst = sst.assign_coords(lon=sst.lon % 360.0)
    sic = _on_grid(_monthly(args.sic_file)[-1], sst)
    mask = open_grib(args.mask_file).leaves[0]
    land = next(iter(mask.data_vars.values())).squeeze(drop=True)
    land = _on_grid(land.rename(latitude="lat", longitude="lon").load(), sst)

    new = perturb_sst(
        sst,
        sic,
        land,
        delta=args.delta,
        months=args.months,
        lat=args.lat,
        lon=args.lon,
        taper=args.taper,
        gradient_k_per_degree=args.gradient,
        seasonal_weights=args.seasonal_weights,
    )
    node[variable] = native.copy(data=new.values[:, np.newaxis])

    destination = (
        args.root
        / "external"
        / "SST_PERTURBATION"
        / f"{args.sst_file.stem}.{args.tag}.grb"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.unlink(missing_ok=True)
    save_grib(tree, destination, args.sst_file)
    log.info(
        "Wrote %s, largest change %.2f K", destination, float(abs(new - sst).max())
    )


if __name__ == "__main__":
    main()
