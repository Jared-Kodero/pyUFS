#!/usr/bin/env python3
"""Add an idealized sea-ice loss, with the SST of the water it frees, to SST and sea-ice climatologies.

The ice retreats by --ice-perturbation (negative) at the pole, with the profile sin(|lat|)**k of Wu
and Smith (2016, J. Climate, doi:10.1175/JCLI-D-15-0602.1), k such that the change is half its polar
value at --half-latitude. It acts in --months (default 8 9 10, as ice loss is greatest in late summer
and autumn, Deser et al. 2010, J. Climate, doi:10.1175/2009JCLI3053.1; the month on either side gets
half) of the --hemispheres (the south six months shifted), at ocean points of the mask file (water
bodies smaller than 2e5 km2 count as land, as in make_pamip_forcing.py). Ice only retreats. The
winter warming of the air is not imposed: it follows from the heat the open water releases (Screen and
Simmonds 2010, Nature, doi:10.1038/nature09051; Dai et al. 2019, Nat. Commun.,
doi:10.1038/s41467-018-07954-9).

The SST changes only where ice is removed, as in PAMIP (Smith et al. 2019, GMD,
doi:10.5194/gmd-12-1139-2019): a cell warms by --open-water-warming (K, default 3, about the local
SST rise of a coupled run with ice loss like 2007 and 2012, Petrie et al. 2015) times the fraction of
its ice that it loses, so the SST under remaining ice keeps its baseline value. Optionally
--subpolar-warming (K, default 0) warms the ocean that is ice free after the loss, in all months,
tapering equatorward to half at --subpolar-latitude. It is the only change that reaches the latitudes
of the NE US directly, and no source fixes its size, so use it as a sensitivity.

The files are GRIB files in the format of the SHiELD climatologies. Output, in
<root>/external/SST_ICE and written through the messages of the baseline files, one
SST file and one SIC file, both always written::

    <SST file name>.<tag>.<months>.grb
    <SIC file name>.<tag>.<months>.grb

with <months> as Aug-Oct for consecutive months or Jan_Mar_Jul otherwise.

--fields (sst, sic; default both) selects the fields that change; the other is written with its
baseline values. The 70-90N mean change is logged, to calibrate the amplitudes against a target.

In SHiELD (SHiELD_physics gsmphys/sfcsub.F, som_mlm.F90) ice is read from the SIC file at each surface
cycle (fhcyc) and a cell is ice if it holds at least 0.15. Water that loses its ice restarts at the
freezing SST (newice, tsfmin) and, with ocean_nml restore_method 2, relaxes to the SST file with the
ftsfs e-folding time of 90 days, so the warming of this tool shows up only after weeks. With
restore_method 1 the SST follows the file. Use the same ocean_nml in both arms.

Usage::

    python tools/scripts/make_sst_perturbation.py --tag ice_loss --ice-perturbation -1 \\
        [--root /path/to/fix_src --sst-file sst.grb --sic-file sic.grb --mask-file mask.grb] \\
        [--fields sst sic] [--open-water-warming 3] [--subpolar-warming 1 --subpolar-latitude 55] \\
        [--half-latitude 70] [--months 8 9 10] [--hemispheres north]

A figure <file name>_mean_change.png of each field is written beside them: maps of the annual and
JJA mean change and the zonal mean change over ocean for the annual, JJA and DJF means.

Point sst_file and sic_file of the sst_sic_forcing plugin at the output and mask_file at the mask
file. The control uses the baseline files with the same namelist.
"""

import argparse
import calendar
import logging
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "core"))
from grib_io import open_grib, save_grib
from latlon_to_fv3 import ll_regrid
from make_pamip_forcing import ESA_FILES, FIX, LAND_FLAG, load_land, plot_mean_change

log = logging.getLogger(__name__)

T0C = 273.15
FIELDS = ("sst", "sic")


def month_label(months: list[int]) -> str:
    """Short month names for file names: Aug-Oct for consecutive months, else Jan_Mar_Jul."""
    months = sorted(set(months))
    names = [calendar.month_abbr[m] for m in months]
    consecutive = months == list(range(months[0], months[-1] + 1))
    return (
        f"{names[0]}-{names[-1]}" if consecutive and len(names) > 1 else "_".join(names)
    )


def polar_profile(
    lat: xr.DataArray, months: list[int], half_latitude: float, hemispheres: str
) -> xr.DataArray:
    """Fraction of the polar change by latitude and month."""
    month = np.arange(1, 13)
    peak = xr.DataArray(np.isin(month, months), coords={"month": month})
    weight = peak + 0.5 * (~peak & (peak.roll(month=1) | peak.roll(month=-1)))
    north = weight * (hemispheres != "south")
    south = weight.roll(month=6) * (hemispheres != "north")
    k = np.log(0.5) / np.log(np.sin(np.deg2rad(half_latitude)))
    return np.sin(np.deg2rad(abs(lat))) ** k * xr.where(lat >= 0, north, south)


def log_arctic(kind: str, change: xr.DataArray, ocean: xr.DataArray) -> None:
    """Log the area-weighted 70-90N mean change over ocean."""
    north = (change.lat >= 70.0).values
    cap = change.isel(lat=north).where(ocean.isel(lat=north))
    cap = cap.weighted(np.cos(np.deg2rad(cap.lat))).mean(("lat", "lon"))
    log.info(
        "70-90N mean %s change: annual %+.2f, JJA %+.2f, DJF %+.2f",
        kind,
        float(cap.mean()),
        float(cap.sel(month=[6, 7, 8]).mean()),
        float(cap.sel(month=[12, 1, 2]).mean()),
    )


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
    """field on the lat/lon grid of `grid`."""
    field = field.assign_coords(lon=field.lon % 360.0).sortby(["lat", "lon"])
    target = grid.assign_coords(lon=grid.lon % 360.0)
    same = all(
        a.size == b.size and np.allclose(a, np.sort(b), atol=1e-3)
        for a, b in ((field.lat, target.lat), (field.lon, target.lon))
    )
    if same:
        field = field.sel(lat=target.lat, lon=target.lon, method="nearest")
    else:
        field = ll_regrid(field, target)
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
    parser.add_argument("--tag", required=True, help="added to the output file names")
    parser.add_argument(
        "--fields",
        nargs="+",
        choices=FIELDS,
        default=list(FIELDS),
        help="fields to change (default: both); both files are always written",
    )
    parser.add_argument(
        "--ice-perturbation",
        type=float,
        default=0.0,
        help="sea-ice fraction change at the pole; negative removes ice",
    )
    parser.add_argument(
        "--open-water-warming",
        type=float,
        default=3.0,
        help="K that the SST of a cell rises when it loses all its ice",
    )
    parser.add_argument(
        "--subpolar-warming",
        type=float,
        default=0.0,
        help="K added to the ocean that is ice free after the loss, in all months",
    )
    parser.add_argument(
        "--half-latitude",
        type=float,
        default=70.0,
        help="degrees where the ice change is half its polar value",
    )
    parser.add_argument(
        "--subpolar-latitude",
        type=float,
        default=55.0,
        help="degrees where the subpolar warming is half its polar value",
    )
    parser.add_argument("--months", type=int, nargs="+", default=[8, 9, 10])
    parser.add_argument(
        "--hemispheres", choices=("north", "south", "both"), default="north"
    )
    args = parser.parse_args()
    args.root = args.root.resolve()
    for key, name in ESA_FILES.items():
        if getattr(args, f"{key}_file") is None:
            setattr(args, f"{key}_file", args.root / "external" / "ESA" / name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")

    log.info(
        "fields %s, ice change %+.2f (half at %.0f N/S), open-water warming %+.2f K, "
        "subpolar warming %+.2f K (half at %.0f N/S), months %s, %s",
        ", ".join(args.fields),
        args.ice_perturbation,
        args.half_latitude,
        args.open_water_warming,
        args.subpolar_warming,
        args.subpolar_latitude,
        args.months,
        args.hemispheres,
    )
    log.info("baseline SST: %s", args.sst_file)
    log.info("baseline SIC: %s", args.sic_file)
    log.info("land mask: %s", args.mask_file)
    land = load_land(args.mask_file)
    sst, sic = _monthly(args.sst_file), _monthly(args.sic_file)
    t0, c0 = sst[-1], sic[-1]
    ocean_t = _on_grid(land, t0) < 0.5
    ocean_c = _on_grid(land, c0) < 0.5

    log.info("Removing the sea ice")
    sea = ocean_c & (c0 <= LAND_FLAG)
    ice = polar_profile(c0.lat, args.months, args.half_latitude, args.hemispheres)
    c1 = (c0 + args.ice_perturbation * ice).clip(0.0, c0).where(sea, c0)

    log.info("Warming the SST of the water that lost its ice")
    c0t = _on_grid(c0.where(sea, 0.0), t0)
    c1t = _on_grid(c1.where(sea, 0.0), t0)
    open_t = ocean_t & (_on_grid(sea.astype("float32"), t0) > 0.5)
    lost = xr.where(
        c0t > 0.0, (c0t - c1t) / c0t, 0.0
    )  # fraction of its ice a cell loses
    subpolar = polar_profile(
        t0.lat, list(range(1, 13)), args.subpolar_latitude, args.hemispheres
    )
    warming = args.open_water_warming * lost
    warming = warming + args.subpolar_warming * subpolar.where(c1t < 0.15, 0.0)
    t1 = t0 + warming.where(open_t, 0.0)
    new = {
        "sst": t1 if "sst" in args.fields else t0,
        "sic": c1 if "sic" in args.fields else c0,
    }

    out_dir = args.root / "external" / "SST_ICE"
    out_dir.mkdir(parents=True, exist_ok=True)
    changed, baseline, names = {}, {}, {}
    for kind, path, (tree, node, variable, native, old) in (
        ("sst", args.sst_file, sst),
        ("sic", args.sic_file, sic),
    ):
        field = new[kind].transpose(*old.dims).sel(month=old.month)
        node[variable] = native.copy(data=field.values[:, np.newaxis])
        destination = out_dir / f"{path.stem}.{args.tag}.{month_label(args.months)}.grb"
        destination.unlink(missing_ok=True)
        save_grib(tree, destination, path)
        log.info(
            "Wrote %s, largest change %.3g", destination, float(abs(field - old).max())
        )
        changed[kind], baseline[kind], names[kind] = field, old, destination.name
    oceans = {"sst": ocean_t, "sic": ocean_c}
    for kind in FIELDS:
        log_arctic(kind, changed[kind] - baseline[kind], oceans[kind])

    log.info("Plotting the mean change")
    try:
        plot_mean_change(args.root, changed, baseline, oceans, names, out_dir)
    except Exception:
        log.exception("Change figure failed; continuing")


if __name__ == "__main__":
    main()
