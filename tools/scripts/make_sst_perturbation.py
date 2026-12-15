#!/usr/bin/env python3
"""Add an idealized polar SST warming and sea-ice loss to SST and sea-ice climatologies.

Both changes have the polar amplification profile sin(|lat|)**k of Wu and Smith (2016, J. Climate,
doi:10.1175/JCLI-D-15-0602.1), with k such that they are half their polar values at
--half-latitude. They apply in the --months (the month on either side gets half; default: all)
of the --hemispheres (the south six months shifted), at ocean points of the mask file (water
bodies smaller than 2e5 km2 count as land, as in make_pamip_forcing.py). Sea ice only retreats:
by --ice-perturbation (negative) and to the largest concentration that the warmed SST allows
(Hurrell et al. 2008, J. Climate, doi:10.1175/2008JCLI2292.1),

    C_max = 1 for T <= -1.8 C,  C_max = (0.729 - (T + 1.8) / 9.328)**(1/3) above,

which is 0 from 5 C. The warming is added at every ocean point, ice covered or not, so water
freed of ice has the warmed SST; Deser et al. (2010, J. Climate, doi:10.1175/2009JCLI3053.1) set
it to the freezing point instead.

The files are GRIB files in the format of the SHiELD climatologies. Output, in
<root>/external/SST_PERTURBATION and written through the messages of the baseline files, one
SST file and one SIC file, both always written::

    <SST file name>.<tag>.grb
    <SIC file name>.<tag>.grb

--fields (sst, sic; default both) selects the fields that change; the other is written with its
baseline values. The sea ice is limited by the warmed SST only when both fields are changed. With
--fields sic the ice changes by --ice-perturbation alone; with --fields sst only the SST is warmed.

Usage::

    python tools/scripts/make_sst_perturbation.py --root /path/to/fix_src --sst-file sst.grb \\
        --sic-file sic.grb --mask-file mask.grb --tag polar3K --polar-warming 3 \\
        [--fields sst sic] [--ice-perturbation -0.2] [--half-latitude 70] [--months 6 7 8] [--hemispheres north]

A figure <file name>_mean_change.png of each field is written beside them: maps of the annual and
JJA mean change and the zonal mean change over ocean for the annual, JJA and DJF means.

Point sst_file and sic_file of the sst_sic_forcing plugin at the output and mask_file at the mask
file. The control uses the baseline files with the same namelist.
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
from make_pamip_forcing import ESA_FILES, FIX, LAND_FLAG, load_land, plot_mean_change

log = logging.getLogger(__name__)

T0C = 273.15
FIELDS = ("sst", "sic")


def polar_profile(lat: xr.DataArray, args: argparse.Namespace) -> xr.DataArray:
    """Fraction of the polar change by latitude and month."""
    month = np.arange(1, 13)
    peak = xr.DataArray(np.isin(month, args.months), coords={"month": month})
    weight = peak + 0.5 * (~peak & (peak.roll(month=1) | peak.roll(month=-1)))
    north = weight * (args.hemispheres != "south")
    south = weight.roll(month=6) * (args.hemispheres != "north")
    k = np.log(0.5) / np.log(np.sin(np.deg2rad(args.half_latitude)))
    return np.sin(np.deg2rad(abs(lat))) ** k * xr.where(lat >= 0, north, south)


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
        "--polar-warming", type=float, default=0.0, help="K added at the pole"
    )
    parser.add_argument(
        "--ice-perturbation",
        type=float,
        default=0.0,
        help="sea-ice fraction change at the pole; negative removes ice",
    )
    parser.add_argument(
        "--half-latitude",
        type=float,
        default=70.0,
        help="degrees where both changes are half their polar values",
    )
    parser.add_argument("--months", type=int, nargs="+", default=list(range(1, 13)))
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
        "fields %s, polar warming %+.2f K, ice change %+.2f, half at %.0f N/S, months %s, %s",
        ", ".join(args.fields),
        args.polar_warming,
        args.ice_perturbation,
        args.half_latitude,
        args.months,
        args.hemispheres,
    )
    log.info("baseline SST: %s", args.sst_file)
    log.info("baseline SIC: %s", args.sic_file)
    log.info("land mask: %s", args.mask_file)
    land = load_land(args.mask_file)
    sst, sic = _monthly(args.sst_file), _monthly(args.sic_file)
    t0, c0 = sst[-1], sic[-1]
    t1, c1 = t0, c0

    if "sst" in args.fields:
        log.info("Warming the SST")
        warming = args.polar_warming * polar_profile(t0.lat, args)
        t1 = t0 + warming.where(_on_grid(land, t0) < 0.5, 0.0)

    if "sic" in args.fields:
        log.info("Changing the sea ice")
        profile = polar_profile(c0.lat, args)
        c1 = (c0 + args.ice_perturbation * profile).clip(0.0, c0)
        if "sst" in args.fields:  # the warmed SST limits the ice
            tc = _on_grid(t1, c0) - T0C
            c_max = xr.where(
                tc <= -1.8, 1.0, np.cbrt((0.729 - (tc + 1.8) / 9.328).clip(min=0.0))
            )
            c1 = xr.where(args.polar_warming * profile > 0, np.fmin(c1, c_max), c1)
        c1 = c1.where((_on_grid(land, c0) < 0.5) & (c0 <= LAND_FLAG), c0)

    out_dir = args.root / "external" / "SST_PERTURBATION"
    out_dir.mkdir(parents=True, exist_ok=True)
    changed, baseline, names = {}, {}, {}
    for kind, path, (tree, node, variable, native, old), new in (
        ("sst", args.sst_file, sst, t1),
        ("sic", args.sic_file, sic, c1),
    ):
        new = new.transpose(*old.dims).sel(month=old.month)
        node[variable] = native.copy(data=new.values[:, np.newaxis])
        destination = out_dir / f"{path.stem}.{args.tag}.grb"
        destination.unlink(missing_ok=True)
        save_grib(tree, destination, path)
        log.info(
            "Wrote %s, largest change %.3g", destination, float(abs(new - old).max())
        )
        changed[kind], baseline[kind], names[kind] = new, old, destination.name

    log.info("Plotting the mean change")
    oceans = {
        "sst": _on_grid(land, t0) < 0.5,
        "sic": _on_grid(land, c0) < 0.5,
    }
    try:
        plot_mean_change(args.root, changed, baseline, oceans, names, out_dir)
    except Exception:
        log.exception("Change figure failed; continuing")


if __name__ == "__main__":
    main()
