#!/usr/bin/env python3
"""Add the change of a PAMIP experiment to baseline SST and sea-ice climatologies.

The change is the experiment minus the control 1.1 of tools/scripts/pamip_registry.yaml, read from the
files that tools/scripts/get_pamip.py stores in <root>/external/PAMIP. It is regridded to the grid of each
baseline file and added at ocean points of the mask file (water bodies smaller than 2e5 km2, such
as the Great Lakes, count as land; the Caspian and the Black Sea do not). Sea ice is clipped to
0 to 1 and SST to the lowest baseline SST of the month and 313 K. A field that is not in --fields
keeps its baseline values.

The baseline files are GRIB files in the format of the SHiELD climatologies (RTGSST, CFSR.SEAICE,
seaice_newland, or the files of tools/scripts/make_esa_sst.py). Output, in <root>/external/PAMIP and written
through the messages of the baseline files, with two figures of the change of each field (the
monthly maps, <file name>_change.png, and the annual and JJA mean maps with the zonal mean over
ocean, <file name>_mean_change.png)::

    <SST file name>.PAMIP_<experiment>[_sst|_sic].grb
    <SIC file name>.PAMIP_<experiment>[_sst|_sic].grb

Usage::

    python tools/scripts/make_pamip_forcing.py --root /path/to/fix_src --experiment 1.6 \\
        --sst-file sst.grb --sic-file sic.grb --mask-file mask.grb [--fields sst sic]

Point sst_file and sic_file of the sst_sic_forcing plugin at the output.
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import xarray as xr
import yaml
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "core"))
from grib_io import open_grib, save_grib
from latlon_to_fv3 import fill_nearest, ll_regrid

log = logging.getLogger(__name__)

FIX = Path(__file__).resolve().parent.parent.parent / "fix"
ESA_FILES = {
    "sst": "sst.ESACCI_1991_2020.monthly.clim.grb",
    "sic": "sic.ESACCI_1991_2020.monthly.clim.grb",
    "mask": "landmask.ESACCI.grb",
}

REGISTRY = Path(__file__).resolve().parent / "pamip_registry.yaml"
CONTROL = "1.1"
FIELDS = ("sst", "sic")
SST_MIN_K, SST_MAX_K = 271.2, 313.0
LAND_FLAG = 1.0
LAKE_KM2 = 2.0e5  # above Lake Michigan-Huron (1.2e5), below the Caspian (3.7e5)
R_EARTH_KM = 6371.0


def read_change(
    root: Path, experiment: str, fields: list[str]
) -> dict[str, xr.DataArray]:
    """Experiment minus control of the monthly PAMIP SST (K) and sea-ice fraction."""
    registry = yaml.safe_load(REGISTRY.read_text())["experiments"]
    entry, control = registry[experiment], registry[CONTROL]
    change = {}
    for kind in FIELDS:
        chosen = entry if kind in fields else control
        read = {}
        for role, spec in (("experiment", chosen[kind]), ("control", control[kind])):
            variable, source = spec["variable_id"], spec["source_id"]
            path = (
                root
                / "external"
                / entry["family"]
                / "src"
                / source
                / variable
                / f"{variable}_input4MIPs_SSTsAndSeaIce_PAMIP_{source}_gn_{spec['period']}.nc"
            )
            if not path.is_file():
                raise FileNotFoundError(f"PAMIP file {path} not found.")
            log.info("Reading the %s %s: %s", role, kind, path)
            with xr.open_dataset(
                path, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True)
            ) as ds:
                da = ds[variable].squeeze(drop=True).load()
            da = da.assign_coords(time=da.time.dt.month, lon=da.lon % 360.0)
            da = da.rename(time="month").sortby(["month", "lat", "lon"])
            da = da.where(abs(da) < 1e10)
            read[role] = da.clip(0.0, 1.0) if kind == "sic" else da
        with xr.set_options(arithmetic_join="exact"):
            change[kind] = read["experiment"] - read["control"]
    return change


def load_land(mask_file: Path) -> xr.DataArray:
    """Land mask (1 on land) on longitudes 0 to 360, with water bodies smaller than LAKE_KM2 as
    land. Water bodies continue across the 0/360 meridian."""
    node = open_grib(mask_file).leaves[0]
    land = next(iter(node.data_vars.values())).squeeze(drop=True)
    land = land.rename(latitude="lat", longitude="lon")
    land = land.assign_coords(lon=land.lon % 360.0).sortby(["lat", "lon"]).load()
    labels, count = ndimage.label(land.values < 0.5)
    seam = (labels[:, 0] > 0) & (labels[:, -1] > 0)
    links = coo_matrix(
        (np.ones(seam.sum()), (labels[seam, 0], labels[seam, -1])),
        shape=(count + 1, count + 1),
    )
    labels = np.where(labels > 0, connected_components(links)[1][labels] + 1, 0)
    cell = np.cos(np.deg2rad(land.lat)) * R_EARTH_KM**2
    cell = cell * np.deg2rad(np.diff(land.lat)[0]) * np.deg2rad(np.diff(land.lon)[0])
    area = ndimage.sum(
        cell.broadcast_like(land).values, labels, np.arange(labels.max() + 1)
    )
    return land.where((labels == 0) | (area[labels] >= LAKE_KM2), 1.0)


def add_change(
    root: Path,
    experiment: str,
    fields: list[str],
    sst_file: Path,
    sic_file: Path,
    mask_file: Path,
) -> None:
    """Write the baseline files with the change of the experiment added."""
    family = yaml.safe_load(REGISTRY.read_text())["experiments"][experiment]["family"]
    log.info(
        "PAMIP %s minus %s (control) for %s", experiment, CONTROL, ", ".join(fields)
    )
    log.info("root: %s", root)
    log.info("baseline SST: %s", sst_file)
    log.info("baseline SIC: %s", sic_file)
    log.info("land mask: %s", mask_file)
    change = read_change(root, experiment, fields)

    log.info("Reading the land mask and masking water bodies")
    land = load_land(mask_file)
    ocean_pamip = ll_regrid(land, change["sic"]) < 0.5
    change["sic"] = change["sic"].where(ocean_pamip)
    change["sst"] = change["sst"].where(ocean_pamip)

    poles = [-90.0, *change["sst"].lat.values, 90.0]
    change = {
        kind: da.pad(lat=1, mode="edge").assign_coords(lat=poles)
        for kind, da in change.items()
    }
    land = land.reindex(lat=[-90.0, *land.lat.values, 90.0], method="nearest")

    tag = f"{family}_{experiment}"
    if len(set(fields)) < len(FIELDS):
        tag = f"{tag}_{fields[0]}"
    out_dir = root / "external" / family
    out_dir.mkdir(parents=True, exist_ok=True)
    out, base, names, oceans = {}, {}, {}, {}

    for kind, template in (("sst", sst_file), ("sic", sic_file)):
        tree = open_grib(template)
        node = tree.leaves[0]
        variable = next(iter(node.data_vars))
        native = node[variable]
        base[kind] = (
            native.squeeze(drop=True)
            .assign_coords(month=native.time.dt.month)
            .swap_dims(time="month")
            .rename(latitude="lat", longitude="lon")
            .load()
        )
        grid = base[kind].assign_coords(lon=base[kind].lon % 360.0)
        log.info("Regridding the %s change to the baseline grid (slow for SST)", kind)
        new = fill_nearest(ll_regrid(change[kind], grid)).assign_coords(
            lat=base[kind].lat, lon=base[kind].lon
        )
        ocean = (
            ll_regrid(land, grid).assign_coords(lat=base[kind].lat, lon=base[kind].lon)
            < 0.5
        )
        oceans[kind] = ocean

        if kind == "sic":
            out[kind] = (
                (base[kind] + new)
                .clip(0.0, 1.0)
                .where(ocean & (base[kind] <= LAND_FLAG), base[kind])
            )
        else:
            inside = ocean & (base[kind] >= SST_MIN_K) & (base[kind] <= SST_MAX_K)
            freezing = base[kind].where(inside).min(("lat", "lon"))
            out[kind] = (
                (base[kind] + new).clip(freezing, SST_MAX_K).where(inside, base[kind])
            )

        log.info("Writing the %s file", kind)
        names[kind] = f"{template.stem}.{tag}.grb"
        node[variable] = native.copy(data=out[kind].values[:, np.newaxis])
        destination = out_dir / names[kind]
        destination.unlink(missing_ok=True)
        save_grib(tree, destination, template)
        log.info("Wrote %s", destination)

    try:
        plot_change(root, out, base, names, out_dir)
        plot_mean_change(root, out, base, oceans, names, out_dir)
    except Exception:
        log.exception("Change figure failed; continuing")


def plot_change(
    root: Path,
    out: dict[str, xr.DataArray],
    base: dict[str, xr.DataArray],
    names: dict[str, str],
    out_dir: Path,
) -> None:
    """One figure per field: the monthly change from the baseline."""
    import cartopy
    import cartopy.crs as ccrs
    import matplotlib

    matplotlib.use("Agg")
    carto = root / "external" / "CARTOPY"
    if carto.is_dir():
        cartopy.config["pre_existing_data_dir"] = carto
        cartopy.config["data_dir"] = carto
    for kind, cmap, label in (
        ("sst", "RdBu_r", "SST difference (K)"),
        ("sic", "RdBu", "Sea-ice fraction difference"),
    ):
        diff = (out[kind] - base[kind]).sortby("month")
        step = max(diff.sizes["lon"] // 720, 1)
        blocks = diff.coarsen(lat=step, lon=step, boundary="trim")
        high, low = blocks.max(), blocks.min()
        diff = high.where(high >= -low, low)
        diff = diff.assign_coords(lon=(diff.lon + 180.0) % 360.0 - 180.0).sortby("lon")
        top = max(float(abs(diff).quantile(0.999)), 1e-3)
        unit = 10.0 ** np.floor(np.log10(top))
        limit = np.ceil(top / unit) * unit
        grid = diff.plot(
            x="lon",
            y="lat",
            col="month",
            col_wrap=4,
            transform=ccrs.PlateCarree(),
            subplot_kws={"projection": ccrs.Robinson()},
            cmap=cmap,
            vmin=-limit,
            vmax=limit,
            size=2.4,
            aspect=1.55,
            rasterized=True,
            add_colorbar=False,
        )
        for ax in grid.axs.flat:
            ax.coastlines(linewidth=0.4)
        grid.fig.set_layout_engine("constrained")
        grid.fig.colorbar(
            grid.axs.flat[0].collections[0],
            ax=list(grid.axs.flat),
            orientation="horizontal",
            label=label,
            shrink=0.5,
        )
        grid.fig.suptitle(
            f"{names[kind].removesuffix('.grb')}: "
            + f"largest change {float(abs(out[kind] - base[kind]).max()):.3g}"
        )
        grid.fig.savefig(
            out_dir / f"{names[kind].removesuffix('.grb')}_change.png",
            dpi=300,
            bbox_inches="tight",
        )


def plot_mean_change(
    root: Path,
    out: dict[str, xr.DataArray],
    base: dict[str, xr.DataArray],
    oceans: dict[str, xr.DataArray],
    names: dict[str, str],
    out_dir: Path,
) -> None:
    """One figure per field: maps of the annual and JJA mean change, and the zonal mean
    change over ocean points by latitude for the annual, JJA and DJF means."""
    import cartopy
    import cartopy.crs as ccrs
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    carto = root / "external" / "CARTOPY"
    if carto.is_dir():
        cartopy.config["pre_existing_data_dir"] = carto
        cartopy.config["data_dir"] = carto
    seasons = {"annual": range(1, 13), "JJA": (6, 7, 8), "DJF": (12, 1, 2)}
    for kind, cmap, label in (
        ("sst", "RdBu_r", "SST change (K)"),
        ("sic", "RdBu", "Sea-ice fraction change"),
    ):
        diff = (out[kind] - base[kind]).sortby("lat")
        mean = {k: diff.sel(month=list(m)).mean("month") for k, m in seasons.items()}
        step = max(diff.sizes["lon"] // 720, 1)
        top = max(
            float(abs(mean["annual"]).quantile(0.999)),
            float(abs(mean["JJA"]).quantile(0.999)),
            1e-3,
        )
        unit = 10.0 ** np.floor(np.log10(top))
        limit = np.ceil(top / unit) * unit
        fig = plt.figure(figsize=(13, 4.2), layout="constrained")
        grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.8])
        image = None
        for column, season in enumerate(("annual", "JJA")):
            ax = fig.add_subplot(grid[column], projection=ccrs.Robinson())
            field = mean[season].coarsen(lat=step, lon=step, boundary="trim").mean()
            field = field.assign_coords(lon=(field.lon + 180.0) % 360.0 - 180.0)
            image = field.sortby("lon").plot(
                ax=ax,
                x="lon",
                y="lat",
                transform=ccrs.PlateCarree(),
                cmap=cmap,
                vmin=-limit,
                vmax=limit,
                rasterized=True,
                add_colorbar=False,
            )
            ax.coastlines(linewidth=0.4)
            ax.set_title(f"{season} mean")
        fig.colorbar(
            image, ax=fig.axes[:2], orientation="horizontal", label=label, shrink=0.6
        )
        ax = fig.add_subplot(grid[2])
        for season, change in mean.items():
            zonal = change.where(oceans[kind]).mean("lon")
            ax.plot(zonal.lat, zonal, label=season)
        ax.axhline(0.0, color="0.6", linewidth=0.8)
        ax.set_xlabel("Latitude")
        ax.set_ylabel(label)
        ax.set_xlim(-90, 90)
        ax.set_title("Zonal mean over ocean")
        ax.legend()
        stem = names[kind].removesuffix(".grb")
        fig.suptitle(stem)
        fig.savefig(out_dir / f"{stem}_mean_change.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--root",
        type=Path,
        default=FIX,
        help="fix_src directory (default: <pyUFS>/fix)",
    )
    parser.add_argument(
        "--experiment",
        required=True,
        choices=list(yaml.safe_load(REGISTRY.read_text())["experiments"]),
    )
    parser.add_argument("--fields", nargs="+", choices=FIELDS, default=list(FIELDS))
    parser.add_argument(
        "--sst-file", type=Path, help="default: <root>/external/ESA/<ESA sst file>"
    )
    parser.add_argument(
        "--sic-file", type=Path, help="default: <root>/external/ESA/<ESA sic file>"
    )
    parser.add_argument(
        "--mask-file", type=Path, help="default: <root>/external/ESA/<ESA mask file>"
    )
    args = parser.parse_args()
    args.root = args.root.resolve()
    for key, name in ESA_FILES.items():
        if getattr(args, f"{key}_file") is None:
            setattr(args, f"{key}_file", args.root / "external" / "ESA" / name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    add_change(
        args.root,
        args.experiment,
        args.fields,
        args.sst_file.resolve(),
        args.sic_file.resolve(),
        args.mask_file.resolve(),
    )


if __name__ == "__main__":
    main()
