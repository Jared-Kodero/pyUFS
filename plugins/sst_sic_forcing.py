"""PAMIP experiments (Smith et al. 2019) and user SST, sea-ice and land-mask files that
replace the SHiELD surface climatologies. Settings: Config."""

from __future__ import annotations

import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import xarray as xr
from fv3_utils import copy_path, ic_filename, open_yaml
from grib_io import open_grib, save_grib
from latlon_to_fv3 import fill_nearest, ll_regrid, load_grid, to_fv3_grid
from scipy import ndimage

if TYPE_CHECKING:
    from fv3_state import FV3State

log = logging.getLogger("PLUGINS")

REGISTRY_FILE = Path(__file__).resolve().parent / "pamip_registry.yaml"
BASELINES = ("pamip", "shield", "external")
FIELDS = ("both", "sst", "sic")
PAMIP_EXPERIMENTS: dict[str, str] = {
    "1.1": "pdSST-pdSIC",
    "1.2": "piSST-piSIC",
    "1.3": "piSST-pdSIC",
    "1.4": "futSST-pdSIC",
    "1.5": "pdSST-piArcSIC",
    "1.6": "pdSST-futArcSIC",
    "1.7": "pdSST-piAntSIC",
    "1.8": "pdSST-futAntSIC",
    "1.9": "pdSST-pdSICSIT",
    "1.10": "pdSST-futArcSICSIT",
    "2.1": "pa-pdSIC",
    "2.2": "pa-piArcSIC",
    "2.3": "pa-futArcSIC",
    "2.4": "pa-piAntSIC",
    "2.5": "pa-futAntSIC",
    "3.1": "pdSST-futOkhotskSIC",
    "3.2": "pdSST-futBKSeasSIC",
    "4.1": "modelSST-pdSIC",
    "4.2": "modelSST-futArcSIC",
    "5.1": "amip-climSST",
    "5.2": "amip-climSIC",
    "6.1": "pa-pdSIC-ext",
    "6.2": "pa-futArcSIC-ext",
    "6.3": "pa-futAntSIC-ext",
}

CONTROL = "1.1"
FORCING_VARYING = ("5.1", "5.2")
SOM_RESTORE_DAYS = 90.0
EXTERNAL_FILES = {
    "external_sst": "fntsfc",
    "external_sic": "fnaisc",
    "external_mask": "fnmskh",
}

SST_FILE = "RTGSST.1982.2012.monthly.clim.grb"
ICE_FILE = "CFSR.SEAICE.1982.2012.monthly.clim.grb"
LAND_FILE = "seaice_newland.grb"
SST_MIN_K, SST_MAX_K = 271.2, 313.0
AISLIM = 0.15
LAND_FLAG = 1.0
LAKE_CELLS = 500

DAYHF = np.array(
    [
        15.5,
        45.0,
        74.5,
        105.0,
        135.5,
        166.0,
        196.5,
        227.5,
        258.0,
        288.5,
        319.0,
        349.5,
        380.5,
    ]
)
TGICE = 271.2
SIHNEW = 0.2
T_MELT = 273.16
ZORL_NEWICE = 1.0


@dataclass
class Config:
    """The `sst_sic_forcing` section. The external_* files are GRIB files in the format of the
    SHiELD climatologies they replace."""

    experiment: str | None = None  # quoted text such as "1.6"
    baseline: str | None = None  # pamip, shield or external
    fields: str | None = None  # both, sst or sic
    forcing_year: int = 2000
    external_sst: str | None = None
    external_sic: str | None = None
    external_mask: str | None = None

    def __post_init__(self) -> None:
        if self.experiment is not None and (
            self.experiment not in PAMIP_EXPERIMENTS
            or self.experiment not in open_yaml(REGISTRY_FILE)["experiments"]
        ):
            raise ValueError(
                f"`experiment` must be one of {tuple(PAMIP_EXPERIMENTS)} with files in "
                + f"{REGISTRY_FILE.name}, as quoted text. Got {self.experiment!r}"
            )
        if self.baseline is not None and self.baseline not in BASELINES:
            raise ValueError(
                f"`baseline` must be one of {BASELINES}. Got {self.baseline!r}"
            )
        if self.fields is not None and self.fields not in FIELDS:
            raise ValueError(f"`fields` must be one of {FIELDS}. Got {self.fields!r}")
        if self.baseline == "external":
            missing = [key for key in EXTERNAL_FILES if not getattr(self, key)]
            if missing:
                raise ValueError(
                    f"`baseline: external` requires all external files. Not set: {missing}"
                )


def stage_external_files(config: Any, *, state: Any) -> dict[str, dict]:
    """Copy the external files to FIXED/external and point namsfc at the copies."""
    namsfc = {}
    for key, entry in EXTERNAL_FILES.items():
        if not getattr(config, key):
            continue
        path = Path(os.path.expandvars(getattr(config, key))).expanduser()
        destination = Path(state.fix) / "external" / path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.unlink(missing_ok=True)
        shutil.copyfile(path.resolve(), destination)
        namsfc[entry] = f"FIXED/external/{path.name}"
    return {"namsfc": namsfc}


def forcing_year(config: Any) -> int | None:
    """Year of the fixed CO2 forcing, or None when CO2 follows the run years."""
    if config.experiment is None or config.experiment in FORCING_VARYING:
        return None
    return config.forcing_year


def experiment_settings(config: Any, *, state: Any) -> dict[str, dict]:
    """Write the boundary files and return the namelist settings of the experiment."""
    fields, files = write_boundary_files(config=config, state=state)
    if state.restart_no == 0:
        set_cold_start_surface(fields, state=state)

    # Sea-ice mask and concentration follow the PAMIP FIXED climatologies at every
    # surface cycle; fsicl covers points already classified as ice (non-open-ocean
    # branch of the sfcsub merge). The SST is set by the slab ocean (som_mlm.F90) at
    # open-water points, which restores it toward the SST climatology (restore_method 1)
    # with time scale SOM_RESTORE_DAYS; with do_ocean the surface cycle no longer
    # overwrites it, and ftsfs only acts on ts_clim_iano, which method 1 does not use.
    # Beyond 60 degrees the slab needs maxlat and the quasi sea-ice albedo switched
    # off (som_mlm.F90).
    physics = {
        "use_ext_sst": False,
        "nstf_name": [0, 0, 1, 0, 5],
        "do_ocean": True,
        "disable_radiation_quasi_sea_ice": True,
    }
    year = forcing_year(config)
    if year is not None:
        # Fixed CO2 forcing, e.g. ictm = 20200 for the CO2 of year 2020
        physics["ictm"] = year * 10
    return {
        "namsfc": {"faiss": 0, "fsics": 0, "fsicl": 0, **files},
        "gfs_physics_nml": physics,
        "ocean_nml": {
            "ocean_option": "SOM",
            "mld_option": "obs",
            "mld_obs_ratio": 1.0,
            "restore_method": 1,
            "sst_restore_tscale": SOM_RESTORE_DAYS,
            "start_lat": -90.0,
            "end_lat": 90.0,
            "maxlat": 90.0,
        },
    }


def write_boundary_files(
    *,
    config: Any,
    state: Any,
) -> tuple[xr.Dataset, dict[str, str]]:
    """Write SST and sea-ice climatologies of the PAMIP experiment to FIXED/PAMIP.

    Returns the fields and the namsfc entries pointing at the files."""
    experiment = config.experiment
    baseline = config.baseline or "pamip"
    fields = config.fields or "both"
    registry = open_yaml(REGISTRY_FILE)["experiments"]
    entry, control = registry[experiment], registry[CONTROL]
    family = entry["family"]

    if baseline == "external":
        base_files = {
            kind: Path(state.fix) / "external" / Path(getattr(config, key)).name
            for kind, key in (
                ("sst", "external_sst"),
                ("sic", "external_sic"),
                ("land", "external_mask"),
            )
        }
    else:
        am_dir = Path(state.fix_src) / "am"
        base_files = {
            "sst": am_dir / SST_FILE,
            "sic": am_dir / ICE_FILE,
            "land": am_dir / LAND_FILE,
        }

    pamip = {}
    for kind in ("sst", "sic"):
        chosen = entry if fields in ("both", kind) else control
        read = {}
        for role, spec in (("experiment", chosen[kind]), ("control", control[kind])):
            variable, source = spec["variable_id"], spec["source_id"]
            path = (
                Path(state.fix_src)
                / "external"
                / family
                / source
                / variable
                / f"{variable}_input4MIPs_SSTsAndSeaIce_PAMIP_{source}_gn_{spec['period']}.nc"
            )
            if not path.is_file():
                raise FileNotFoundError(f"PAMIP file {path} not found.")
            with xr.open_dataset(
                path, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True)
            ) as ds:
                da = ds[variable].squeeze(drop=True).load()
            da = da.assign_coords(time=da.time.dt.month, lon=da.lon % 360.0)
            da = da.rename(time="month").sortby(["month", "lat", "lon"])
            da = da.where(abs(da) < 1e10)
            read[role] = da.clip(0.0, 1.0) if kind == "sic" else da
        if baseline == "pamip":
            pamip[kind] = read["experiment"]
        else:
            with xr.set_options(arithmetic_join="exact"):
                pamip[kind] = read["experiment"] - read["control"]

    node = open_grib(base_files["land"]).leaves[0]
    land = next(iter(node.data_vars.values())).squeeze(drop=True)
    land = land.rename(latitude="lat", longitude="lon")
    land = land.assign_coords(lon=land.lon % 360.0).sortby(["lat", "lon"]).load()
    labels, count = ndimage.label(land.values < 0.5)
    size = ndimage.sum(labels > 0, labels, np.arange(1, count + 1))
    lake = land.copy(data=np.isin(labels, 1 + np.flatnonzero(size < LAKE_CELLS)))
    land = land.where(~lake, 1.0)
    ocean_pamip = ll_regrid(land, pamip["sic"]) < 0.5
    pamip["sic"] = pamip["sic"].where(ocean_pamip)
    if baseline != "pamip":
        pamip["sst"] = pamip["sst"].where(ocean_pamip)

    poles = [-90.0, *pamip["sst"].lat.values, 90.0]
    pamip = {
        kind: da.pad(lat=1, mode="edge").assign_coords(lat=poles)
        for kind, da in pamip.items()
    }
    land = land.reindex(lat=[-90.0, *land.lat.values, 90.0], method="nearest")
    lake = lake.reindex(lat=land.lat, method="nearest").astype("float32")

    tag = (
        f"{family}_{experiment}"
        if baseline == "pamip"
        else f"{family}_{baseline}_{experiment}"
    )
    if fields != "both":
        tag = f"{tag}_{fields}"
    out_dir = Path(state.fix) / family
    out_dir.mkdir(parents=True, exist_ok=True)
    out, base, names = {}, {}, {}

    for kind, template in (("sst", base_files["sst"]), ("sic", base_files["sic"])):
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
        new = fill_nearest(ll_regrid(pamip[kind], grid)).assign_coords(
            lat=base[kind].lat, lon=base[kind].lon
        )
        ocean = (
            ll_regrid(land, grid).assign_coords(lat=base[kind].lat, lon=base[kind].lon)
            < 0.5
        )
        inland = (
            ll_regrid(lake, grid).assign_coords(lat=base[kind].lat, lon=base[kind].lon)
            > 0.5
        )

        if kind == "sic" and baseline == "pamip":
            out[kind] = new.clip(0.0, 1.0).where(
                ocean & (base[kind] <= LAND_FLAG), base[kind]
            )
        elif kind == "sic":
            out[kind] = (
                (base[kind] + new)
                .clip(0.0, 1.0)
                .where(ocean & (base[kind] <= LAND_FLAG), base[kind])
            )
        elif baseline == "pamip":
            out[kind] = new.where(~inland, base[kind])
        else:
            inside = ocean & (base[kind] >= SST_MIN_K) & (base[kind] <= SST_MAX_K)
            freezing = base[kind].where(inside).min(("lat", "lon"))
            out[kind] = (
                (base[kind] + new).clip(freezing, SST_MAX_K).where(inside, base[kind])
            )

        names[kind] = (SST_FILE if kind == "sst" else ICE_FILE).replace(
            "1982.2012", tag
        )
        node[variable] = native.copy(data=out[kind].values[:, np.newaxis])
        destination = out_dir / names[kind]
        destination.unlink(missing_ok=True)
        save_grib(tree, destination, template)

    if state.restart_no == 0:
        try:
            import cartopy
            import cartopy.crs as ccrs
            import matplotlib

            matplotlib.use("Agg")
            carto = Path(state.fix_src) / "external" / "CARTOPY"
            if carto.is_dir():
                cartopy.config["pre_existing_data_dir"] = carto
                cartopy.config["data_dir"] = carto
            for kind, cmap, label in (
                ("sst", "RdBu_r", "SST difference (K)"),
                ("sic", "RdBu", "Sea-ice fraction difference"),
            ):
                figure = Path(state.submit_dir) / f"pamip_{tag}_{kind}_change.png"
                lock = figure.with_suffix(".lock")
                try:
                    if figure.exists():
                        continue
                    lock.touch(exist_ok=False)
                except FileExistsError:
                    continue
                try:
                    diff = (out[kind] - base[kind]).sortby("month")
                    step = max(diff.sizes["lon"] // 720, 1)
                    blocks = diff.coarsen(lat=step, lon=step, boundary="trim")
                    high, low = blocks.max(), blocks.min()
                    diff = high.where(high >= -low, low)
                    diff = diff.assign_coords(
                        lon=(diff.lon + 180.0) % 360.0 - 180.0
                    ).sortby("lon")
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
                        f"{names[kind].removesuffix('.monthly.clim.grb')} - "
                        + f"{base_files[kind].name.removesuffix('.monthly.clim.grb')}: "
                        + f"largest change {float(abs(out[kind] - base[kind]).max()):.3g}"
                    )
                    grid.fig.savefig(figure, dpi=300, bbox_inches="tight")
                finally:
                    lock.unlink(missing_ok=True)
        except Exception:
            log.exception("PAMIP change figure failed; continuing")

    files = {
        "fntsfc": f"FIXED/{family}/{names['sst']}",
        "fnaisc": f"FIXED/{family}/{names['sic']}",
    }
    if baseline == "pamip":
        return xr.Dataset({"sst": pamip["sst"], "sic": pamip["sic"]}), files
    sic = out["sic"].where(out["sic"] <= LAND_FLAG)
    sst = out["sst"].reindex(lat=sic.lat, lon=sic.lon, method="nearest")
    return xr.Dataset({"sst": sst.where(sic.notnull()), "sic": sic}), files


def set_cold_start_surface(
    fields: xr.Dataset,
    *,
    state: Any,
) -> None:
    """Set SST and sea ice of surface files to start date fields."""
    date = pd.Timestamp(state.init_datetime)
    rjday = date.dayofyear + date.hour / 24.0
    fields = fields.sortby("month")
    cycle = xr.concat([fields, fields.isel(month=[0])], "month")
    cycle = cycle.assign_coords(day=("month", DAYHF)).swap_dims(month="day")
    now = fill_nearest(cycle.interp(day=rjday + 365.0 * (rjday < DAYHF[0])))

    tiles = (
        [1]
        if state.gtype in ("regional_gfdl", "regional_esg")
        else list(range(1, 7 + state.n_nests))
    )
    for tile in tiles:
        filename = ic_filename("sfc", tile, state.gtype)
        path = Path(state.input) / filename
        grid_file = Path(state.ic_data) / "perts" / f"tile.{tile}.grid.nc"
        out = to_fv3_grid(now, load_grid(path, grid_file), periodic=True)
        with xr.open_dataset(path, decode_cf=False, engine="netcdf4") as handle:
            ds = handle.load()
        slmsk = ds["slmsk"]
        sst_t, sic_t = (
            slmsk.copy(data=out[v].transpose(*slmsk.dims).values)
            for v in ("sst", "sic")
        )
        valid = (slmsk != 1) & sst_t.notnull() & sic_t.notnull()
        sst_c, sic_c = sst_t.clip(SST_MIN_K, SST_MAX_K), sic_t.clip(0.0, 1.0)
        ice = valid & (sic_c >= AISLIM)
        water = valid & ~ice
        stay, new = ice & (slmsk == 2), ice & (slmsk != 2)
        changed = new | (water & (slmsk == 2))

        fice = xr.where(water, 0.0, xr.where(ice, sic_c, ds["fice"]))
        reset = new | (stay & ~(ds["hice"] > 0.0))
        hice = xr.where(water, 0.0, xr.where(reset, SIHNEW, ds["hice"]))
        tisfc = xr.where(
            water,
            sst_c,
            xr.where(
                new, TGICE, xr.where(stay, ds["tisfc"].clip(max=T_MELT), ds["tisfc"])
            ),
        )
        tsea = xr.where(
            water, sst_c, xr.where(ice, fice * tisfc + (1.0 - fice) * TGICE, ds["tsea"])
        )

        update = {
            "slmsk": xr.where(water, 0.0, xr.where(ice, 2.0, slmsk)),
            "tsea": tsea,
            "fice": fice,
            "hice": hice,
            "tisfc": tisfc,
            "sheleg": ds["sheleg"].where(~changed, 0.0),
            "snwdph": ds["snwdph"].where(~changed, 0.0),
            "zorl": ds["zorl"].where(~changed, ZORL_NEWICE),
            "stc": ds["stc"].where(~changed, TGICE),
        }
        for v, a in update.items():
            a = a.transpose(*ds[v].dims).astype(ds[v].dtype)
            a.attrs = {k: x for k, x in ds[v].attrs.items() if k != "checksum"}
            a.encoding = ds[v].encoding
            ds[v] = a
        backup = Path(state.ic_data) / "perts" / f"{filename.stem}.pamip.original.nc"
        if not backup.exists():
            copy_path(path, backup)
        ds.to_netcdf(path, engine="netcdf4")


def main(config: Config, state: FV3State) -> dict[str, dict]:
    """At the cold start, stage the external files and the experiment and return the
    namelist settings. Restart segments keep the files and the namelist."""
    settings = stage_external_files(config, state=state)
    if config.experiment is not None:
        for group, entries in experiment_settings(config, state=state).items():
            settings.setdefault(group, {}).update(entries)
    return settings
