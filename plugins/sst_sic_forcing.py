"""SST, sea-ice and land-mask climatologies that replace the SHiELD ones, and the
namelist settings that go with them. Settings: Config."""

from __future__ import annotations

import logging
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import xarray as xr
from fv3_utils import copy_path, ic_filename
from grib_io import open_grib
from latlon_to_fv3 import fill_nearest, load_grid, to_fv3_grid

if TYPE_CHECKING:
    from fv3_state import FV3State

log = logging.getLogger("PLUGINS")

EXTERNAL_FILES = {
    "sst_file": "fntsfc",
    "sic_file": "fnaisc",
    "mask_file": "fnmskh",
}
SST_MIN_K, SST_MAX_K = 271.2, 313.0
AISLIM = 0.15
LAND_FLAG = 1.0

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
    """The `sst_sic_forcing` section. The files are GRIB files in the format of the
    SHiELD climatologies they replace, for example from tools/scripts/make_pamip_forcing.py.
    `experiment_settings` are namelist groups that are applied with them."""

    sst_file: str
    sic_file: str
    mask_file: str
    experiment_settings: dict[str, dict] = field(default_factory=dict)


def stage_external_files(config: Any, *, state: Any) -> dict[str, dict]:
    """Copy the files to FIXED/external and point namsfc at the copies."""
    namsfc = {}
    for key, entry in EXTERNAL_FILES.items():
        path = Path(os.path.expandvars(getattr(config, key))).expanduser()
        destination = Path(state.fix) / "external" / path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.unlink(missing_ok=True)
        shutil.copyfile(path.resolve(), destination)
        namsfc[entry] = f"FIXED/external/{path.name}"
    return {"namsfc": namsfc}


def _monthly(path: Path) -> xr.DataArray:
    node = open_grib(path).leaves[0]
    native = node[next(iter(node.data_vars))]
    return (
        native.squeeze(drop=True)
        .assign_coords(month=native.time.dt.month)
        .swap_dims(time="month")
        .rename(latitude="lat", longitude="lon")
        .load()
    )


def read_fields(namsfc: dict[str, str], *, state: Any) -> xr.Dataset:
    """The monthly SST and sea-ice climatologies that namsfc points at."""
    sic = _monthly(Path(state.case_dir) / namsfc["fnaisc"])
    sic = sic.where(sic <= LAND_FLAG)
    sst = _monthly(Path(state.case_dir) / namsfc["fntsfc"])
    sst = sst.reindex(lat=sic.lat, lon=sic.lon, method="nearest")
    return xr.Dataset({"sst": sst.where(sic.notnull()), "sic": sic})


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
    """At the cold start, stage the files, set the surface of the initial conditions
    from them and return the namelist settings. Restart segments keep the files and
    the namelist."""
    settings = stage_external_files(config, state=state)
    for group, entries in config.experiment_settings.items():
        settings.setdefault(group, {}).update(entries)
    if state.restart_no == 0:
        set_cold_start_surface(
            read_fields(settings["namsfc"], state=state), state=state
        )
    return settings
