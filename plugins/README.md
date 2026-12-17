# plugins: optional experiments

Each built-in plugin is one module in this folder, listed in
`plugins/plugin_driver.py`. Users add their own in `plugins/` of the submit directory
(see [Adding a plugin](#adding-a-plugin)).

| Plugin | Module | Settings | What it does |
|---|---|---|---|
| `sst_sic_forcing` | `sst_sic_forcing.py` | `sst_sic_forcing.Config` | SST, sea-ice and land-mask climatologies that replace the SHiELD ones, with the namelist settings that go with them |
| `sm_perturbations` | `sm_perturbations.py` | `sm_perturbations.Config` | Perturbations of the soil state at the cold start and at restart segments |

## Examples

The SST and sea-ice files are made once, by a tool, and the plugin applies them. For PAMIP
experiment 1.6, download the forcing files, then add the change of the experiment (1.6 minus the
control 1.1) to your baseline files. The output goes to `<fix_src>/external/PAMIP`, named after the
baseline file and the experiment:

```bash
python tools/scripts/get_pamip.py --experiment 1.6
python tools/scripts/make_pamip_forcing.py --experiment 1.6
```

`--root` defaults to the `fix` directory of pyUFS and the baseline files to the ESA files in
`<root>/external/ESA`. Pass `--root`, `--sst-file`, `--sic-file` and `--mask-file` to use others,
for example the SHiELD files below.

The baseline files are GRIB files in the format of the SHiELD climatologies. The SHiELD ones are
`RTGSST.1982.2012.monthly.clim.grb`, `CFSR.SEAICE.1982.2012.monthly.clim.grb` and
`seaice_newland.grb` in the `am` directory of `fix_src`. Then point the plugin at the new files.
`namelist` holds namelist groups that the plugin applies with the files (the values
here are a slab ocean that restores to the climatology, with the CO2 of 2005):

```yaml
sst_sic_forcing:
  sst_file: /path/to/fix_src/external/PAMIP/sst.ESACCI_1991_2020.monthly.clim.PAMIP_1.6.grb
  sic_file: /path/to/fix_src/external/PAMIP/sic.ESACCI_1991_2020.monthly.clim.PAMIP_1.6.grb
  mask_file: /path/to/fix_src/external/ESA/landmask.ESACCI.grb   # the mask of the baseline
  namelist:
    namsfc: {faiss: 0, fsics: 0, fsicl: 0}
    gfs_physics_nml:
      use_ext_sst: false
      nstf_name: [0, 0, 1, 0, 5]
      do_ocean: true
      disable_radiation_quasi_sea_ice: true
      ictm: 20050                      # fixed CO2 of the year 2005
    ocean_nml:
      ocean_option: SOM
      mld_option: obs
      mld_obs_ratio: 1.0
      restore_method: 1
      sst_restore_tscale: 90.0
      start_lat: -90.0
      end_lat: 90.0
      maxlat: 90.0
```

The control uses the baseline files themselves for `sst_file`, `sic_file` and `mask_file`, with the
same `namelist`. Without `namelist` the plugin only replaces the files.

To write the `namelist` once, put it in a file of its own and `include` it from each plugins file.
Mappings merge key by key, so the plugins file adds the file keys to the included section:

```yaml
# plugins_1.6.yaml
include: namelist_som.yaml  # holds sst_sic_forcing: {namelist: {...}}
sst_sic_forcing:
  sst_file: /path/to/sst.PAMIP_1.6.grb
  sic_file: /path/to/sic.PAMIP_1.6.grb
  mask_file: /path/to/landmask.grb
```

An idealized polar sea-ice loss, with the SST warming of the water that lost its ice, is made the
same way. The output goes to `<fix_src>/external/SST_ICE`; `sst_file` and `sic_file` of
the plugin point at it and `mask_file` at the mask of the baseline. Here all the ice poleward of
70°N is removed (half at 70°N) in August to October (half in July and November), and the water
that lost its ice is warmed by 3 K times the ice fraction it lost, only where the cell is ice free (below 0.15) after the loss:

```bash
python tools/scripts/make_sst_perturbation.py --tag ice_loss --ice-perturbation -1 \
    --half-latitude 70 --months 8 9 10 --hemispheres north
```

`--ice-perturbation` (default 0) is the change of the ice concentration at full weight, never
below zero ice. The water that lost its ice is always warmed by 3 K per unit of ice fraction lost, and
`--subpolar-warming` (default 0 K, poleward of `--subpolar-latitude`, default 55) is an optional
sensitivity that warms ice-free ocean in all months. `--half-latitude` (default 70), `--months`
(default 8 9 10) and `--hemispheres` (`north` by default, `south` or `both`) are optional.
`--fields` (`sst`, `sic`; default both) selects the fields that change. Both files are always
written, the unchanged one with its baseline values. Water that loses its ice restarts at the freezing SST and, with `ocean_nml: restore_method: 2`
(the default), relaxes to the SST file with the 90 day `ftsfs`, so its warming is delayed by weeks.
Set `restore_method: 1` to make the SST follow the file. Keep `ocean_nml` identical in the control
and the perturbed runs.

Soil moisture shifted by one standard deviation in the top two layers (indices 0 and 1), at the cold start only:

```yaml
sm_perturbations:
  target_var: smc          # smc | slc | stc
  soil_layers: [0, 1]      # 0-based indices: 0 = 0-10 cm, 1 = 10-40 cm, 2 = 40-100 cm, 3 = 100-200 cm
  tiles: [1, 2, 3, 4, 5, 6]
  method: std_shift        # std_shift | mean_shift | anom_shift | constant_fill | climo_mean
  n_sigma: 1.0
  apply_on_restarts: [0]   # "all", a segment or a list; unset applies nothing
```

Each method needs its setting: `std_shift` `n_sigma`, `mean_shift` `mean_scale`, `anom_shift` `anom_scale`, `constant_fill` `fill_value`, `climo_mean` `climo_file`. `sst_sic_forcing` and `sm_perturbations` have required settings, so `name: true` works for neither.

## Plugins file

`plugins_config` in `run_config.yaml` names a YAML file whose sections are the plugins
and their settings:

```yaml
sst_sic_forcing: {sst_file: /data/sst.grb, sic_file: /data/sic.grb, mask_file: /data/mask.grb}
```

The settings of a plugin are the fields of the `Config` dataclass of its module.
`case_submit.sh` checks the file, so a bad setting stops the submission. The cold
start takes the path from `state.yaml` and saves the settings with their defaults to
`plugins.yaml` in the case directory, and restarts read that copy. `true` enables a plugin with its defaults; null, false and empty sections are
dropped. An unknown plugin or setting stops the run, with the closest plugin name
suggested. `__post_init__` of a dataclass checks only what would otherwise fail after
grid and IC generation; it runs again at every restart, so it must not check anything
that can change after the cold start, such as the existence of a source file.

## Call order

`launchers/case_run.sh` runs `launchers/stage.sh plugins` (`plugins/plugin_driver.py`) after preprocessing
and before SHiELD. It reads `state.yaml`, runs the active built-in plugins in the order
`sst_sic_forcing`, `sm_perturbations` and then the user plugins in the order of
the plugins file, merges their namelist changes and restages the fixed files. Cold start
only plugins also run when a case is started from restart files.

## What a plugin may use

A plugin imports from `core/` only the library modules `fv3_utils`, `grib_io` and
`latlon_to_fv3`. It receives the run state as
`state`, reads it and never assigns to it. The fields of `state` a plugin may read are

| Field | What |
|---|---|
| `case_dir`, `submit_dir` | the case and submit directories |
| `input`, `fix`, `fix_src`, `ic_data` | INPUT, FIXED, the fix source and the IC data folders |
| `init_datetime`, `run_length`, `run_length_units` | the model start and the segment length |
| `restart_no`, `total_restarts` | the current segment (0: cold start) and the number of segments |
| `gtype`, `n_nests` | the grid type and the number of nests |

Everything else a plugin produces is a file: staged inputs, boundary files, perturbed
soil state. Restart segments of running cases read these files by name, so keep their
names and paths. Log with `logging.getLogger("PLUGINS")`. A plugin's packages must be
in `envs/pyufs` (`tools/build/env.yaml`), which runs the Python stages in native and
container mode.

## Adding a plugin

Put `<name>.py` in `plugins/` of the submit directory; pyUFS itself is not edited.

```python
# plugins/my_plugin.py
from dataclasses import dataclass


@dataclass
class Config:
    value: float = 1.0


def main(config: Config, state) -> dict[str, dict]:
    return {"gfs_physics_nml": {"some_key": config.value}}  # a real namelist entry
```

```yaml
# plugins.yaml
my_plugin: {value: 2.0, apply_on_restarts: 0}
```

`main` returns namelist changes, or `None` when the plugin only edits files.
`apply_on_restarts` selects the segments, as in `sm_perturbations`: `"all"`, a segment
(0: cold start) or a list; unset applies nothing. The driver reads this key, so `Config`
does not declare it. A namelist change stays in force for later segments. The
name must differ from the built-in plugins, the modules of `core/` and installed Python packages. Each
segment imports the file again, so do not edit it during a run. It is not archived with
the case. In container mode the submit directory must be in `container_bindpath`.

A new built-in plugin goes in this folder and is added to `CONFIGS` and `main` of
`plugin_driver.py`.

## Derived variables

`core/fv3_derived_vars.py` holds the derived variables, which `fv3_regrid` adds to every
output stream through `add_derived_vars(ds, variables)`. Each is a function

```python
def calc_x(ds: xr.Dataset, *, variables: dict[str, str]) -> xr.Dataset:
```

called in `add_derived_vars`. `variables` maps each native diag_table field name to the
output name chosen in the table. Some streams lack the inputs (for example a
surface-only stream has no pressure levels), so a function returns `ds` unchanged when
an input is missing. To add one, write the function and add its call to
`add_derived_vars`.
