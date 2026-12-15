# plugins: optional experiments

Each built-in plugin is one module in this folder, listed in
`plugins/plugin_driver.py`. Users add their own in `plugins/` of the submit directory
(see [Adding a plugin](#adding-a-plugin)).

| Plugin | Module | Settings | What it does |
|---|---|---|---|
| `sst_sic_forcing` | `sst_sic_forcing.py`, `pamip_registry.yaml` | `sst_sic_forcing.Config` | PAMIP SST and sea-ice boundary conditions, and user SST, sea-ice and land-mask files |
| `sst_perturbation` | `sst_perturbation.py` | `sst_perturbation.Config` | SST anomaly added to the SST climatology the namelist points at |
| `sm_perturbations` | `sm_perturbations.py` | `sm_perturbations.Config` | Perturbations of the soil state at the cold start and at restart segments |

## Examples

PAMIP experiment 1.6. Download the forcing files into `fix_src` first:

```bash
python tools/get_pamip.py --root /path/to/fix --experiment 1.6
```

```yaml
sst_sic_forcing:
  experiment: "1.6"        # quoted; see pamip_registry.yaml
  baseline: pamip          # pamip (default) | shield | external
  fields: both             # both | sst | sic
```

Your own SST, sea-ice and land-mask files (GRIB, in the format of the SHiELD climatologies):

```yaml
sst_sic_forcing:
  baseline: external
  external_sst: /data/sst.grib
  external_sic: /data/sic.grib
  external_mask: /data/mask.grib
```

+2 K summer SST anomaly over 50-80°N (`delta` is required):

```yaml
sst_perturbation:
  delta: 2.0
  months: [6, 7, 8]
  lat: [50.0, 80.0]
  lon: [300.0, 30.0]       # 0-360; west > east wraps; omit for all longitudes
  taper: 5.0
```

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

Each method needs its setting: `std_shift` `n_sigma`, `mean_shift` `mean_scale`, `anom_shift` `anom_scale`, `constant_fill` `fill_value`, `climo_mean` `climo_file`. `sst_perturbation` and `sm_perturbations` have required settings, so `name: true` works only for `sst_sic_forcing`, and without `experiment` or `baseline: external` it changes nothing.

## Plugins file

`plugins_config` in `run_config.yaml` names a YAML file whose sections are the plugins
and their settings:

```yaml
sst_sic_forcing: {experiment: "1.6"}
sst_perturbation: {delta: 2.0}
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
`sst_sic_forcing`, `sst_perturbation`, `sm_perturbations` and then the user plugins in the order of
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
in `envs/pyufs` (`tools/env.yaml`), which runs the Python stages in native and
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
