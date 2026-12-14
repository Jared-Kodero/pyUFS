# plugins: optional experiments

Each plugin is one module in this folder, and each is listed in
`plugins/plugin_driver.py`:

| Plugin | Module | Settings | What it does |
|---|---|---|---|
| `pamip` | `pamip.py`, `pamip_registry.yaml` | `pamip.Config` | PAMIP SST and sea-ice boundary conditions, and user SST, sea-ice and land-mask files |
| `sst_perturbation` | `sst_perturbation.py` | `sst_perturbation.Config` | SST anomaly added to the SST climatology the namelist points at |
| `sm_perturbations` | `sm_perturbations.py` | `sm_perturbations.Config` | Perturbations of the soil state at the cold start and at restart segments |

## Examples

PAMIP experiment 1.6. Download the forcing files into `fix_src` first:

```bash
python tools/get_pamip.py --root /path/to/fix --experiment 1.6
```

```yaml
pamip:
  experiment: "1.6"        # quoted; see pamip_registry.yaml
  baseline: pamip          # pamip (default) | shield | external
  fields: both             # both | sst | sic
```

Your own SST, sea-ice and land-mask files (GRIB, in the format of the SHiELD climatologies):

```yaml
pamip:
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

Soil moisture shifted by one standard deviation in the top two layers, at the cold start only:

```yaml
sm_perturbations:
  target_var: smc          # smc | slc | stc
  soil_layers: [1, 2]
  tiles: [1, 2, 3, 4, 5, 6]
  method: std_shift        # std_shift | mean_shift | anom_shift | constant_fill | climo_mean
  n_sigma: 1.0
  apply_on_restarts: [0]   # "all", a segment or a list; unset applies nothing
```

Each method needs its setting: `std_shift` `n_sigma`, `mean_shift` `mean_scale`, `anom_shift` `anom_scale`, `constant_fill` `fill_value`, `climo_mean` `climo_file`. `sst_perturbation` and `sm_perturbations` have required settings, so `name: true` works only for `pamip`, and without `experiment` or `baseline: external` it changes nothing.

## Plugins file

`plugins_config` in `run_config.yaml` names a YAML file whose sections are the plugins
and their settings:

```yaml
pamip: {experiment: "1.6"}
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
and before SHiELD. It reads `state.yaml`, runs the active plugins in the order of
`PLUGINS`, merges their namelist changes and restages the fixed files. Plugins marked
cold start only also run when a case is started from restart files.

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

1. Write `plugins/<name>.py` with its settings dataclass `Config` and
   `main(config, state)`.
2. In `plugins/plugin_driver.py`, import the module and add it to `PLUGINS`, at the place in
   the order where it belongs, with `True` if it runs at the cold start only.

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
