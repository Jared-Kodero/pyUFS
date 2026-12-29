# pyUFS

Run GFDL SHiELD on Slurm or PBS Pro clusters (such as Oscar or Derecho), or on a single machine: grid and IC generation, model run, lat-lon regridding, restarts, ensembles and archiving. One `run_config.yaml` per case.

All keys and defaults: [`config/run_config.yaml`](config/run_config.yaml). Details: [`docs/internals.md`](docs/internals.md).

## 1. Install (once, on a compute node)

```bash
cd /path/to/pyUFS
./setup_all.sh --all                                              # env, SHiELD 202411, UFS_UTILS, FRE-NCtools, fix data
./setup_all.sh --all --release 202411 202604                      # both SHiELD releases
./setup_all.sh --skip-env --skip-fre --skip-fix --release 202604  # add a release later
./setup_all.sh --skip-shield --skip-ufs --skip-fre --skip-fix     # envs/pyufs only (required to submit)
```

Put the printed paths in your case:

```yaml
shield_exe: /path/to/bin/202411.fv3.public_SHiELD_nh.repro.32bit.gnu.x
ufs_bin_dir: /path/to/bin/preprocessing
```

Machine settings (`fix_src`, `case_root`, `archive_root`, `shield_exe`, `ufs_bin_dir`, `modules` and `partition`) are empty in `config/run_config.yaml`. Include the file of your machine from `config/machines/` in each case, or set the keys in the case:

```yaml
include: $PYUFS_DIR/config/machines/oscar.yaml   # Oscar; config/machines/pbs.yaml is a template
# or, on another system:
fix_src: /path/to/fix
case_root: /scratch/$USER/gfdl_shield
archive_root: $HOME/archive
```

`fix_src`, `case_root` and, when `archive_data` is true, `archive_root` must be set; submission stops with a message otherwise. Keys in the case win over the included file.

## 2. First case

```bash
mkdir -p ~/cases/test && cd ~/cases/test
cp /path/to/pyUFS/config/examples/run_config.uniform.yaml run_config.yaml
/path/to/pyUFS/case_submit.sh        # always from the case directory
tail -f shield_driver.log
```

```yaml
init_datetime: "2026031200Z"   # GFS cycle, hour 00/06/12/18
run_length: 6
run_length_units: hours        # hours | days | months | years
resubmit: 3                    # 3 more segments: 24 h total
c_res: C96
gtype: uniform
shield_exe: /path/to/202411.fv3.public_SHiELD_nh.repro.32bit.gnu.x
n_nodes: 2
n_cpus: 96
walltime: 12                   # hours per job
submit_options: "--account=myproj"   # extra sbatch flags, e.g. --qos, --mail-user, --reservation
```

Share settings between cases:

```yaml
# ~/cases/test/run_config.yaml
include: ../common/machine.yaml   # its keys apply unless set here
c_res: C192
```

Check a running case:

```bash
squeue -u $USER
ls run/                        # link to <case_root>/<parent>/<case>
grep '^ic_' run/state.yaml
```

```
run/
├── GRID/  FIXED/  INPUT/   model inputs
├── IC/                     grid, orography, chgres_cube output
├── HIST/                   native history
├── OUTPUT/                 regridded lat-lon NetCDF
├── RESTART/
├── LOGS/                   preprocess/, shield/, chgres_cube_*.log
├── TMP/                    kept after a failure
└── state.yaml
```

## 3. Grids

Examples in [`config/examples/`](config/examples/). Spacing: C96 100 km, C192 50 km, C384 25 km, C768 13 km, C3072 3 km.

```yaml
# Stretched
gtype: stretch
c_res: C96
stretch_factor: 2.5      # > 1 refines toward the target
target_lon: -96
target_lat: 39
```

```yaml
# Telescoping nests: one box per refine_ratio entry
gtype: nest
c_res: C96
refine_ratio: [4, 2]     # nest02 = 4x global, nest03 = 2x nest02
lon_min: [-125, -95]
lon_max: [-47, -57]
lat_min: [25, 32]
lat_max: [60, 55]
parent_tile: 6
halo: 3
```

```yaml
# Regional ESG
gtype: regional_esg
c_res: C768
target_lon: -96
target_lat: 39
idim: 200
jdim: 200
delx: 0.0585             # model spacing = 2 x delx
dely: 0.0585
halo: 3
```

```yaml
# Regional GFDL: first box of a nest layout, run without the global grid
gtype: regional_gfdl
c_res: C96
refine_ratio: [3]
target_lon: -96
target_lat: 39
lon_min: [-110]
lon_max: [-80]
lat_min: [28]
lat_max: [48]
halo: 3
```

Regional segments must start at hours divisible by 3.

## 4. Initial conditions

Default: download GFS, run `chgres_cube`. A nest entirely inside the HRRR domain uses the HRRR atmosphere; otherwise GFS.

```yaml
# Local GRIB2 files (listed models are not downloaded)
ic_grib_files:
  GFS: /data/gfs/gfs.t00z.pgrb2.0p25.f0*
  HRRR: [/data/hrrr/hrrr.t00z.wrfnatf00.grib2]
```

```bash
# ERA5 instead of GFS (needs ~/.cdsapirc; run before submitting, MARS can queue for hours)
python tools/scripts/make_ecmwf_ic.py --cycle 2000060100 --fh 0 --out /data/era5_ic
```

```yaml
ic_grib_files:
  GFS: /data/era5_ic/GFS.2000060100Z.f000.0p25deg.ECMWF.grib2
```

```yaml
# chgres_cube_nest02.yaml in the case directory (chgres_cube.yaml for global/regional)
external_model: GFS      # GFS | HRRR
nsoill_out: 9            # any key of config/chgres_cube.yaml
```

```yaml
# Start 6 h into the cycle
forecast_hour: 6
```

Surface analyses and coupled grids, one file per tool in the case directory (all keys: `config/<tool>.yaml`):

```yaml
# run_config.yaml
run_global_cycle: true
run_emcsfc_snow: true
run_emcsfc_ice_blend: true
run_cpld_gridgen: true
```

```yaml
# global_cycle.yaml (optional); snow and ice come from the two tools below
global_cycle_sst_file: /data/analysis/sst.grb
global_cycle_vars: {FSNOL: -2.0, FSNOS: 99999.0}
global_cycle_deltsfc: 6.0
```

```yaml
# emcsfc_snow.yaml
ims_snow_file: /data/ims/ims_snow.grib2
snow_cvr_threshold: 50.0
```

```yaml
# emcsfc_ice_blend.yaml
ims_ice_file: /data/ims/ims_ice.grib2
five_min_ice_file: /data/mmab/seaice.5min.grib2
```

```yaml
# cpld_gridgen.yaml
cpld_gridgen_res: "025"    # quote it
```

Prepare inputs once, reuse them in other cases:

```yaml
# case A
preprocess_only: true
```

```yaml
# case B (same grid, levels and start time)
generate_ic_data: false
model_input_dir: /path/to/case_root/<parent>/caseA
```

## 5. Edit grid or terrain

```bash
# 1. preprocess_orog_only: true  -> submit
# 2. edit the tiles (below)
# 3. preprocess_orog_only: false -> submit
```

```python
import xarray as xr

path = "run/IC/orography/oro.C96.tile6.nc"
ds = xr.load_dataset(path)
box = (ds.geolat > 30) & (ds.geolat < 40) & (ds.geolon > 250) & (ds.geolon < 260)
for var in ("orog_raw", "orog_filt"):  # change both
    ds[var] = ds[var].where(~box, 0.0)
ds.to_netcdf(path)
```

Grids work the same way with `preprocess_grid_only` and `IC/grid/`. Uniform, stretch and nest only; keep `generate_ic_data: true` and back up first.

## 6. Resume, extend, continue

```bash
/path/to/pyUFS/case_continue.sh                    # resume after a failure
/path/to/pyUFS/case_continue.sh --ensembles        # all members
/path/to/pyUFS/case_continue.sh --member 2 5       # members 2 and 5
```

Extend a finished run:

```bash
mkdir DIR && tar -xzf <archive>/restart.tar.gz -C DIR
# new case: same grid and start settings, larger resubmit
# <tool>.yaml: taken from DIR unless the case directory has its own
/path/to/pyUFS/case_continue.sh --restart-dir DIR
```

Never rerun `case_submit.sh` on a case with outputs. Restarts reject grid, level and start-time changes.

## 7. Output

```python
import xarray as xr

ds = xr.open_dataset("run/OUTPUT/fv3_hist.global.nc")  # dims: time, lat, lon
ds.t2m.sel(lat=slice(25, 50), lon=slice(235, 295)).mean("time").plot()
```

| `merge_freq` | Files in `OUTPUT/` |
| --- | --- |
| `-1` (default) | `fv3_hist.global.nc` |
| `0` | `fv3_hist.global.01.nc`, `.02.nc`, ... (one per segment) |
| `n` | `fv3_hist.global.01.nc`, ... (`n` segments each) |

Domains: `global`, `regional`, `nest02`, ... Merging concatenates, never averages. `pack_output: true` writes int16.

Custom fields: copy [`templates/diag_table`](templates/diag_table) into the case directory and edit it.

```
# stream: name, frequency, units, ...
"fv3_hist",  1, "hours", 1, "seconds", "time"
# field: module, native name, output name, stream, ...
 "gfs_sfc",  "t2m",  "t2m",  "fv3_hist", "all", .false., "none", 2
```

Pairs must exist in [`tables/diag_field.csv`](tables/diag_field.csv).

Archive (`archive_data: true`, the default):

```yaml
archive_data: true
archive_subdir: hindcast       # required
```

```
<archive_root>/hindcast/<parent>/<case>/
├── *.nc                       regridded output
├── state.yaml
├── <tool>.yaml                surface tool settings used
├── shield_log/
├── regrid_log/
├── shield_driver.log
├── run_config.yaml
└── restart.tar.gz             RESTART/, state.yaml, run_config.yaml, <tool>.yaml
```

`<parent>` is omitted when it equals `archive_subdir`.

`run` then points at the archive and `OUTPUT/*.nc` is removed from the working directory. The driver log is copied to the archive and also stays in the case directory.

## 8. Namelist overrides

Put only the keys you change in the case directory:

```yaml
# input.yaml (global grid); input_nest02.yaml for nest02, ...
fv_core_nml:
  d4_bg: 0.12
  hord_mt: 6
gfs_physics_nml:
  fhcyc: 0.0
```

`input.nml` works too. These win over generated values and plugins. `field_table.yaml` and `data_table` can be overridden the same way.

## 9. Monthly climate runs

```yaml
init_datetime: "2020010100Z"   # 00Z, day 1
run_length: 1
run_length_units: months
resubmit: 119                  # 10 years
merge_freq: 12                 # one file per year
diagnostic_interval_hours: 6
dt_atmos: 600                  # C96 monthly guidance
k_split: [2]
n_split: [6]
```

Uses [`templates/diag_table.monthly`](templates/diag_table.monthly) unless the case has its own `diag_table`.

## 10. Ensembles

```yaml
ensemble_run: true
n_ensembles: 10
skip_ensembles: [3]
```

```
~/cases/test/
├── mem01 -> <case_root>/<parent>/test/mem01   unperturbed
├── mem02 -> ...                               temperature noise
├── shield_driver.01.log
└── shield_driver.02.log
```

## 11. Plugins

```yaml
# run_config.yaml
plugins_config: plugins.yaml
```

```yaml
# plugins.yaml
sst_sic_forcing: {sst_file: /data/sst.grb, sic_file: /data/sic.grb, mask_file: /data/mask.grb}
```

Each plugin is a `.py` and a `.yaml` of settings. Checked at submission, read once at the cold start. All settings: [`plugins/README.md`](plugins/README.md).

## 12. Time steps and MPI tasks

| `c_res` | `dt_atmos` (s) | `k_split` | `n_split` |
| --- | ---: | ---: | ---: |
| 48 | 1200 | 2 | 6 |
| 96 | 720 | 2 | 6 |
| 192 | 450 | 2 | 6 |
| 384 | 360 | 2 | 6 |
| 768 | 180 | 2 | 8 |
| 1152 | 120 | 2 | 8 |
| 3072 | 90 | 2 | 10 |

```yaml
# Nested case: finest grid sets dt_atmos; lists are [global, nests...]
dt_atmos: 180
dt_cpld: 180          # both releases; multiple of dt_atmos
k_split: [1, 2]
n_split: [3, 6]       # acoustic step = dt_atmos / (k_split * n_split) = 60 s, 15 s
```

Tasks are laid out automatically up to `n_cpus`. To set them per domain:

```yaml
# input.yaml
fv_nest_nml:
  grid_pes: [72, 24]  # global (divisible by 6), nest02; sum <= n_cpus
```

## 13. Releases and builds

```yaml
shield_release: "202604"       # default "202411"; must match shield_exe
shield_exe: /path/to/bin/202604.fv3.public_SHiELD_nh.repro.32bit.gnu.x
```

`setup_all.sh --machine-config PATH` builds with the `modules` of that machine file; `setup_all.sh` asks for confirmation before a build (`-y` skips it). Without the file, no modules are loaded. HDF5 and NetCDF must have parallel I/O.

### Machines without environment modules

Without a machine file, or when it has no `modules` (empty, null or missing), provide gcc, g++, gfortran (10 or later), CMake (3.26 or later), make, m4, perl, pkg-config, git and curl, and for FRE-NCtools and NCO also autoconf, automake and libtool. `build_basics.py` builds flex and bison, which NCO needs, if they are missing. The libraries come from your environment or from `build/build_basics.py`, which nothing runs for you:

```bash
envs/pyufs/bin/python build/build_basics.py all                    # every library, and NCO
envs/pyufs/bin/python build/build_basics.py netcdf-fortran esmf    # or only some
```

It builds the newest releases into `bin/deps/`, including, without modules, dependencies that `bin/deps` lacks, on all available cores (`-j` to change). `bin/deps/libs.yaml` records versions and paths, and builds source `bin/deps/env.sh`. Jobs source it only when `env_script` names it. A build that lacks libraries lists them and stops with the command to run.

```bash
./setup_all.sh --all
```

```yaml
# run_config.yaml of each case
scheduler: none
env_script: /path/to/pyUFS/bin/deps/env.sh   # only after build_basics.py
fix_src: /path/to/pyUFS/fix
case_root: $HOME/gfdl_shield/cases
archive_root: $HOME/gfdl_shield/archive
ufs_bin_dir: /path/to/pyUFS/bin/preprocessing
shield_exe: /path/to/pyUFS/bin/202411.fv3.public_SHiELD_nh.repro.32bit.gnu.x
```

### FRE-NCtools

`build/build_fre_nctools.py --machine-config PATH` installs the newest FRE-NCtools release, with MPI, to `bin/fre_nctools/`, and needs NCO (from the system, an `nco` module, or `build_basics.py nco`) (`--skip-fre` leaves it out of `setup_all.sh`). pyUFS jobs do not use it: add `bin/fre_nctools/bin` to `PATH` for interactive work, after loading the machine modules.

## 14. Troubleshooting

| Failed at | Look at |
| --- | --- |
| Submission | printed message; `envs/pyufs`, `shield_exe`, `ufs_bin_dir`, `fix_src` |
| Preprocessing | `run/LOGS/preprocess/`, `run/LOGS/chgres_cube_*.log` |
| Model | `shield_driver.log`, `run/LOGS/shield/` |
| Regridding | numbered files in `run/OUTPUT/` |

```bash
python build/update_fix.py --dest /path/to/fix   # prefetch fix data
export UFS_PY_FIX_REMOTE=0                       # no fix downloads (before submitting)
(cd tests && ./submit.sh)                        # regression cases
```

Fix the cause, then `case_continue.sh`.

## 15. Schedulers

`scheduler` selects how a case is submitted: `slurm` (default), `pbs` or `none` (no scheduler, for a laptop or workstation). Machine paths and modules go in an included machine file (`config/machines/`); how each scheduler translates the keys is in [docs/internals.md](docs/internals.md#schedulers).

```yaml
# Slurm (default)
scheduler: slurm
partition: batch
account: null                   # --account, if the machine needs one
n_nodes: 2
n_cpus: 96
```

```yaml
# PBS Pro, e.g. NCAR Derecho (config/machines/pbs.yaml)
scheduler: pbs
partition: main                 # queue
account: PROJECT_CODE
n_nodes: 2
n_cpus: 256                     # 128 tasks per node
mpi_launcher: "mpiexec -ppn 128"   # optional; the default is mpiexec
```

```yaml
# No scheduler: starts the job on this machine
scheduler: none
n_nodes: 1                      # required
n_cpus: 6                       # MPI tasks: a multiple of 6 for a global grid, at most the cores of the machine
mpi_launcher: "mpiexec --oversubscribe"   # Open MPI only
```

To build SHiELD for a scheduler other than Slurm, set `LAUNCHER`, for example `LAUNCHER=mpiexec ./setup_all.sh --all`.

## References

- [SHiELD](https://www.gfdl.noaa.gov/shield/)
- [FV3 documentation](https://www.gfdl.noaa.gov/fv3/fv3-documentation-and-references/) and [FV3 namelist guide](https://www.gfdl.noaa.gov/wp-content/uploads/2017/09/fv3_namelist_Feb2017.pdf)
- [UFS_UTILS](https://noaa-emcufs-utils.readthedocs.io/en/latest/)
- [FMS](https://noaa-gfdl.github.io/FMS/md_docs_doxygenGuide.html)
