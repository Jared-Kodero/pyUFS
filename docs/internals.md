# pyUFS internals

Reference material behind the [README](../README.md). Defaults and accepted keys are in [`config/run_config.yaml`](../config/run_config.yaml).

## Submission chain

```
case_submit.sh               requires envs/pyufs and runs with its Python
  -> launchers/case_submit.py   validates run_config.yaml, fills defaults, sets CASE_* variables
  -> launchers/schedulers/<scheduler>   turns CASE_* into the flags of sbatch or qsub, or a start on this machine (`none`)
  -> launchers/case_run.sh      the job: preprocess, SHiELD, regrid, finalize, resubmit
```

`case_submit.sh` and `case_continue.sh` run with the Python of `envs/pyufs` (created by `setup_all.sh`), which is required in both native and container mode. Relative paths resolve from the submission directory; `~` and environment variables are expanded. Jobs are named `<parent>.<case>` (`.MEMnn` for ensemble members). `case_root` and `archive_root` are created when missing. The run directory `<case_root>/<parent>/<case>` must not contain the submission directory.

## Schedulers

`case_submit.py` exports `scheduler` as `CASE_SCHEDULER` and runs `launchers/schedulers/<scheduler>`; `case_run.sh` sources the same script to submit later segments. The script maps the `CASE_*` variables (listed in `launchers/case_submit.py`) to scheduler flags, submits `case_run.sh` and sets `JOB_ID`.

| `scheduler` | Submits with | MPI launch |
|---|---|---|
| `slurm` (default) | `sbatch` | `srun --mpi=pmix ...` |
| `pbs` | `qsub` | `mpiexec` |
| `none` | `setsid` (detached process) | `mpiexec` |

In the job, `core/fv3_scheduler.py` supplies the job name and `scheduler.get_launcher(n_procs, mpi_launcher)`. `mpi_launcher` replaces the default launch prefix for the preprocessing programs and the SHiELD run script; `-n N` is appended.

Except for `none`, `n_nodes`, `n_cpus`, `n_cpus_per_task`, `walltime`, `partition` (Slurm partition or PBS queue), `account` and `submit_options` apply to every scheduler. `submit_options` is passed unchanged to `sbatch` or `qsub`. `job_mem_gb` and `exclusive_node` apply to `slurm` and `pbs`. Resubmitted segments reuse the first walltime.

**PBS Pro.** `select=<n_nodes>:ncpus=<tasks per node * n_cpus_per_task>:mpiprocs=<tasks per node>:ompthreads=<n_cpus_per_task>`, plus `:mem=<n>gb` from `job_mem_gb` and `constraint_node` as written (e.g. `ngpus=4`). `exclusive_node` adds `-l place=excl`. The job uses `-V`.

**None.** The job runs in a new session and its process ID is printed; follow the log with `tail -f shield_driver.log`. `n_nodes` must be 1, and the machine needs at least 6 CPUs. `partition`, `account`, `job_mem_gb`, `exclusive_node`, `constraint_node` and `submit_options` are ignored; `walltime` is not enforced. Ensemble members and the next segment start immediately on submission, so run members one at a time (`run_ensembles`) on a small machine. SHiELD and UFS_UTILS must be built locally (`shield_exe`, `ufs_bin_dir`) and MPI must be on the PATH. `setsid` is part of util-linux; on macOS install it with `brew install util-linux`. `scheduler: null` is rejected; write `none` as a string.

**Building SHiELD.** `tools/build/build_shield.py`, run by `setup_all.sh`, uses `LAUNCHER` (default `srun --mpi=pmix`). Set it for other schedulers, e.g. `LAUNCHER=mpiexec`.

**Adding a scheduler.** Add `launchers/schedulers/<name>` modeled on `slurm` (executed for the first segment, sourced for later ones), then an entry in `SCHEDULERS` in `core/fv3_scheduler.py` with the job-name variable and default MPI launch prefix.

## Includes

A `run_config.yaml` or plugins file can pull in shared settings with `include: path` or a list of paths, relative to its own directory. Its own keys take precedence, and two included files that set the same key to different values are an error. An include that does not exist is an error, and the message names the including file and the chain of includes.

## SHiELD releases

| | `202411` (default) | `202604` |
| --- | --- | --- |
| Model source | `FV3-202411-public` | `FV3-202604-public` |
| FMS / FMSCoupler | `2024.03` / `2024.03.01` | `2026.01` / `2026.01` |
| Coupler driver | `FMSCoupler/SHiELD` | `FMSCoupler/full` |
| Coupler namelist key | `dt_ocean` | `dt_cpld` |
| Namelist templates | `templates/202411.*.yaml` | `templates/202604.*.yaml` |

Use `dt_cpld` in `run_config.yaml` for either release; pyUFS writes `dt_ocean` for `202411`. Case-local `input.nml` or `input.yaml` overrides are passed through unchanged, so use the key of the selected release there. The `202604` full-coupler templates disable coupled land, ocean and flux components while SHiELD surface physics stays active. `shield.sif` contains the `202411` build, so `202604` needs a native executable.

## Execution modes

| Setting | Behavior |
| --- | --- |
| `shield_use_container: false` | Native SHiELD from `shield_exe`; required for multiple nodes. |
| `shield_use_container: true` | SHiELD from `shield_image`; single node only. |
| `preprocess_use_container: false` | Native UFS_UTILS from `ufs_bin_dir` with `envs/pyufs`; MPI programs run with the launcher of the scheduler (`srun` under Slurm, `mpiexec` otherwise); `mpi_launcher` overrides the prefix. |
| `preprocess_use_container: true` | UFS_UTILS from `preprocess_image`; the Python stages run `envs/pyufs` inside it. |

A path key is required and checked only when its switch is `false`. A null value takes the repository default (`false`). Host `modules` (set in the site file or the case) are loaded for native execution. In container mode every `container_bindpath` entry must exist on the compute nodes, and the entries must cover the pyUFS directory and the resolved `envs/pyufs`. The images are pulled as published, and the host environment is run unactivated, so its `bin` is not on `PATH` and `mpirun` is the one of the image. `tools/build/install_images.sh` pins image tags with `SHIELD_TAG` and `PREPROCESS_TAG`, pulls again with `FORCE=1`, and writes a manifest of sources and checksums to `$CONTAINERS_DIR/manifest/`.

## Grids

For nests, all boxes are generated in one `make_hgrid --nest_grids` call. Boxes contained in their predecessor form a telescoping chain (effective refinement is the product of the ratios); others are same-level nests. Bounds are rounded outward to whole parent cells, and each nest must stay `halo` parent cells inside its parent tile. A list of `parent_tile` values selects the host for independent nests; the first value applies to the outer nest of a telescoping chain. The grid rotates so the first box is centred on tile 6. Boxes may cross 0° or 180°. Mismatched list lengths fail preprocessing.

`regional_gfdl` takes the first bounding box, `refine_ratio` and the target centre and computes the equivalent global resolution. Regional grids require `halo: 3`; `regional_esg` model spacing is twice `delx` and `dely`.

Staged grid and orography files are reused only if the settings in `.grid_settings.yaml` still match. The topography filter is applied during generation on global tiles; edited staged files are reused as they are. Regional grids do not support the staging workflow. The first driver also writes `grid_faces.png` and `nest_grids.png` to the submission directory when Cartopy is available; `nest_grids.png` cannot draw nests crossing the antimeridian.

## Static datasets

`fix_src` is a writable tree with terrain, climatologies, lookup tables and surface inputs. Missing files are searched by NOAA filename in `fix_src`, then in the NOAA public bucket (newest version first), and stored in `fix_src`. A run stops if a required file is unavailable; `UFS_PY_FIX_REMOTE=0` disables remote lookups. `tools/build/update_fix.py [--dest DIR] [--skip-carto]` mirrors `am/`, `orog/` and `sfc_climo/`, links the CO2 and aerosol files, and fetches Cartopy data. Non-bucket data such as `mld_DR003_c1m_reg2.0.grb` and the ERA5 and PAMIP datasets are staged separately under `fix/external/`. If the model year has no CO2 table, the latest earlier year is used with a warning.

## Initial-condition sources

| Domain | Atmosphere | Surface | `chgres_cube` conversions |
| --- | --- | --- | --- |
| Global | GFS | GFS | One |
| Regional | GFS | GFS | One |
| Nest within HRRR coverage | HRRR | GFS | Two: atmosphere and surface |
| Nest outside HRRR coverage | GFS (automatic fallback) | GFS | One |

GFS always provides surface fields because HRRR lacks the required soil levels. Downloads retry through NOAA AWS S3 or NCAR GDEX for GFS, and NOAA AWS S3 or Google Cloud Storage for HRRR.

With `ic_grib_files`, pyUFS picks for each conversion and boundary lead the file whose first message has the required cycle and lead, and stops with the list of files found if there is none or more than one. `forecast_hour` must be divisible by 3 for regional runs. Regional lateral boundaries use the same cycle at leads `forecast_hour`, `+3`, `+6`, ..., so data must exist through the last boundary lead (GFS: hourly through f120, three-hourly through f384). With ERA5 ICs from `tools/scripts/make_ecmwf_ic.py`, boundaries after hour 0 and HRRR nest atmospheres still come from their own files.

## `chgres_cube` overrides

| Domain | YAML override | Also recognized |
| --- | --- | --- |
| Global or regional | `chgres_cube.yaml` | `fort.41` |
| First nest | `chgres_cube_nest02.yaml` | `fort_nest02.41` |
| Second nest | `chgres_cube_nest03.yaml` | `fort_nest03.41` |

Precedence: defaults in `config/chgres_cube.yaml`, then workflow-derived values, then the case file. A null value keeps the workflow value. Keys can be flat or nested under one `config:` mapping; unknown keys fail preprocessing and name the file. `external_model: HRRR` is an error outside HRRR coverage and invalid for a global domain. The workflow controls `convert_atm`, `convert_sfc` and `convert_nst` on nested and regional grids. Land-surface defaults follow UFS_UTILS except `tg3_from_soil: true`. The chosen sources are recorded in `state.yaml` as `ic_domains` (`global`, `nest02`, ... or `regional`) with `ic_source_atm`, `ic_source_sfc` and `ic_source_nst` in the same order; split conversions log to `LOGS/chgres_cube_<domain>_atm.log` and `_sfc.log`.

## Optional UFS_UTILS preprocessing

Off by default; run after `chgres_cube` on a generated cold start. Each `run_*` switch is set in `run_config.yaml`, and its tool is configured by `<tool>.yaml` in the submission directory: `global_cycle.yaml`, `emcsfc_snow.yaml`, `emcsfc_ice_blend.yaml` or `cpld_gridgen.yaml`. As for `chgres_cube`, `config/<tool>.yaml` holds the defaults and the only valid keys, null values keep the default, keys may be flat or under one `config:` mapping, and unknown keys fail preprocessing. A mapping value (`cpld_gridgen_grids`, `cpld_gridgen_rects`, `global_cycle_vars`) replaces the default mapping as a whole. The configs are read and checked before grid generation. The resolved settings are written to the case directory, the archive and `restart.tar.gz`.

| Switch | Purpose, keys and requirements |
| --- | --- |
| `run_global_cycle` | Update surface fields from `namsfc` climatologies and optional `global_cycle_sst_file`, `global_cycle_ice_file`, `global_cycle_snow_file` (GRIB1); `global_cycle_vars` adds NAMSFC values. Global, stretched and nested grids. Log: `LOGS/preprocess/global_cycle_<domain>.log`. |
| `run_emcsfc_snow` | Snow analysis from `ims_snow_file` and optional AFWA files, passed to `global_cycle`; `global_cycle_snow_file` must then be unset. |
| `run_emcsfc_ice_blend` | Blend `ims_ice_file` with `five_min_ice_file`; `global_cycle_ice_file` must then be unset. Needs NCEP `cnvgrib`, `copygb2` and `copygb` on `PATH`. |
| `run_cpld_gridgen` | MOM6/CICE6 grids in `IC/cpld_gridgen` for `cpld_gridgen_res`; not read by SHiELD. Needs `fix_src/mom6/<res>` and `ESMF_Scrip2Unstruct`; `cpld_gridgen_postwgts` also needs `ncremap`. A missing `025` grid is generated first. |

Source analyses are not in the NOAA GFS buckets and must be provided.

## Time stepping and MPI layout

`dt_cpld` defaults to `dt_atmos`, must be a multiple of it, and the segment length must be a multiple of `dt_cpld`. Remapping and acoustic steps are `dt_atmos / k_split` and `dt_atmos / (k_split * n_split)`. Resolutions not in the default table get a `dt_atmos` extrapolated in log space to a divisor of 3600 s.

Every step waits for the largest rank. FMS gives a rank `floor` or `ceil` of the tile size over the layout, so the cost is `ceil(nx/lx) * ceil(ny/ly)` cells. `n_cpus` is an upper limit: a count that forces thin strips is replaced by a smaller one with a smaller largest rank, so `total_pes` can be below `n_cpus`. A rank keeps at least 8 cells in each direction when pyUFS chooses the layout. In nested cases tasks are split to minimise the largest `w_g * (cells of the largest rank of grid g)`, with `w_g = k_split_g * n_split_g`; the global grid takes a multiple of 6 and grids run concurrently. The physics `blocksize` is the size nearest 32 that divides every rank's domain, or -1. To override, set `fv_nest_nml.grid_pes` in a case-local namelist, one count per domain, with the global count divisible by 6 and the total no greater than `n_cpus`.

## Namelists, tables and diagnostics

A case-local `input.yaml`, `input.yml` or `input.nml` overrides the generated namelists; case-local `diag_table`, `field_table.yaml` or `field_table`, and `data_table` override the defaults. The `diag_table` title and base date are replaced by the case description and start time. Unknown module/field pairs and duplicate output names within a stream stop the run. `use_modern_diag: true` requires `diag_table.yaml` (and optionally `data_table.yaml`). `diagnostic_interval_hours` sets both `fdiag` and `fhzero`, which must be multiples of `dt_atmos`. Month and year segments raise `fhswr` and `fhlwr` to at least 3600 s. Derived variables are added after regridding when their inputs exist ([`core/fv3_derived_vars.py`](../core/fv3_derived_vars.py)).

## Restarts and archiving

Warm starts read `state.yaml`, not the regenerated configuration, and reject changes to model-defining settings (grid, levels, initialization). Plugin settings are stored at the cold start. `case_continue.sh` reads the model time of the newest restart (`RESTART/coupler.res`, or `INPUT/coupler.res` once promoted), finds the matching segment among the `resubmit + 1` recorded in `state.yaml`, and resubmits from there; `RESTART/`, `HIST/`, `OUTPUT/` and `IC/` are kept. In-place continuation uses the `resubmit` stored in `state.yaml`, so a run is extended with `--restart-dir`, which uses the `resubmit` of the new `run_config.yaml`.

With `archive_data: true`, `core/fv3_finalize_run.py` runs after the regrid of the last segment. It copies `OUTPUT/*.nc`, `state.yaml` and `LOGS/shield/` (as `shield_log/`) to the archive, writes `restart.tar.gz` (`RESTART/`, `state.yaml`, `run_config.yaml` and the surface tool configs, which are also copied beside it), points `run` at the archive, and deletes `OUTPUT/*.nc` from the working directory. With `--restart-dir`, the surface tool configs in `DIR` are used unless the submission directory has its own, so their input files must still exist; the grid and ICs are rebuilt and model time comes from `RESTART/coupler.res`; `DIR` must be inside `container_bindpath` in container mode, and ensemble members are read from `DIR/memNN`.

## Driver log and `state.yaml`

Each job appends to `<logfile>.log` in the submission directory as `time - STAGE - LEVEL - message`, with times in the local time of the node (zone abbreviation shown, set with `TZ`) and segments numbered `n/N-1` from 0. The cold start logs the pyUFS branch and the UFS_UTILS, SHiELD and Python versions, then the case, paths, job, grid and segment dates; each later stage logs its duration. `launchers/stage.sh shield_hook` (`core/fv3_shield_hook.py`) logs SHiELD before (`0`) and after (`-1`) the model: the segment dates, then the run time with SYPD and CHSY, or the exit code and the SHiELD log to read.

In `state.yaml`, the per-segment lists `preprocess_hours`, `shield_run_hours`, `regrid_hours`, `used_walltime` and `sypd` hold one entry per segment (latest attempt, `null` until reached). Values that follow from other keys are not stored but are available on the state: `total_restarts` (`resubmit + 1`), `total_pes` (the sum of `grid_pes`), `total_run_hours`, `forecast_length`, `model_start_time` and `model_end_time` (the model dates of each segment, `YYYYMMDDHHZ`) and `tag` (`<init_datetime>_<case_name>`, which titles the outputs). `case_description` is the text of `run_config.yaml`. Values that belong to one job, not to the case, are not in `state.yaml`: the segment index, the resume flag, the multi-node flag and the ensemble member number come from the environment the launchers set and are properties of the state in `core/fv3_state.py` (`state.restart_index`, `state.resume_run`, `state.multi_node`, `state.ensemble_id`), as is the dask scheduler of the preprocessing (`state.dask_scheduler`).

## Ensembles

Members 2 and up receive deterministic temperature noise seeded by the case checksum. To use identical perturbations across cases, stage the same IC bundle through `model_input_dir`.

## Building

`tools/build/build_shield.py` reads the modules from `config/site/oscar.yaml`, needs gfortran 10 or later, and builds in `/tmp/$USER/FV3-<release>-public`, which is deleted on every run. The executable goes to `bin/<release>.fv3.public_SHiELD_nh.<comp>.<bit>.gnu.x` with a `.manifest.yaml` beside it. Options: `--release`, `--comp repro|prod|debug` (default `repro`), `--bit 32bit|64bit` (default `32bit`: 32-bit dynamical core, 64-bit physics), `--clean cleanall|clean|noclean`, `--pic/--no-pic`, `--avx-level`, `--fflags`, `--no-compile`.

`tools/build/build_ufs.py [-j N]` installs UFS_UTILS 1.12.0 to `bin/preprocessing` with `manifest.yaml`. Later releases write a surface file format SHiELD cannot read.
