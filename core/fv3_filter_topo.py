from pathlib import Path

from fv3_runtime import log
from fv3_state import state
from fv3_utils import copy_path, run_cmd, tmp_cwd, write_nml


def run_filter_topo(
    c_res: int,
    gtype: str,
    exec_dir: Path,
    grid_dir: Path,
    orog_dir: Path,
    tmp_dir: Path,
    stretch_factor: float | None = None,
):
    """
    Apply topographic filtering to FV3 orography fields.

    This function wraps the UFS_UTILS `fv3gfs_filter_topo.sh` workflow, which invokes
    the `filter_topo` executable to smooth high-resolution orography fields
    produced by `make_orog`. The filtering step reduces steep gradients
    and small-scale noise in surface topography, improving model stability
    and consistency across cubed-sphere tile boundaries.

    Parameters
    ----------
    c_res : int
        Cubed-sphere resolution (e.g., 96 for a C96 grid). Used for file naming
        and in filter control parameters.
    gtype : str
        Grid type. Must be one of:
        - `'uniform'` : Global uniform cubed-sphere grid.
        - `'stretch'` : Global stretched grid centered at a target.
        - `'nest'` : Nested cubed-sphere grid.
        - `'regional_gfdl'` : GFDL-style regional configuration.
        - `'regional_esg'` : ESG-style regional configuration.
    exec_dir : Path
        Directory containing the `filter_topo` executable.
    grid_dir : Path
        Directory containing the grid definition NetCDF files
        (e.g., `C{c_res}_grid.tile*.nc` and `C{c_res}_mosaic.nc`).
    orog_dir : Path
        Directory containing the unfiltered orography files
        (e.g., `oro.C{c_res}.tile*.nc`).
    tmp_dir : Path
        Output directory for filtered topography files. Typically used as the
        intermediate or final “IC” directory for FV3 input.
    stretch_factor : float or None, optional
        Stretching factor applied to the grid (required if `gtype='stretch'`).


    """
    log.info("Filtering topography for global tiles")
    # Create unique log file for each nest tile to avoid overwriting

    tmp_dir.mkdir(parents=True, exist_ok=True)

    with tmp_cwd(tmp_dir):
        log_file = state.logs / "filter_topo.log"

        filter_topo = Path(exec_dir) / "filter_topo"
        # Processing all tiles (uniform/stretch) or coarse tiles only
        mosaic_grid = f"C{c_res}_mosaic.nc"

        if gtype not in ["regional_gfdl", "regional_esg"]:
            # grid_files = f"C{c_res}_grid.tile[1-6].nc"
            # topo_files = f"oro.C{c_res}.tile[1-6].nc"
            grid_files = [f"C{c_res}_grid.tile{t}.nc" for t in range(1, 7)]
            topo_files = [f"oro.C{c_res}.tile{t}.nc" for t in range(1, 7)]
            topo_file = f"oro.C{c_res}"
        else:  # regional grids only have tile 1
            grid_files = [f"C{c_res}_grid.tile7.nc"]
            topo_files = [f"oro.C{c_res}.tile7.nc"]
            topo_file = f"oro.C{c_res}"

        # Copy mosaic file
        mosaic_src = grid_dir / mosaic_grid
        if mosaic_src.exists():
            copy_path(mosaic_src, ".")
        else:
            copy_path(grid_dir / f"C{c_res}_mosaic.nc", ".")

        # Copy grid and orography files
        for f in grid_files:
            copy_path(grid_dir / f, ".")
        for f in topo_files:
            copy_path(orog_dir / f, ".")

        copy_path(filter_topo, ".")

        # Stretch factor of the filtered tiles: the global tiles of a nested
        # run are filtered as a stretched grid, as in UFS_UTILS
        # fv3gfs_driver_grid.sh (gtype=stretch for the nest case).
        if gtype in ["stretch", "regional_gfdl", "nest"]:
            stretch = stretch_factor
        else:
            stretch = 1.0

        # Regional flag
        regional = gtype in ["regional_gfdl", "regional_esg"]

        # Write namelist - use appropriate mosaic file for namelist
        nml_mosaic = (
            mosaic_grid if mosaic_grid.endswith(".nc") else f"C{c_res}_mosaic.nc"
        )
        nml = {
            "filter_topo_nml": {
                "grid_file": nml_mosaic,
                "topo_file": topo_file,
                "mask_field": "land_frac",
                "regional": regional,
                "stretch_fac": stretch,
                "res": c_res,
            }
        }
        write_nml(nml, Path("input.nml"))

        cmd = [f"{filter_topo}"]

        result, msgs = run_cmd(cmd, stdout=log_file, stderr=log_file)
        if result != 0:
            log.error("Topography filtering failed: %s", msgs)
            raise RuntimeError("Filtering topography failed")
