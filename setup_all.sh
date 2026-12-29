#!/bin/bash -l

# setup_all.sh - one-time native setup of this pyUFS checkout, run from its root.
#
#   ./setup_all.sh [--machine-config PATH] --all | [--skip-env] [--skip-shield] [--skip-ufs] [--skip-fre] [--skip-fix]
#                          [--release RELEASE [RELEASE ...]] [-j JOBS] [-y]
#
# At least one argument is required; with none the script aborts. --all runs every step,
# and the --skip-* options leave individual steps out.
# --machine-config PATH is the machine file with the modules (default: none).
# Without modules, install the libraries first, e.g. with build/build_basics.py.
# A build asks for confirmation first; -y skips the question.
#
# 1. Conda env: creates <parent of pyUFS>/envs/pyufs from build/env.yaml, linked as
#    pyUFS/envs. Miniconda is installed under $HOME/miniconda3 when neither mamba
#    nor conda is found.
# 2. SHiELD: build/build_shield.py, installed in <parent>/bin (pyUFS/bin) as
#    <release>.fv3.public_SHiELD_nh.repro.32bit.gnu.x with a .manifest.yaml beside it.
#    --release takes one or more releases (--release 202411 202604); SHiELD is built once
#    per release, in the order given. Without --release the build script default is used.
# 3. UFS_UTILS: build/build_ufs.py, installed in <parent>/bin/preprocessing with manifest.yaml.
# 4. FRE-NCtools: build/build_fre_nctools.py, installed in <parent>/bin/fre_nctools.
# 5. Fix data: build/update_fix.py, written to <parent>/fix (pyUFS/fix).
#
# Afterwards set shield_exe (with the matching shield_release) and ufs_bin_dir in
# run_config.yaml; the build scripts print the paths. The conda env runs the Python
# stages. Every step is safe to rerun.
#
# The builds are heavy: run this script in an interactive session (interact) on a compute node.
set -euo pipefail


PYUFS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="$(dirname "$PYUFS_DIR")/envs"
ENV_PREFIX="$ENV_DIR/pyufs"
MINICONDA_DIR="$HOME/miniconda3"
TMP_DIR="${TMP_DIR:-${TMPDIR:-/tmp}}"

usage() {
    echo "Usage: $0 [--machine-config PATH] --all | [--skip-env] [--skip-shield] [--skip-ufs] [--skip-fre] [--skip-fix] [--release RELEASE [RELEASE ...]] [-j JOBS] [-y]" >&2
    echo "  --machine-config  machine file with the modules (default: none, no modules)" >&2
    echo "  --all       run every step (env, SHiELD, UFS_UTILS, FRE-NCtools, fix data); combine with --skip-* to leave steps out" >&2
    echo "  -y          do not ask for confirmation" >&2
    echo "  --release   one or more SHiELD releases to build, e.g. --release 202411 202604" >&2
}

if (( $# == 0 )); then
    echo "SETUP_ALL - ERROR - no arguments given; pass --all to run every step" >&2
    usage
    exit 1
fi

fail_arg() { echo "SETUP_ALL - ERROR - $1 needs a value" >&2; usage; exit 1; }
DO_ENV=1 DO_SHIELD=1 DO_UFS=1 DO_FRE=1 DO_FIX=1 MACHINE_CONFIG="" ASSUME_YES=0
RELEASES=() UFS_ARGS=()
while (( $# )); do
    case "$1" in
        --all) ;;
        --machine-config) (( $# >= 2 )) || fail_arg "$1"; MACHINE_CONFIG="$2"; shift ;;
        --skip-env) DO_ENV=0 ;;
        --skip-shield) DO_SHIELD=0 ;;
        --skip-ufs) DO_UFS=0 ;;
        --skip-fre) DO_FRE=0 ;;
        --skip-fix) DO_FIX=0 ;;
        --release)
            # Stores every following value up to the next option: --release 202411 202604
            shift
            while (( $# )) && [[ "$1" != -* ]]; do RELEASES+=("$1"); shift; done
            continue ;;
        -j) (( $# >= 2 )) || fail_arg "$1"; UFS_ARGS+=(-j "$2"); shift ;;
        -y) ASSUME_YES=1 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "SETUP_ALL - ERROR - unknown argument: $1" >&2; usage; exit 1 ;;
    esac
    shift
done

log() { echo "$(date '+%Y-%m-%d %H:%M') - SETUP_ALL - $*"; }
fail() { log "ERROR - $*" >&2; exit 1; }
purge_modules() { if command -v module >/dev/null; then module purge; fi; }

# Confirm where the libraries of the builds come from, before anything runs.
if (( !ASSUME_YES && (DO_SHIELD || DO_UFS || DO_FRE) )); then
    if [[ -z $MACHINE_CONFIG ]]; then
        echo "No --machine-config given: loaded modules are purged and none are loaded. The builds use the"
        echo "system libraries and bin/deps. Missing libraries are listed, not built."
    else
        [[ -f $MACHINE_CONFIG ]] || fail "machine file not found: $MACHINE_CONFIG"
        echo "Machine file $MACHINE_CONFIG: the builds load its modules."
        grep '^modules:' "$MACHINE_CONFIG" || echo "modules: none"
    fi
    reply=""
    read -r -p "Are you sure? [y/N] " reply || true
    [[ $reply == [yY]* ]] || fail "not confirmed (pass -y to skip the question)"
fi

# Step 1: the conda environment that runs preprocessing, regridding and the build scripts.
if (( DO_ENV )); then
    purge_modules
    log "INFO - conda env $ENV_PREFIX"
    # Use mamba or conda if installed, else the Miniconda of this user, else install it.
    CONDA_BIN=""
    for tool in mamba conda; do
        if command -v "$tool" >/dev/null 2>&1; then CONDA_BIN="$(command -v "$tool")"; break; fi
    done
    if [ -z "$CONDA_BIN" ] && [ -x "$MINICONDA_DIR/bin/conda" ]; then
        CONDA_BIN="$MINICONDA_DIR/bin/conda"
    fi
    if [ -z "$CONDA_BIN" ]; then
        command -v wget >/dev/null || fail "wget not found"
        MINICONDA_SH="$(mktemp "$TMP_DIR/miniconda.XXXXXX.sh")"
        trap 'rm -f "$MINICONDA_SH"' EXIT
        log "INFO - downloading the Miniconda installer"
        wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O "$MINICONDA_SH"
        bash "$MINICONDA_SH" -b -p "$MINICONDA_DIR"
        "$MINICONDA_DIR/bin/conda" tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main || true
        "$MINICONDA_DIR/bin/conda" tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r || true
        CONDA_BIN="$MINICONDA_DIR/bin/conda"
    fi

    # Create the environment, or bring an existing one in line with build/env.yaml.
    mkdir -p "$ENV_DIR"
    if [ -x "$ENV_PREFIX/bin/python" ]; then
        "$CONDA_BIN" env update --prefix "$ENV_PREFIX" --file "$PYUFS_DIR/build/env.yaml" --prune --yes
    else
        "$CONDA_BIN" env create --prefix "$ENV_PREFIX" --file "$PYUFS_DIR/build/env.yaml" --yes
    fi
    [ -x "$ENV_PREFIX/bin/python" ] || fail "$ENV_PREFIX/bin/python missing after the env build"
    # Fail now, not in a later job, if the environment is broken.
    "$ENV_PREFIX/bin/python" -c "import dask.array, f90nml, xarray, xesmf, cfgrib, cartopy, yaml" \
        || fail "the conda env does not import its core packages; rebuild it: rm -rf $ENV_PREFIX and rerun"
    "$ENV_PREFIX/bin/python" "$PYUFS_DIR/build/pyufs_links.py"
fi

# The build scripts below run with the Python of this environment.
[ -x "$ENV_PREFIX/bin/python" ] || fail "conda env not found: $ENV_PREFIX (run without --skip-env)"
PYTHON="$ENV_PREFIX/bin/python"
# The env is not put on PATH: source builds must not pick up its libraries.

# Step 2: build SHiELD (the longest step; build/build_shield.py describes each stage).
# One build per release, sequentially; a failing build aborts the script (set -e).
if (( DO_SHIELD )); then
    (( ${#RELEASES[@]} )) || RELEASES=("")   # no --release: one build with the script default
    for release in "${RELEASES[@]}"; do
        log "INFO - building SHiELD ${release:-(default release)}"
        purge_modules
        "$PYTHON" "$PYUFS_DIR/build/build_shield.py" ${MACHINE_CONFIG:+--machine-config "$MACHINE_CONFIG"} ${release:+--release "$release"}
    done
fi
# Step 3: UFS_UTILS (chgres_cube, orog, make_hgrid, ...) for native preprocessing.
if (( DO_UFS )); then
    log "INFO - building UFS_UTILS"
    "$PYTHON" "$PYUFS_DIR/build/build_ufs.py" ${MACHINE_CONFIG:+--machine-config "$MACHINE_CONFIG"} ${UFS_ARGS[@]+"${UFS_ARGS[@]}"}
fi
# Step 4: FRE-NCtools (fregrid, make_hgrid, ...) for interactive use.
if (( DO_FRE )); then
    log "INFO - building FRE-NCtools"
    "$PYTHON" "$PYUFS_DIR/build/build_fre_nctools.py" ${MACHINE_CONFIG:+--machine-config "$MACHINE_CONFIG"} ${UFS_ARGS[@]+"${UFS_ARGS[@]}"}
fi
# Step 5: static fix data (orography, climatologies) used by the preprocessing.
if (( DO_FIX )); then
    purge_modules
    log "INFO - updating the fix data"
    PATH="$ENV_PREFIX/bin:$PATH" "$PYTHON" "$PYUFS_DIR/build/update_fix.py"
fi

log "INFO - done; set shield_exe (with its shield_release) and ufs_bin_dir in run_config.yaml to the paths printed above"