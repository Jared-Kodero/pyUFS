#!/bin/bash

# Run one Python stage of a case: stage.sh <stage> [arguments]
# A separate process, so the conda PATH and the modules never reach the SHiELD step.
set -e

stage=$1
case "$stage" in
    preprocess) script=core/driver.py ;;
    plugins) script=plugins/plugin_driver.py ;;
    shield_hook) script=core/fv3_shield_hook.py ;;
    regrid) script=core/fv3_regrid.py ;;
    finalize) script=core/fv3_finalize_run.py ;;
    *)
        echo "usage: stage.sh preprocess|plugins|shield_hook|regrid|finalize" >&2
        exit 2
        ;;
esac
shift

export CONDA_PREFIX="$(dirname "$(dirname "$PYUFS_PYTHON")")"
export PATH="$CONDA_PREFIX/bin:$PATH"
for f in "$CONDA_PREFIX"/etc/conda/activate.d/*.sh; do
    [ -f "$f" ] && source "$f"
done
if (( ${CASE_PREPROCESS_USE_CONTAINER:-0} == 0 )); then
    for m in $CASE_MODULES; do module load "$m"; done
fi

# preprocess and plugins run in the submit directory, the others in the case directory.
case "$stage" in
    shield_hook | regrid | finalize) cd "$CASE_DIR" ;;
esac

# shield_hook only logs the SHiELD step (0: before, -1: after); it never writes the exit code.
if [[ $stage == shield_hook ]]; then
    exec "$PYUFS_PYTHON" "$PYUFS_DIR/$script" "$@"
fi

set +e
"$PYUFS_PYTHON" "$PYUFS_DIR/$script" "$@"
exit_code=$?
echo "$exit_code" > "$CASE_DIR/exit_code"
exit "$exit_code"
