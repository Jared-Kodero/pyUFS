#!/bin/bash

# Resume the failed case in the current directory from its last good restart.
# Ensembles: pass --ensembles (all members) or --member N [N ...] (selected).
# --restart-dir DIR starts a new case from the final restart of an archived run.
# Requires the pyufs conda environment (see setup_all.sh).

conda deactivate >/dev/null 2>&1

PYUFS_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="$PYUFS_DIR/envs/pyufs/bin/python"

if [[ ! -x "$PYTHON" ]]; then
    echo "CASE_CONTINUE - ERROR - pyufs Python not found: $PYTHON" >&2
    echo "CASE_CONTINUE - ERROR - Create it with: $PYUFS_DIR/setup_all.sh --skip-shield --skip-ufs --skip-fix" >&2
    exit 1
fi

exec "$PYTHON" "$PYUFS_DIR/launchers/case_continue.py" "$@"