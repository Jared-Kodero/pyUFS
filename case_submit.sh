#!/bin/bash
# Submit the case in the current directory (the one holding run_config.yaml).
# Requires the pyufs conda environment (see setup_all.sh).

conda deactivate >/dev/null 2>&1

PYUFS_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="$PYUFS_DIR/envs/pyufs/bin/python"

if [[ ! -x "$PYTHON" ]]; then
    echo "CASE_SUBMIT - ERROR - pyufs Python not found: $PYTHON" >&2
    echo "CASE_SUBMIT - ERROR - Create it with: $PYUFS_DIR/setup_all.sh --skip-shield --skip-ufs --skip-fix" >&2
    exit 1
fi

exec "$PYTHON" "$PYUFS_DIR/launchers/case_submit.py"