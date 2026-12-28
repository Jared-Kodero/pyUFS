#!/bin/bash -l

# case_run.sh - main driver script for running a SHiELD case as a batch job

# -------------------------------------------------------------------------#
# --- DO NOT MODIFY BELOW THIS FILE UNLESS YOU KNOW WHAT YOU ARE DOING! --- #
# -------------------------------------------------------------------------#

set -e

module purge 2>/dev/null || true


cd "$SUBMIT_DIR"

export CASE_DIR="$CASE_ROOT_DIR/$CASE_PARENT_DIR/$CASE_NAME"
ARCHIVE_DIR="$ARCHIVE_ROOT_DIR/${CASE_ARCHIVE_SUBDIR%/}"
[[ ${CASE_ARCHIVE_SUBDIR%/} == "$CASE_PARENT_DIR" ]] || ARCHIVE_DIR+="/$CASE_PARENT_DIR"
export ARCHIVE_DIR="$ARCHIVE_DIR/$CASE_NAME"




if [ -z "$CASE_RUN_START_TIME" ]; then
    export CASE_RUN_START_TIME=$(date +%s)
fi

export SESSION_START_TIME=$(date +%s)



# PREPARE DIRECTORIES
mkdir -p "$CASE_DIR"



# MPI and libraries of build/build_basics.py (no modules)
if [[ -z $CASE_MODULES && -f $PYUFS_DIR/bin/deps/env.sh ]]; then
    source "$PYUFS_DIR/bin/deps/env.sh"
fi

# CREATE SYMLINK TO CASE_DIR
rm -f "$CASE_DATA_SYMLINK"
ln -s "$CASE_DIR" "$CASE_DATA_SYMLINK"


# RUNTIME FILES
EXIT_CODE_FILE="$CASE_DIR/exit_code"

echo 0 > "$EXIT_CODE_FILE"

# CHECK FOR PREVIOUS RUN
if (( CASE_RESUBMIT_INDEX  > 0 )); then
    exec >>"$CASE_LOG_FILE" 2>&1
else
     exec >"$CASE_LOG_FILE" 2>&1
fi


export TMPDIR="$CASE_DIR/TMP"
[ -n "$CASE_DIR" ] && rm -rf "$TMPDIR"
mkdir -p "$TMPDIR"

STAGE="$PYUFS_DIR/launchers/stage.sh"


$STAGE preprocess  # stage grid and IC files (if needed)

# Preprocess-only cases stop here (the driver has logged the completion).
if (( CASE_PREPROCESS_ONLY == 1 )); then exit "$(<"$EXIT_CODE_FILE")"; fi

if (( $(<"$EXIT_CODE_FILE") == 0 )); then $STAGE plugins || true; fi

SHIELD="$CASE_DIR/shield"




# Stage exit codes are carried by EXIT_CODE_FILE, so a failed stage still
# reaches the log copy below instead of aborting under set -e.
if (( $(<"$EXIT_CODE_FILE") == 0 )); then
    $STAGE shield_hook 0 || true
    $SHIELD || true
    $STAGE shield_hook -1 || true
fi
if (( $(<"$EXIT_CODE_FILE") == 0 )); then $STAGE regrid || true; fi
if (( $(<"$EXIT_CODE_FILE") == 0 )); then $STAGE finalize || true; fi

EXIT_CODE=$(<"$EXIT_CODE_FILE")

if (( EXIT_CODE == 0 )); then
    rm -rf "$TMPDIR"
    unset TMPDIR
fi


if (( EXIT_CODE == 0 && CASE_RESUBMIT_INDEX < CASE_RESUBMIT_MAX )); then
    CASE_OPEN_MODE="append"
    CASE_RESUBMITTING=1
    CASE_RESUBMIT_INDEX=$((CASE_RESUBMIT_INDEX + 1))
    export CASE_CONTINUE_RUN=0  # only the segment started by case_continue.sh resumes
    unset CASE_RESTART_DIR CASE_RESTART_STATE  # only the first job stages a restart
    source "$PYUFS_DIR/launchers/schedulers/${CASE_SCHEDULER:-slurm}"
    exit 0
fi

exit "$EXIT_CODE"