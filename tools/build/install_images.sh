#!/bin/bash
# Pull the preprocess Apptainer image used by the workflow (container mode only;
# native mode uses setup_all.sh instead).
#
#   CONTAINERS_DIR=/path/to/containers TMP_DIR=/scratch bash install_images.sh [preprocess]
#
# Names select the images to pull (default: preprocess). An image that already exists is
# skipped, so the script is cheap to call before every job; FORCE=1 pulls it again.
# The image is written to $PREPROCESS_SIF (case_submit.py sets it from preprocess_image);
# when unset, to $CONTAINERS_DIR/preprocess.sif.
# The image tag defaults to "latest"; pin it with PREPROCESS_TAG.
# The images are pulled as published; nothing is unpacked or added. A manifest of
# source and checksum of each pulled image is written to $CONTAINERS_DIR/manifest/<name>.txt.
# The preprocess image provides the UFS_UTILS executables at /UFS_UTILS/exec; the Python
# stages run pyUFS/envs/pyufs (setup_all.sh) inside it.
set -euo pipefail

: "${CONTAINERS_DIR:?CONTAINERS_DIR must be set}"
TMP_DIR="${TMP_DIR:-${TMPDIR:-/tmp}}"

MANIFEST_DIR="$CONTAINERS_DIR/manifest"

declare -A SOURCES=(
    [preprocess]="docker://gfdlfv3/preprocessing:${PREPROCESS_TAG:-latest}"
)

declare -A TARGET=(
    [preprocess]="${PREPROCESS_SIF:-$CONTAINERS_DIR/preprocess.sif}"
)

log() { echo "$(date '+%Y-%m-%d %H:%M') - INSTALL_IMAGES - $*"; }
fail() {
    log "ERROR - $*" >&2
    exit 1
}

# --- 0. Which images to pull ---
NAMES=("$@")
(( ${#NAMES[@]} )) || NAMES=(preprocess)
TODO=()
for NAME in "${NAMES[@]}"; do
    [[ -v SOURCES[$NAME] ]] || fail "unknown image '$NAME' (preprocess)"
    if [[ -f "${TARGET[$NAME]}" && "${FORCE:-0}" != 1 ]]; then
        log "INFO - ${TARGET[$NAME]} exists; skipped"
    else
        TODO+=("$NAME")
    fi
done
(( ${#TODO[@]} )) || exit 0

# --- 1. Checks and scratch space ---
command -v apptainer >/dev/null || fail "apptainer not found"

mkdir -p "$CONTAINERS_DIR" "$MANIFEST_DIR" "$TMP_DIR"
WORK="$(mktemp -d "$TMP_DIR/apptainer.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/cache"

if command -v module >/dev/null 2>&1; then
    module purge || true
fi
unset LD_LIBRARY_PATH
export APPTAINER_CACHEDIR="$WORK/cache"

# --- 2. Pull and install; an image is replaced only after a successful pull ---
for NAME in "${TODO[@]}"; do
    log "INFO - pulling ${SOURCES[$NAME]}"
    apptainer pull "$WORK/$NAME.sif" "${SOURCES[$NAME]}"
    mkdir -p "$(dirname "${TARGET[$NAME]}")"
    mv -f "$WORK/$NAME.sif" "${TARGET[$NAME]}"
    {
        echo "pulled: $(date -u '+%Y-%m-%dT%H:%MZ')"
        echo "source: ${SOURCES[$NAME]}"
        echo "sha256: $(sha256sum "${TARGET[$NAME]}" | cut -d' ' -f1)"
    } >"$MANIFEST_DIR/$NAME.txt"
    log "INFO - wrote ${TARGET[$NAME]}"
done
log "INFO - manifest written to $MANIFEST_DIR"
