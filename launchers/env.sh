# A separate process, so the conda PATH and the modules never reach the SHiELD step.
set -e

export CONDA_PREFIX="$(dirname "$(dirname "$PYUFS_PYTHON")")"
export PATH="$CONDA_PREFIX/bin:$PATH"
for f in "$CONDA_PREFIX"/etc/conda/activate.d/*.sh; do
    [ -f "$f" ] && source "$f"
done
if (( ${CASE_PREPROCESS_USE_CONTAINER:-0} == 0 )); then
    for m in $CASE_MODULES; do module load "$m"; done
fi

exec "$@"