# Source this before any modal command: activates the train env, pins the
# Modal profile and refuses to continue unless the resolved workspace is the
# one you name in MODAL_EXPECTED_WORKSPACE (the active toml profile is never
# used implicitly). Example:
#   export MODAL_EXPECTED_WORKSPACE=<your-workspace>; source modal_train/env.sh
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
conda activate football-cv-train
if [ -z "${MODAL_EXPECTED_WORKSPACE:-}" ]; then
    echo "ABORT: set MODAL_EXPECTED_WORKSPACE to the Modal workspace to use" >&2
    return 1 2>/dev/null || exit 1
fi
export MODAL_PROFILE=$MODAL_EXPECTED_WORKSPACE
_ws=$(modal profile list 2>/dev/null | grep "•" | sed 's/[│┃]/ /g' | awk '{print $NF}')
if [ "$(modal profile current 2>/dev/null)" != "$MODAL_EXPECTED_WORKSPACE" ] || [ "$_ws" != "$MODAL_EXPECTED_WORKSPACE" ]; then
    echo "ABORT: Modal workspace resolved to '${_ws}', expected $MODAL_EXPECTED_WORKSPACE" >&2
    return 1 2>/dev/null || exit 1
fi
echo "modal workspace OK: ${_ws}"
