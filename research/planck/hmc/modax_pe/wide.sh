# Separate standalone physical batch benchmark from the short Markov trajectories.
positions=$(realpath "${4:?Supply an archive of matched cosmologies}")
test -s "$positions"
export PYTHONFAULTHANDLER=1
ulimit -c 0
# The optional diagnostic lives in an isolated process. Its status is saved
# even when a native failure prevents Python from returning an exception.
if [[ ${5:-} == probe ]]; then
    XLA_PYTHON_CLIENT_ALLOCATOR=platform run probe 120 python -m modax_pe.wide_probe out/probe
fi
python -m modax_pe.step_limit "$root/scratch/wide-src" --step 0.03
export PYTHONPATH="$root/scratch/wide-src:$PYTHONPATH"
export NUMBA_CACHE_DIR="$root/cache-wide"
measure_pair() {
    local first=${1}cuda second=${1}modax
    run "$first" 2400 python -m modax_pe.wide cuda "$positions" "$PLANCK_DATA" "out/$first"
    if [[ $(cat "$first.exit") == 139 ]]; then return 139; fi
    run "$second" 4900 python -m modax_pe.wide modax "$positions" "$PLANCK_DATA" "out/$second" \
        --width 1 --drop-frozen
    if [[ $(cat "$second.exit") == 139 ]]; then return 139; fi
    test "$(cat "$first.exit")" = 0 && test "$(cat "$second.exit")" = 0 || return 4
}
export XLA_PYTHON_CLIENT_ALLOCATOR=platform
failure=0
measure_pair wide || failure=$?
if (( failure == 139 )); then
    # Retain the failed trace. Keep both members of any retry on the same allocator.
    export XLA_PYTHON_CLIENT_ALLOCATOR=bfc
    measure_pair pooled
else
    exit "$failure"
fi
