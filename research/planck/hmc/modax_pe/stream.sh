# Source under suite.sh in a fresh directory with a running board monitor.
positions=$(realpath "${4:?Supply the frozen posterior positions}")
test -s "$positions"
shift 4
driver=modax_pe.run_stream
if [[ ${1:-} == --split ]]; then
    driver=modax_pe.run_split
    shift
fi
kernel_flags=()
if [[ ${1:-} == --affine ]]; then
    kernel_flags+=(--affine)
    shift
fi
if [[ ${1:-} == --coupled ]]; then
    kernel_flags+=(--coupled)
    shift
elif [[ ${1:-} == --rolled ]]; then
    kernel_flags+=(--rolled)
    shift
fi
if [[ ${1:-} == --stage-fields ]]; then
    kernel_flags+=(--stage-fields)
    shift
fi
if [[ ${1:-} == --selected-saves ]]; then
    kernel_flags+=(--selected-saves)
    shift
fi
if [[ ${1:-} == --stage-storage ]]; then
    kernel_flags+=(--stage-storage)
    shift
fi
if [[ ${1:-} == --source-window ]]; then
    [[ $driver == modax_pe.run_split ]] || { echo "Use source windows only for internal kicks"; exit 2; }
    kernel_flags+=(--source-window)
    shift
elif [[ ${1:-} == --adaptive-followers ]]; then
    [[ $driver == modax_pe.run_split ]] || { echo "Use adaptive followers with --split"; exit 2; }
    kernel_flags+=(--adaptive-followers hierarchy)
    shift
    set -- "$@" --adaptive-followers
fi
if [[ ${1:-} == --directed ]]; then
    kernel_flags+=(--directed)
    shift
fi
for flag in "$@"; do
    if [[ $flag == --modax-endpoint ]]; then
        [[ $driver == modax_pe.run_split ]] || { echo "Use the isolated endpoint with --split"; exit 2; }
        export ABCMB_DOUBLE_OVERLAY="$root/scratch/value-src"
        python -m modax_pe.step_limit "$ABCMB_DOUBLE_OVERLAY" --step 0.03 --selected-saves
        break
    fi
done
observer_profile='[[:space:]]--evolution-profile[=[:space:]](combined164|direct164)[[:space:]]'
if [[ " $* " =~ $observer_profile ]]; then
    if [[ $driver != modax_pe.run_split || ${kernel_flags[*]} != "--selected-saves" ]]; then
        echo "Use the five-field observer only in the selected-save split driver"
        exit 2
    fi
    python -m modax_pe.growth_guard "$root/scratch/stream-src"
else
    python -m modax_pe.step_limit "$root/scratch/stream-src" --step 0.03 "${kernel_flags[@]}"
fi
export PYTHONPATH="$root/scratch/stream-src:$PYTHONPATH"
export NUMBA_CACHE_DIR="$root/cache-stream"
export XLA_PYTHON_CLIENT_ALLOCATOR=bfc
ulimit -c 0
run stream 34200 python -m "$driver" out/stream "$PLANCK_DATA" "$positions" "$@"
test "$(cat stream.exit)" = 0 && test -s out/stream/reverse.npz || exit 4
