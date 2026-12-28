# Source from suite.sh. Run each solver in a separate process on the same GPU.
# Separate disk caches prevent the native control from warming its competitors.
endpoint() (
    local key=${series:-live}$1 backend=$1 seconds=$2
    shift 2
    export JAX_COMPILATION_CACHE_DIR="$root/jit-live$backend"
    export NUMBA_CACHE_DIR="$root/cache-live$backend"
    run "$key" "$seconds" python -m modax_pe.benchmark_live "out/$key" "$PLANCK_DATA" \
        --name "$key" --backend "$backend" --native-only --warm 3 "$@"
)
endpoint upstream 2700 --upstream "$upstream" --chunk 100
endpoint diffrax 2900 --upstream "$upstream" --chunk 100
endpoint cuda 1500
if [[ ${4:-} == restart ]]; then
    series=reopen endpoint cuda 1500
fi
python -m modax_pe.step_limit "$root/scratch/live-src" --step 0.03
export PYTHONPATH="$root/scratch/live-src:$PYTHONPATH"
endpoint modax 2100 --width 1 --drop-frozen
required=(liveupstream livediffrax livecuda livemodax)
if [[ ${4:-} == restart ]]; then
    series=reopen endpoint modax 2100 --width 1 --drop-frozen
    required+=(reopencuda reopenmodax)
fi
for key in "${required[@]}"; do
    test "$(cat "$key.exit")" = 0 || exit 3
    test -s "out/$key/native_value.npz" && test -s "out/$key/native_dual.npz" || exit 4
done
