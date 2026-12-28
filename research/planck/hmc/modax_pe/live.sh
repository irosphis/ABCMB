# Source from suite.sh. Run each solver in a separate process on the same GPU.
# Separate disk caches prevent the native control from warming its competitors.
endpoint() (
    local key=live$1 backend=$1 seconds=$2
    shift 2
    export JAX_COMPILATION_CACHE_DIR="$root/jit-$key"
    export NUMBA_CACHE_DIR="$root/cache-$key"
    run "$key" "$seconds" python -m modax_pe.benchmark_live "out/$key" "$PLANCK_DATA" \
        --name "$key" --backend "$backend" --native-only --warm 3 "$@"
)
endpoint upstream 2700 --upstream "$upstream" --chunk 100
endpoint diffrax 2900 --upstream "$upstream" --chunk 100
endpoint cuda 1500
python -m modax_pe.step_limit "$root/scratch/live-src" --step 0.03
export PYTHONPATH="$root/scratch/live-src:$PYTHONPATH"
endpoint modax 2100 --width 1 --drop-frozen
for key in liveupstream livediffrax livecuda livemodax; do
    test "$(cat "$key.exit")" = 0 || exit 3
    test -s "out/$key/native_value.npz" && test -s "out/$key/native_dual.npz" || exit 4
done
