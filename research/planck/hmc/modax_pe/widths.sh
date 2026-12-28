# Source from suite.sh after defining the common launch and cache functions.
# This suite requires a new output directory. Use the same T4 for all controls.
native cuda 1500 --scale-time 1410
test -s scratch/packed/dual.npz || exit 2
python -m modax_pe.step_limit "$root/scratch/limited" --step 0.03
export PYTHONPATH="$root/scratch/limited:$PYTHONPATH"
export NUMBA_CACHE_DIR="$root/cache-limited"
export JAX_COMPILATION_CACHE_DIR="$root/jit-limited"

width() {
    local key=$1 directions=$2 budget=$3
    shift 3
    run "$key" "$budget" python -m modax_pe.benchmark_modax "out/$key" scratch --name "$key" \
        --expect-ceiling 0.03 --compact --scan-large --max-directions-per-thread "$directions" "$@"
}

# No change in early or late equation count for the three width controls.
# Timings for their primal stages are replicates of the same calculation.
width capped 4 2550 --scale-time 2480
width pair 2 2000 --no-fd --scale-time 1920
width solo 1 2000 --no-fd --scale-time 1920 --reverse
best=$(python -m modax_pe.choose out capped pair solo)
echo "Lowest successful two-row joint median uses $best directions per thread."
# Compare against the very same grouping without eliminating late variables.
width drop "$best" 2040 --drop-frozen --scale-time 1960 --reverse
# Match the ceiling, full state, column grouping and input cosmologies of
# capped. Precision is process-wide. Keep the two compiler caches separate.
if (( SECONDS < 9950 )); then
    (
        export NUMBA_CACHE_DIR="$root/cache-limited-single"
        export JAX_COMPILATION_CACHE_DIR="$root/jit-limited-single"
        width cap32 4 1200 --precision single
    )
fi
run score 1450 python -m modax_pe.score_backends out/score scratch "$PLANCK_DATA" \
    cuda capped pair solo drop cap32
control=()
if test -s out/drop/dual.npz && test "$(cat drop.exit)" = 0; then
    control=(--drop-frozen)
fi

# Independent, synchronized parameter-to-Planck paths. The first uses the
# native clock, then a shared modax producer and the original CPU HyRex.
direct() {
    local key=$1 backend=$2 budget=$3
    shift 3
    run "$key" "$budget" python -m modax_pe.benchmark_live "out/$key" "$PLANCK_DATA" \
        --name "$key" --backend "$backend" "$@"
}
if (( SECONDS < 12900 )); then
    direct livecuda cuda 1030
fi
if (( SECONDS < 13600 )); then
    direct livemodax modax 1950 --width "$best" "${control[@]}"
fi
if (( SECONDS < 13700 )); then
    direct liveupstream upstream "$((15600-SECONDS))" --upstream "$upstream" --native-only
fi
for key in cuda capped pair solo drop score livecuda livemodax liveupstream; do
    test -f "$key.exit" && test "$(cat "$key.exit")" = 0 || exit 3
done
test -s out/score/drop_dual.npz && test -s out/livemodax/shared_dual.npz
