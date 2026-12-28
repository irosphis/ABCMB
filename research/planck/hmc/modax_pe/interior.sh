# Source from suite.sh. One device, shared CUDA endpoint metric and common random numbers.
precision=${4:-double}
case "$precision" in single|double|factors) ;; *) exit 2;; esac
common=(--round-trip --steps 3 --blocks 12 --block 4 --seed 270319 --dt .2 --ridge .05)
trajectory() {
    local name=$1 seconds=$2
    shift 2
    run "$name" "$seconds" python -m modax_pe.run_direct cuda "out/$name" "$PLANCK_DATA" \
        "${common[@]}" "$@"
    test "$(cat "$name.exit")" = 0 || exit 3
    test -s "out/$name/checkpoint.npz" || exit 4
}
trajectory scansmooth 3450
test -s out/scansmooth/metric.npz || exit 5
guided=(--metric out/scansmooth/metric.npz --lowe-secant)
trajectory scanguide 3450 "${guided[@]}"
python -m modax_pe.step_limit "$root/scratch/interior-src" --step 0.03
export PYTHONPATH="$root/scratch/interior-src:$PYTHONPATH"
export NUMBA_CACHE_DIR="$root/cache-interior"
trajectory scanmixed 5100 "${guided[@]}" --interior "$precision"
