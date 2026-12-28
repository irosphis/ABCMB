# Called from suite.sh after defining shared environment and launch helpers.
# Keep all measurements on one GPU, with a single proposal metric.
directions=${4:-4}
hierarchy=${5:-full}
case "$directions" in 1|2|4) ;; *) exit 2;; esac
late=()
case "$hierarchy" in full) ;; drop) late=(--drop-frozen);; *) exit 2;; esac
common=(--steps 3 --blocks 4 --block 4 --seed 270319 --dt .2 --ridge .05 --compare-wrapper)
run scancuda 3000 python -m modax_pe.run_direct cuda out/scancuda "$PLANCK_DATA" "${common[@]}"
test -s out/scancuda/metric.npz || exit 3
python -m modax_pe.step_limit "$root/scratch/limited" --step 0.03
export PYTHONPATH="$root/scratch/limited:$PYTHONPATH"
export NUMBA_CACHE_DIR="$root/cache-limited"
export JAX_COMPILATION_CACHE_DIR="$root/jit-limited"
run scanmodax 6900 python -m modax_pe.run_direct modax out/scanmodax "$PLANCK_DATA" \
    --metric out/scancuda/metric.npz --width "$directions" "${late[@]}" "${common[@]}"
test "$(cat scancuda.exit)" = 0 && test "$(cat scanmodax.exit)" = 0
