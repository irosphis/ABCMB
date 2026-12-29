# Source from suite.sh. A single worker prepares one independent batch ahead.
positions=$(realpath "${4:?Supply matched Planck positions}")
width=${5:-4}
groups=${6:-2}
batches=${7:-6}
read -r -a modes <<< "${8:-double single}"
ulimit -c 0
test -s "$positions"
export XLA_PYTHON_CLIENT_ALLOCATOR=bfc
python -m modax_pe.step_limit "$root/scratch/pipeline-src" --step 0.03
failed=0
for mode in "${modes[@]}"; do
    case "$mode" in
        "double"|"single") ;;
        *) echo "Invalid precision"; exit 2 ;;
    esac
    tag="pipeline$mode"
    (
        export PYTHONPATH="$root/scratch/pipeline-src:$PYTHONPATH"
        export JAX_COMPILATION_CACHE_DIR="$root/jit-$tag"
        export NUMBA_CACHE_DIR="$root/cache-$tag"
        run "$tag" 3600 python -m modax_pe.run_pipeline "$positions" "$PLANCK_DATA" "out/$tag" \
            --precision "$mode" --width "$width" --groups "$groups" --batches "$batches"
    )
    test -s "$tag.exit" && test "$(cat "$tag.exit")" = 0 || failed=1
done
exit "$failed"
