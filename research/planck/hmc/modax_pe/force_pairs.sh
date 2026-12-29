# Source under suite.sh with the matched posterior file in a fresh directory.
positions=$(realpath "${4:?Supply the 384 matched posterior positions}")
stride=${5:-1}
tiles=${6:-1}
test -s "$positions"
ulimit -c 0
export XLA_PYTHON_CLIENT_ALLOCATOR=bfc
python -m modax_pe.step_limit "$root/scratch/pairs-src" --step 0.03
export PYTHONPATH="$root/scratch/pairs-src:$PYTHONPATH"
for precision in double single; do
    tag="forces$precision"
    export JAX_COMPILATION_CACHE_DIR="$root/jit-$tag"
    export NUMBA_CACHE_DIR="$root/cache-$tag"
    run "$tag" 3600 python -m modax_pe.force_pairs "$positions" "$PLANCK_DATA" "out/$tag" \
        --precision "$precision" --stride "$stride" --wave-tiles "$tiles"
done
for tag in forcesdouble forcessingle; do
    test "$(cat "$tag.exit")" = 0 || exit 4
done
