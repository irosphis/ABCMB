# Source under suite.sh with the matched posterior file in a fresh directory.
positions=$(realpath "${4:?Supply the 384 matched posterior positions}")
stride=${5:-1}
tiles=${6:-1}
test -s "$positions"
ulimit -c 0
export XLA_PYTHON_CLIENT_ALLOCATOR=bfc
extra=()
required=(forcesdouble forcessingle)
case ${7:-} in
    "") ;;
    disco) extra=(--forwards 6 --factored --atomic-rates); required+=(disco) ;;
    disco-single) extra=(--forwards 6 --factored --atomic-rates); required=(forcessingle) ;;
    *) echo "Expected disco or disco-single"; exit 2 ;;
esac
python -m modax_pe.step_limit "$root/scratch/pairs-src" --step 0.03
abcmb_pairs() (
    local precision=$1 tag="forces$1"
    export PYTHONPATH="$root/scratch/pairs-src:$PYTHONPATH"
    export JAX_COMPILATION_CACHE_DIR="$root/jit-$tag"
    export NUMBA_CACHE_DIR="$root/cache-$tag"
    run "$tag" 3900 python -m modax_pe.force_pairs "$positions" "$PLANCK_DATA" "out/$tag" \
        --precision "$precision" --stride "$stride" --wave-tiles "$tiles" "${extra[@]}"
)
if [[ ${7:-} != disco-single ]]; then
    abcmb_pairs double
fi
if [[ ${7:-} == disco ]] && grep -q '"base_end":' out/forcesdouble/summary.json; then
    (
        # The reference uses the original installed modax with its native controller.
        export PYTHONPATH="$hmc/forward:$PYTHONPATH"
        export JAX_COMPILATION_CACHE_DIR="$root/jit-disco"
        export NUMBA_CACHE_DIR="$root/cache-disco"
        run disco 3000 python -m modax_pe.disco_planck out/forcesdouble "$PLANCK_DATA" out/disco
    )
fi
abcmb_pairs single
for tag in "${required[@]}"; do
    test -s "$tag.exit" && test "$(cat "$tag.exit")" = 0 || exit 4
done
