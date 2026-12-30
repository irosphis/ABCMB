# Source from suite.sh. A single worker prepares one independent batch ahead.
positions=$(realpath "${4:?Supply matched Planck positions}")
width=${5:-4}
groups=${6:-2}
batches=${7:-6}
read -r -a modes <<< "${8:-double single}"
extra=()
budget=3600
if [[ ${9:-} == regimes ]]; then
    extra=(--regimes)
    budget=5100
fi
if [[ ${10:-} == optics ]]; then
    extra+=(--optical-work)
    budget=6000
fi
if [[ ${11:-} == dynamics ]]; then
    extra+=(--dynamics)
    budget=9000
fi
if [[ ${12:-} == paired ]]; then
    extra+=(--paired-debye)
    budget=9000
elif [[ ${12:-} == angles ]]; then
    extra+=(--radial-reciprocals --radial-blocks --moving-angles)
    budget=10800
elif [[ ${12:-} == blocks ]]; then
    extra+=(--radial-reciprocals --radial-blocks)
    budget=10800
elif [[ ${12:-} == layouts ]]; then
    extra+=(--radial-reciprocals --radial-layouts)
    budget=10800
elif [[ ${12:-} == reciprocals ]]; then
    extra+=(--radial-reciprocals)
    budget=9000
fi
if [[ ${13:-} == sources ]]; then
    extra+=(--source-tiles 4 --host-workers 2)
    budget=10800
fi
if [[ ${14:-} == bessel ]]; then
    extra+=(--radial-families 2)
fi
if [[ ${15:-} == bounded ]]; then
    extra+=(--bounded-sky)
fi
case "${16:-}" in
    moments) extra+=(--limber-moments) ;;
    panels) extra+=(--limber-blocks) ;;
    ""|off) ;;
    *) echo "Expected moments, panels or off"; exit 2 ;;
esac
if [[ ${17:-} == response ]]; then
    extra+=(--angular-response)
fi
case "${19:-}" in
    float32|float64) extra+=(--wave-precision "${19}") ;;
    ""|off) ;;
    *) echo "Expected float32, float64 or off"; exit 2 ;;
esac
ulimit -c 0
test -s "$positions"
case "${21:-}" in
    reduce) extra+=(--reduce-waves) ;;
    ""|off) ;;
    *) echo "Expected reduce or off"; exit 2 ;;
esac
export XLA_PYTHON_CLIENT_ALLOCATOR=bfc
kernel_flags=()
case "${18:-}" in
    affine) kernel_flags+=(--affine) ;;
    rolled) kernel_flags+=(--affine --rolled) ;;
    window) kernel_flags+=(--affine --coupled --stage-fields --probe-window); budget=$((budget + 4500)) ;;
    fields) kernel_flags+=(--affine --coupled --stage-fields); budget=$((budget + 3900)) ;;
    coupled) kernel_flags+=(--affine --coupled); budget=$((budget + 3600)) ;;
    ""|off) ;;
    *) echo "Expected affine, rolled, coupled, fields, window or off"; exit 2 ;;
esac
case "${20:-}" in
    selected) kernel_flags+=(--selected-saves); budget=$((budget + 900)) ;;
    ""|off) ;;
    *) echo "Expected selected or off"; exit 2 ;;
esac
case "${22:-}" in
    chain|storage|isolated|integrated)
        kernel_flags+=(--probe-window --probe-directed)
        if [[ ${22:-} == storage || ${22:-} == isolated || ${22:-} == integrated ]]; then
            kernel_flags+=(--stage-storage)
            budget=$((budget + 1800))
        fi
        if [[ ${22:-} == integrated ]]; then extra+=(--integrated-score); fi
        extra+=(--chain-kernel --host-workers 2)
        budget=$((budget + 3600))
        ;;
    ""|off) ;;
    *) echo "Expected chain, storage, isolated, integrated or off"; exit 2 ;;
esac
python -m modax_pe.step_limit "$root/scratch/pipeline-src" --step 0.03 "${kernel_flags[@]}"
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
        if [[ ${22:-} == isolated || ${22:-} == integrated ]]; then
            [[ $mode == single ]] || { echo "Prebuild the single precision controls only"; exit 2; }
            [[ ${20:-} == selected ]] || { echo "Use selected saves with isolated builds"; exit 2; }
            [[ ${18:-} == off ]] || { echo "Use the native Jacobian for ordering"; exit 2; }
            mkdir -p -m 700 -- "$NUMBA_CACHE_DIR"
            # Do not accumulate the LLVM and Enzyme state of unrelated
            # kernels in the process holding the physical pilot and optics.
            families=(value native directed window combined slots together)
            if [[ ${22:-} == integrated ]]; then families=(value together); fi
            for variant in "${families[@]}"; do
                name="compile_$variant"
                JAX_PLATFORMS=cpu run "$name" 1800 python -m modax_pe.prebuild \
                    "$variant" "out/$name.json"
                [[ $(cat "$name.exit") == 0 ]] || exit 4
            done
        fi
        run "$tag" "$budget" python -m modax_pe.run_pipeline "$positions" "$PLANCK_DATA" "out/$tag" \
            --precision "$mode" --width "$width" --groups "$groups" --batches "$batches" "${extra[@]}"
    )
    test -s "$tag.exit" && test "$(cat "$tag.exit")" = 0 || failed=1
done
exit "$failed"
