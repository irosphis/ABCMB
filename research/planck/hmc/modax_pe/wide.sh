# Separate standalone physical batch benchmark from the short Markov trajectories.
positions=$(realpath "${4:?Supply an archive of matched cosmologies}")
test -s "$positions"
tiles=1
case ${5:-} in
    ""|probe) ;;
    --wave-tiles) tiles=${6:?Supply the number of tiles} ;;
    *) echo "Use probe or --wave-tiles COUNT"; exit 2 ;;
esac
[[ "$tiles" =~ ^[1-9][0-9]*$ ]] && (( tiles <= 200 )) || exit 2
export PYTHONFAULTHANDLER=1
ulimit -c 0
# The optional diagnostic lives in an isolated process. Its status is saved
# even when a native failure prevents Python from returning an exception.
if [[ ${5:-} == probe ]]; then
    XLA_PYTHON_CLIENT_ALLOCATOR=platform run probe 120 python -m modax_pe.wide_probe out/probe
fi
python -m modax_pe.step_limit "$root/scratch/wide-src" --step 0.03
export PYTHONPATH="$root/scratch/wide-src:$PYTHONPATH"
export NUMBA_CACHE_DIR="$root/cache-wide"
# The JAX platform allocator failed while projecting the third pair on the T4.
export XLA_PYTHON_CLIENT_ALLOCATOR=bfc
run widecuda 2400 python -m modax_pe.wide cuda "$positions" "$PLANCK_DATA" out/widecuda
run widemodax 4900 python -m modax_pe.wide modax "$positions" "$PLANCK_DATA" out/widemodax \
    --width 1 --drop-frozen --wave-tiles "$tiles"
test "$(cat widecuda.exit)" = 0 && test "$(cat widemodax.exit)" = 0 || exit 4
