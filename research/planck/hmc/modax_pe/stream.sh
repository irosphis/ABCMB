# Source under suite.sh in a fresh directory with a running board monitor.
positions=$(realpath "${4:?Supply the frozen posterior positions}")
test -s "$positions"
shift 4
python -m modax_pe.step_limit "$root/scratch/stream-src" --step 0.03
export PYTHONPATH="$root/scratch/stream-src:$PYTHONPATH"
export NUMBA_CACHE_DIR="$root/cache-stream"
export XLA_PYTHON_CLIENT_ALLOCATOR=bfc
ulimit -c 0
run stream 34200 python -m modax_pe.run_stream out/stream "$PLANCK_DATA" "$positions" "$@"
test "$(cat stream.exit)" = 0 && test -s out/stream/reverse.npz || exit 4
