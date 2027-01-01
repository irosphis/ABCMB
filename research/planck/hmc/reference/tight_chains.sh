#!/usr/bin/env bash
# Start or resume the independent high-resolution CLASS control in its own directory.
set -euo pipefail
if (( $# < 4 || $# > 5 )); then
    echo "Usage: $0 DATA CLASS_PYTHON ANCHOR OUT [ROUNDS]" >&2
    exit 2
fi
hmc=$(dirname "$(dirname "$(realpath "$0")")")
repo=$(realpath "$hmc/../../..")
export PYTHONPATH="$repo:$hmc/..:$hmc${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true XLA_FLAGS=--xla_cpu_enable_fast_math=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset CLIPY_NOJAX
options=(--anchor-from "$3")
if [[ -s $4/summary.json && -s $4/checkpoint.npz ]]; then
    options=(--resume)
fi
exec python -u "$hmc/run_tangent.py" --data "$1" --out "$4" \
    --reference-python "$2" --reference-workers 4 --reference-level tight \
    "${options[@]}" --seed 3161509 --chains 4 --foreground 512 --amplitude \
    --rounds "${5:-640}" --block 16 --audit 10 --audit-every 64 \
    --steps 5 --dt 0.285 --order 2 --radius 1 --ridge 0.005
