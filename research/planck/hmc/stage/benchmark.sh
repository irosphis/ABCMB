#!/usr/bin/env bash
# Run from research/planck on a single Tesla T4. Use a fresh output path.
set -euo pipefail
out=${1:-stage-results}
export PYTHONPATH="$PWD/../..:$PWD:$PWD/hmc:${PYTHONPATH:-}"
export JAX_PLATFORMS=cuda,cpu JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset CLIPY_NOJAX
python hmc/stage/points.py "$out/points"
failed=0
for label in baseline joint cyclic nested shift; do
    extra=()
    case "$label" in
        joint|cyclic) extra=(--implicit-mode "$label") ;;
        nested|shift) extra=(--node-design "hmc/stage/$label.json") ;;
    esac
    echo "Begin $label"
    status=0
    timeout 26m python -u hmc/run_forces.py --data "${PLANCK_DATA:-data}" \
        --out "$out/$label" --grid sparse --indexed-saves --row-major \
        --positions-from "$out/points" --rounds 1 "${extra[@]}" || status=$?
    echo "$status" > "$out/$label.status"
    echo "End $label $status"
    if (( status != 0 )); then
        failed=1
        if [[ $label == baseline ]]; then break; fi
    fi
done
exit "$failed"
