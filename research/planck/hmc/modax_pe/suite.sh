#!/usr/bin/env bash
# Run from an empty experiment directory with enough space for scratch histories.
set -eu -o pipefail
root=$PWD
here=$(dirname "$(realpath "$0")")
hmc=$(dirname "$here")
planck=$(dirname "$hmc")
repo=$(realpath "$planck/../..")
export PYTHONPATH="$repo:$planck:$hmc"
export PLANCK_DATA=$(realpath "$1")
upstream=$(realpath "$2")
export JAX_ENABLE_X64=true JAX_PLATFORMS=cuda,cpu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export MODAX_TARGET=cuda ABCMB_MODAX_CACHE=1
export JAX_COMPILATION_CACHE_DIR="$root/jit_cache"
export NUMBA_CACHE_DIR="$root/numba_cache"
# Leave per-arm directories isolated for timing unless the operator
# explicitly opts into reusing their own generated kernels across runs.
if [[ -n ${ABCMB_KERNEL_CACHE_DIR:-} ]]; then
    mkdir -p -m 700 -- "$ABCMB_KERNEL_CACHE_DIR"
    ABCMB_KERNEL_CACHE_DIR=$(realpath -- "$ABCMB_KERNEL_CACHE_DIR")
fi
export PYTHONUNBUFFERED=1
unset CLIPY_NOJAX
mkdir -p out scratch
test ! -d out/cuda || { echo "Use a new output directory"; exit 1; }
run() {
    local name=$1 seconds=$2 status=0
    local -x NUMBA_CACHE_DIR="${ABCMB_KERNEL_CACHE_DIR:-$NUMBA_CACHE_DIR}"
    shift 2
    printf 'Begin %s at %s\n' "$name" "$(date -u +%T)"
    timeout --kill-after 30 "$seconds" "$@" || status=$?
    echo "$status" >"$name.exit"
    printf 'Finished %s with %s at %s\n' "$name" "$status" "$(date -u +%T)"
}
native() {
    local key=$1 budget=$2
    shift 2
    run "$key" "$budget" python -m modax_pe.benchmark_native "$key" \
        "out/$key" scratch --upstream "$upstream" "$@"
}
mcmd() (
    local key=$1 budget=$2 step=$3
    shift 3
    if [ "$step" != 0 ]; then
        python -m modax_pe.step_limit "$root/scratch/$key-src" --step "$step"
        export PYTHONPATH="$root/scratch/$key-src:$PYTHONPATH"
        export NUMBA_CACHE_DIR="$root/cache-$key"
        export JAX_COMPILATION_CACHE_DIR="$root/jit-$key"
        set -- --expect-ceiling "$step" "$@"
    fi
    run "$key" "$budget" python -m modax_pe.benchmark_modax "out/$key" scratch --name "$key" "$@"
)
case "${3:-full}" in
    pipeline) source "$here/pipeline.sh"; exit $? ;;
    forces) source "$here/force_pairs.sh"; exit $? ;;
    band-force|shared-force|lane-force|packed-force|padding-time|horizon-force|band-hmc)
        positions=$(realpath "${4:?Supply the paired 384-row posterior input}")
        experiment=()
        shared_live=0
        if [[ $3 == band-hmc && " $* " == *" --shared-steps "* ]]; then
            shared_live=1
        fi
        if [[ $3 == padding-time ]]; then
            python -m modax_pe.reuse_padding "$root/scratch/band-src"
        elif [[ $3 == lane-force ]]; then
            python -m modax_pe.lane_saves "$root/scratch/band-src"
            experiment=(--shared-steps)
        elif [[ $3 == shared-force || $shared_live == 1 ]]; then
            python -m modax_pe.shared_steps "$root/scratch/band-src"
            experiment=(--shared-steps)
        else
            python -m modax_pe.step_limit "$root/scratch/band-src" --step 0.03 \
                --selected-saves --probe-window --probe-directed --stage-storage
        fi
        export PYTHONPATH="$root/scratch/band-src:$PYTHONPATH"
        export NUMBA_CACHE_DIR="$root/cache-band"
        export XLA_PYTHON_CLIENT_ALLOCATOR=bfc
        if [[ $shared_live == 0 ]]; then
            JAX_PLATFORMS=cpu run compile_together 1800 python -m modax_pe.prebuild \
                together out/compile_together.json
            [[ $(cat compile_together.exit) == 0 ]] || exit 4
        fi
        if [[ $3 == shared-force || $3 == lane-force || $shared_live == 1 ]]; then
            JAX_PLATFORMS=cpu run compile_shared 1800 python -m modax_pe.prebuild \
                shared out/compile_shared.json
            [[ $(cat compile_shared.exit) == 0 ]] || exit 4
        fi
        if [[ $3 == lane-force ]]; then
            JAX_PLATFORMS=cpu run compile_lanes 1800 python -m modax_pe.prebuild \
                lanes out/compile_lanes.json
            [[ $(cat compile_lanes.exit) == 0 ]] || exit 4
        fi
        if [[ $3 == horizon-force ]]; then
            JAX_PLATFORMS=cpu run compile_horizon 1800 python -m modax_pe.prebuild \
                horizon out/compile_horizon.json
            [[ $(cat compile_horizon.exit) == 0 ]] || exit 4
            run horizon-force 3600 python -m modax_pe.horizon_trial "$positions" "$PLANCK_DATA" out/horizon
            exit "$(cat horizon-force.exit)"
        fi
        if [[ $3 == padding-time ]]; then
            JAX_PLATFORMS=cpu run compile_padding 1800 python -m modax_pe.prebuild \
                reuse-padding out/compile_padding.json
            [[ $(cat compile_padding.exit) == 0 ]] || exit 4
            run padding-time 3600 python -m modax_pe.padding_trial "$positions" out/padding
            exit "$(cat padding-time.exit)"
        fi
        if [[ $3 == packed-force ]]; then
            shift 4
            run packed-force 3600 python -m modax_pe.packed_trial "$positions" "$PLANCK_DATA" out/packed "$@"
            exit "$(cat packed-force.exit)"
        fi
        if [[ $3 == band-hmc ]]; then
            shift 4
            run stream 34200 python -m modax_pe.run_stream out/stream "$PLANCK_DATA" "$positions" \
                --live-band --ode-precision single --host-workers 2 \
                --atomic-rates --early-system --merge-saves --column-pullback \
                --lowe-secant --foreground 512 "$@"
            test "$(cat stream.exit)" = 0 && test -s out/stream/reverse.npz || exit 4
            exit 0
        fi
        run band-force 3600 python -m modax_pe.band_force "$positions" "$PLANCK_DATA" out/band-force "${experiment[@]}"
        exit "$(cat band-force.exit)"
        ;;
    regimes)
        positions=$(realpath "${4:?Supply the retained physical positions}")
        shift 4
        probe=()
        if [[ " $* " == *" --controller-replay "* ]]; then probe+=(--probe-window); fi
        if [[ " $* " == *" --growth-replay "* || " $* " == *" --thermal-replay "* ]]; then
            python -m modax_pe.growth_guard "$root/scratch/value-src"
        else
            python -m modax_pe.step_limit "$root/scratch/value-src" --step 0.03 --selected-saves "${probe[@]}"
        fi
        export PYTHONPATH="$root/scratch/value-src:$PYTHONPATH"
        export NUMBA_CACHE_DIR="$root/cache-regimes"
        export XLA_PYTHON_CLIENT_ALLOCATOR=bfc
        run regimes 7200 python -m modax_pe.regime_endpoints "$positions" "$PLANCK_DATA" \
            out/regimes "$root/scratch/value-src" "$@"
        exit "$(cat regimes.exit)"
        ;;
    common)
        positions=$(realpath "${4:?Supply the retained physical positions}")
        shift 4
        python -m modax_pe.step_limit "$root/scratch/value-src" --step 0.03 --selected-saves
        export PYTHONPATH="$root/scratch/value-src:$PYTHONPATH"
        export NUMBA_CACHE_DIR="$root/cache-value64"
        export XLA_PYTHON_CLIENT_ALLOCATOR=bfc
        run common 5400 python -m modax_pe.common_endpoints "$positions" "$PLANCK_DATA" \
            out/common "$@"
        exit "$(cat common.exit)"
        ;;
    endpoints)
        positions=$(realpath "${4:?Supply the retained physical positions}")
        # The child compiler builds the nominal FP64 acceptance kernel.
        # The worker uses a tighter overlay for the second evolution.
        python -m modax_pe.step_limit "$root/scratch/value-src" --step 0.03 --selected-saves
        python -m modax_pe.step_limit "$root/scratch/fine-src" --step 0.0075 --selected-saves
        export PYTHONPATH="$root/scratch/fine-src:$PYTHONPATH"
        export NUMBA_CACHE_DIR="$root/cache-refined"
        export XLA_PYTHON_CLIENT_ALLOCATOR=bfc
        run endpoints 7200 python -m modax_pe.endpoint_batch solve "$positions" "$PLANCK_DATA" \
            out/endpoints "$root/scratch/value-src"
        exit "$(cat endpoints.exit)"
        ;;
    disco-values)
        # Use the original installed modax, in a different process on the same device.
        payload=$(realpath "${4:?Supply the ABCMB primary replay directory}")
        export PYTHONPATH="$hmc/forward:$PYTHONPATH"
        export JAX_COMPILATION_CACHE_DIR="$root/jit-disco"
        export NUMBA_CACHE_DIR="$root/cache-disco"
        export XLA_PYTHON_CLIENT_ALLOCATOR=bfc
        run disco 3000 python -m modax_pe.disco_values "$payload" "$PLANCK_DATA" out/disco
        exit "$(cat disco.exit)"
        ;;
    disco|disco-dual)
        # Run in a separate process with the unmodified installed library.
        payload=$(realpath "${4:?Supply a matched DISCO input record}")
        export PYTHONPATH="$hmc/forward:$PYTHONPATH"
        export JAX_COMPILATION_CACHE_DIR="$root/jit-disco"
        export NUMBA_CACHE_DIR="$root/cache-disco"
        export XLA_PYTHON_CLIENT_ALLOCATOR=bfc
        mode=()
        if [[ $3 == disco-dual ]]; then mode=(--dual-only); fi
        run disco 3000 python -m modax_pe.disco_planck "$payload" "$PLANCK_DATA" out/disco "${mode[@]}"
        exit "$(cat disco.exit)"
        ;;
    stream) source "$here/stream.sh"; exit $? ;;
    interior) source "$here/interior.sh"; exit $? ;;
    wide) source "$here/wide.sh"; exit $? ;;
    live) source "$here/live.sh"; exit $? ;;
    precision) source "$here/precision.sh"; exit $? ;;
    widths) source "$here/widths.sh"; exit $? ;;
    direct) source "$here/direct.sh"; exit $? ;;
    ensemble) source "$here/ensemble.sh"; exit $? ;;
    full) ;;
    *) echo "Use full, widths, direct, ensemble, precision, live, interior, stream, pipeline, forces, disco, disco-values, endpoints, common, regimes, band-force, shared-force, lane-force, packed-force, padding-time, horizon-force, band-hmc, disco-dual, or wide"; exit 2 ;;
esac
native cuda 1500 --scale-time 1410
test -s scratch/packed/dual.npz || exit 2
JAX_PLATFORMS=cpu run thresholds 180 python -m modax_pe.check_events \
    scratch/packed/dual.npz out/thresholds.json scratch/packed/fd_*.npz
JAX_PLATFORMS=cpu run fields 180 python -m modax_pe.check_compact \
    scratch/packed/dual.npz out/fields.json
mcmd modax 2700 0 --compact --check-motion --reverse
layout=()
if ! test -s out/modax/dual.npz; then
    layout=(--loop)
    mcmd loop 2100 0 --compact --loop --reverse
fi
native upstream 2100
if (( SECONDS < 8600 )); then
    mcmd capped 2650 0.03 --compact --scan-large --scale-time 2560 "${layout[@]}"
fi
if (( SECONDS < 9900 )); then
    native diffrax 1700 --no-fd --warm 2
fi
if (( SECONDS < 10800 )); then
    native tight 1100 --warm 2
fi
if (( SECONDS < 10900 )); then
    mkdir -p out/clock
    run clock 620 python -m modax_pe.check_clock scratch/clock.npy out/clock/summary.json
fi
if (( SECONDS < 11000 )) && test -s out/capped/dual.npz; then
    mcmd refined 1650 0.0075 --compact "${layout[@]}" --no-fd --tighten .04 --max-steps 8192 --warm 2
fi
if (( SECONDS < 11000 )); then
    mcmd full 1500 0 --no-fd "${layout[@]}"
fi
if (( SECONDS < 11300 )); then
    mcmd single 1100 0 --precision single --compact --no-fd --primal-only "${layout[@]}"
fi
if (( SECONDS < 11800 )); then
    native phase 850 --no-fd
fi
left=$((15600-SECONDS))
if ((left<330)); then exit 3; fi
run score "$left" python -m modax_pe.score_backends out/score scratch "$PLANCK_DATA" \
    cuda upstream diffrax modax loop capped tight full refined single phase
if (( SECONDS < 13700 )) && { test -s out/modax/dual.npz || test -s out/loop/dual.npz; }; then
    variant=compact
    if (( ${#layout[@]} )); then variant=loop; fi
    if test -s out/capped/dual.npz; then
        export PYTHONPATH="$root/scratch/capped-src:$PYTHONPATH"
        export NUMBA_CACHE_DIR="$root/cache-capped"
        export JAX_COMPILATION_CACHE_DIR="$root/jit-capped"
    fi
    run pilot 1750 python "$hmc/run_tangent.py" --modax "$variant" --data "$PLANCK_DATA" \
        --out out/pilot --chains 2 --rounds 16 --block 4 --audit 2 --audit-every 4 \
        --amplitude --foreground 512 --order 1 --dt .2 --steps 4 --seed 127262
fi
test "$(cat score.exit)" = 0
test -s out/score/cuda_dual.npz
test -s out/score/upstream_dual.npz
test -s out/score/modax_dual.npz || test -s out/score/loop_dual.npz
