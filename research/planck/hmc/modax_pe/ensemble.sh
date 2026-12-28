#!/usr/bin/env bash
# Called by suite.sh in a fresh run directory. Use two independent
# processes per backend so the timing includes a clean allocator state.
pilot=$(realpath "${4:?Supply the fixed expansion directory}")
positions=$(realpath "${5:?Supply the paired posterior input archive}")
rounds=${6:-2048}
[[ "$rounds" =~ ^[0-9]+$ ]] && (( rounds >= 16 )) || exit 2
selection=${7:-compact}
case "$selection" in compact|check-reduced) ;; *) exit 2;; esac
test -s "$pilot/anchor.npz"
test -s "$pilot/summary.json"
test -s "$positions"
common=(--data "$PLANCK_DATA" --chains 8 --block 16 --steps 5 --dt .285 --ridge .005
        --order 2 --radius 1 --seed 759021 --rate 512 --audit 10 --audit-every 64
        --anchor-from "$pilot" --amplitude --foreground 512 --atomic-rates
        --local-radial float32 --angle-fraction .125 --angle-precision float32 --radial-support full)

# Use the same momentum stream in the short timing control, and a new
# stream relative to the older four-chain comparison used for inference.
run timingcuda 1450 python "$hmc/run_tangent.py" "${common[@]}" --out out/timingcuda \
    --rounds 96 --ode-method rodas5p --align-events --descending --register-factors --phase-limit
run pairedcuda 1100 python -m modax_pe.paired run cuda "$positions" "$PLANCK_DATA" out/pairedcuda

python -m modax_pe.step_limit "$root/scratch/limited" --step 0.03
export PYTHONPATH="$root/scratch/limited:$PYTHONPATH"
export NUMBA_CACHE_DIR="$root/cache-limited"
export JAX_COMPILATION_CACHE_DIR="$root/jit-limited"
run pairedmodax 1600 python -m modax_pe.paired run modax "$positions" "$PLANCK_DATA" out/pairedmodax
test "$(cat pairedmodax.exit)" = 0 || exit 3

variant=compact
if [[ "$selection" = check-reduced ]]; then
    run pairedreduced 1600 python -m modax_pe.paired run modax \
        "$positions" "$PLANCK_DATA" out/pairedreduced --reader reduced
    if test "$(cat pairedreduced.exit)" = 0; then
        variant=$(python -m modax_pe.select_reader out)
    fi
fi
case "$variant" in reduced|compact) ;; *) exit 5;; esac
printf 'Selected %s reader before initializing any chain.\n' "$variant"
run ensemble "$((15600-SECONDS))" python "$hmc/run_tangent.py" "${common[@]}" \
    --out out/ensemble --rounds "$rounds" --modax "$variant"
# Isolate ODE and LU precision at the same 384 posterior rows. This
# runs in a separate process after sampling, with independent caches.
if (( SECONDS < 14400 )) && test "$(cat ensemble.exit)" = 0; then
    (
        export NUMBA_CACHE_DIR="$root/cache-limited-single"
        export JAX_COMPILATION_CACHE_DIR="$root/jit-limited-single"
        run pairedsingle 1150 python -m modax_pe.paired run modax \
            "$positions" "$PLANCK_DATA" out/pairedsingle --precision single
    )
fi
# At two rows the full coefficient table was faster in the primal
# control. Re-evaluate the same retained positions after sampling to
# test this at eight rows without changing the sampled target.
if (( SECONDS < 14200 )) && test "$(cat ensemble.exit)" = 0; then
    run pairedtable "$((15600-SECONDS))" python -m modax_pe.paired run modax \
        "$positions" "$PLANCK_DATA" out/pairedtable --reader full
fi
for key in timingcuda pairedcuda pairedmodax ensemble; do
    test "$(cat "$key.exit")" = 0 || exit 4
done
