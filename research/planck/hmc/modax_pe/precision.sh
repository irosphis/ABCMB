# Called from suite.sh. Keep single-precision typing in separate processes.
# CUDA writes scratch/batches only when scaling is enabled. Both readers
# use the same independently prepared rows at counts four and eight.
late=(--compact --max-directions-per-thread 1 --drop-frozen)
case ${4:-all} in
    all) subset=() ;;
    resident) subset=(--no-fd) ;;
    *) echo "Use all or resident for the precision suite"; exit 2 ;;
esac
native cuda 1500 --scale-time 1410 "${subset[@]}"
for file in scratch/packed/dual.npz scratch/batches/{0,1}_{1,2,3}.npz; do
    test -s "$file" || { echo "Missing CUDA fixture $file"; exit 2; }
done
if [[ ${4:-all} == resident ]]; then
    mcmd late 2050 0.03 "${late[@]}" --scan-large --scale-time 1900 --no-fd
    test "$(cat cuda.exit)" = 0 && test "$(cat late.exit)" = 0 || exit 3
    exit 0
fi

run quotients 330 python -m modax_pe.quotient_probe scratch/packed/dual.npz out/quotients

# Changing just the two denominators. Retain failed calls and their exit
# codes. The scorer reads only complete, finite histories with a digest.
four=(--compact --max-directions-per-thread 4)
mcmd cap32 1450 0.03 "${four[@]}" --precision single --no-fd
mcmd split32 1650 0.03 "${four[@]}" --precision single --split-quotients
mcmd capped 1550 0.03 "${four[@]}"

# Repeat at one direction per thread with the identified late equations.
# The double control repeats the failed eight-row launch in the original
# allocator, now filling constant fields only after merging copies.
mcmd late 2050 0.03 "${late[@]}" --scan-large --scale-time 1900
mcmd late32 1720 0.03 "${late[@]}" --precision single --split-quotients
mcmd factors 1720 0.03 "${late[@]}" --single-factors
if (( SECONDS < 11500 )); then
    mcmd split64 1660 0.03 "${four[@]}" --split-quotients --no-fd
fi

run score "$((15400-SECONDS))" python -m modax_pe.score_backends out/score scratch "$PLANCK_DATA" \
    cuda cap32 split32 capped late late32 factors split64
for key in cuda quotients split32 capped late late32 factors score; do
    test "$(cat "$key.exit")" = 0 || exit 3
done
test -s out/score/late32_dual.npz && test -s out/score/split32_dual.npz
