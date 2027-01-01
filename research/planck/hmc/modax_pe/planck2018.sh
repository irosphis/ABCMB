#!/usr/bin/env bash
# Launch a physical ABCMB/Planck 2018 chain with a stored or a live response.
# The Python driver verifies the required inputs, ESA files and GPU environment.
set -euo pipefail
if (( $# < 3 )); then
    echo "Usage: bash planck2018.sh {time224|band200|weighted164|direct164|combined164|live164} INPUTS WORK [--prepare-only|--install] [--data PATH]" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
profile=$1
inputs=$2
work=$3
shift 3
case "$profile" in
    live164) exec python "$here/physical_run.py" direct "$work" --live-band \
              --positions "$inputs/positions.npz" --blocks 64 --seed 821379 "$@" ;;
    time224) optics=(--endpoint-sky ordered-offset-batch --primary-spline quintic
              --common-grid --single-tables --fp32-source-products --time-panels) ;;
    band200) optics=(--projection-profile disco) ;;
    weighted164|direct164|combined164) optics=(--evolution-profile "$profile") ;;
    *) echo "Unknown Planck profile: $profile" >&2; exit 2 ;;
esac
width=(--wide-endpoint)
for flag in "$@"; do
    case "$flag" in
        --endpoint-rows|--endpoint-rows=*|--wide-endpoint) width=() ;;
    esac
done
exec python "$here/physical_run.py" response "$work" \
    --positions "$inputs/positions.npz" --pilot-bank "$inputs/pilot.npz" \
    --bank-sha256 aadf6ef316867a30a7cecf290d3f948a532149aeee7217a349eed20d58f10470 \
    --chains 32 --blocks 48 --seed 728391 --linear-response "${width[@]}" \
    --pipeline-rounds apply --multiple-try --phase-precision sss --panel-opacity \
    --thermal-lu --thermal-batches --warm-frame 64 "${optics[@]}" "$@"
