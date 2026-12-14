#!/usr/bin/env bash
# Independent single-factor reruns. Never change or overwrite the sealed original.
set -euo pipefail
work=${1:?usage: ablate.sh WORK_DIRECTORY}
for profile in motion harmonic dense; do
    out="$work/ablate/$profile"
    for mode in utc control; do
        python -u -m experiments.us50.predict "$work/blinded/utc" "$work/banks" "$work/terrain" "$out" \
            --profile "$profile" --mode "$mode"
    done
    if [[ ! -e "$out/sha256.json" ]]; then
        python -m experiments.us50.score seal "$out" --paired-only
    fi
done
for profile in motion harmonic dense; do
    out="$work/ablate/$profile"
    if [[ ! -e "$out/metrics.json" ]]; then
        python -m experiments.us50.score score "$out" --paired-only --blind "$work/blinded" \
            --truth "$work/key.csv" --days "$work/days"
    fi
done
echo STEP 单因素消融完成
