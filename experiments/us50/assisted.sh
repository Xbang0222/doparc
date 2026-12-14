#!/usr/bin/env bash
set -euo pipefail
work=${1:?usage: assisted.sh WORK_DIRECTORY}
out="$work/assisted"
if [[ ! -f "$work/traces/queries.json" ]]; then
    python -m experiments.us50.trace_inputs "$work/work" "$work/blinded/utc" "$work/traces"
fi
for mode in utc control; do
    python -u -m experiments.us50.predict "$work/traces" "$work/banks" "$work/terrain" "$out" \
        --profile trace --mode "$mode"
done
if [[ ! -e "$out/sha256.json" ]]; then
    python -m experiments.us50.score seal "$out" --paired-only
fi
if [[ ! -e "$out/metrics.json" ]]; then
    python -m experiments.us50.score score "$out" --paired-only --blind "$work/blinded" \
        --truth "$work/key.csv" --days "$work/days"
fi
echo STEP 同时刻描线测试完成
