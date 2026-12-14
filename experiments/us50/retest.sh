#!/usr/bin/env bash
# No answer table is opened by the predictors. Keep alternate banks in a separate directory.
set -euo pipefail
work=${1:?usage: retest.sh WORK_DIRECTORY}
for arm in ridge broad; do
    bank="$work/banks"
    if [[ "$arm" == broad ]]; then
        bank="$work/broadbanks"
        python -u -m experiments.us50.cache "$work/blinded/utc" "$work/days" "$bank" --speeds 0 300 --workers 2
    fi
    dest="$work/retest/$arm"
    for mode in utc control; do
        python -u -m experiments.us50.predict "$work/blinded/utc" "$bank" "$work/terrain" "$dest" \
            --profile "$arm" --mode "$mode"
    done
    if [[ ! -f "$dest/sha256.json" ]]; then
        python -m experiments.us50.score seal "$dest" --paired-only
    fi
done
for arm in ridge broad; do
    dest="$work/retest/$arm"
    if [[ ! -f "$dest/metrics.json" ]]; then
        python -m experiments.us50.score score "$dest" --paired-only --blind "$work/blinded" \
            --days "$work/days" --truth "$work/key.csv"
    fi
done
echo STEP 速度与持续性对照完成
