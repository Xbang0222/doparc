#!/usr/bin/env bash
# CPU prepares the next duration while GPU ranks the previous one.
set -euo pipefail
root=${1:?provide the US50 work directory}
export PYTHONPATH=src
[[ -e "$root/short/30/input/queries.json" ]] || python -u -m experiments.stress.short "$root"

cache_short_audio(){
  python -u -m experiments.us50.cache "$root/short/$1/input" "$root/days" "$root/short/$1/banks" --workers "${WORKERS:-3}" --timing-only
}
cache_short_audio 10
for n in 10 20 30; do
  f="$root/short/$n"
  if (( n<30 ));then cache_short_audio "$((n+10))" & child=$!;fi
  for mode in utc control;do
    python -u -m experiments.us50.predict "$f/input" "$f/banks" "$root/terrain" "$f/predictions" --mode "$mode" --backend gpu
  done
  if (( n<30 ));then wait "$child";fi
  if [[ ! -e "$f/predictions/sha256.json" ]];then python -m experiments.us50.score seal "$f/predictions" --paired-only;fi
  if [[ ! -e "$f/predictions/metrics.json" ]];then
    python -m experiments.us50.score score "$f/predictions" --paired-only --blind "$root/blinded" --truth "$root/key.csv" --days "$root/days"
  fi
  echo "STEP 完成 ${n} 秒的 20 对及 20 个错时对照"
done
cd "$root"
tar -czf short-results.tgz short/*/predictions short/*/input/queries.json
echo "STEP 短片对照结束"
