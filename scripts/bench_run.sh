#!/usr/bin/env bash
# 做一套合成真值题：每道题的每种漏斗配置跑一次 search-pair，跑过的跳过（可以随时中断、重新开始）。
#
# 用法（仓库根目录）：
#   scripts/bench_run.sh bench/b40                 # 矩形 + 山谷两种都跑（configs.txt、configs_band.txt）
#   scripts/bench_run.sh bench/b40 band            # 只跑山谷版
#   PART=1/4 scripts/bench_run.sh bench/b40        # 4 台机器分着跑，这台跑第 1 份（行号 % 4 == 1）
#   TIMEOUT=900 scripts/bench_run.sh bench/b40     # 每次搜索最多 900 秒，超时记为 timeout_<版本>.txt（不再重跑）
#   REVERSE=1 PART=1/2 scripts/bench_run.sh ...     # 倒着跑：和另一台正着跑同一份的机器在中间会合
# 题目目录里有 skip_<版本> 文件的题跳过（多台机器抢同一份题时，由协调脚本互相告知"这题别人在跑/跑完了"）。
#
# 每题的日志写在题目目录的 search_<variant>.log，用时写在 seconds_<variant>.txt（秒 机器名 核数）。
# 全部做完后：dopgeo bench score bench/b40；两种漏斗对比：python3 scripts/ablation_report.py bench/b40
set -uo pipefail

dir=${1:?用法：scripts/bench_run.sh 题目目录 [box|band ...]}
shift
variants=("$@")
[ ${#variants[@]} -eq 0 ] && variants=(box band)
part=${PART:-0/1}
i=${part%/*}
n=${part#*/}
budget=${TIMEOUT:-0}

for v in "${variants[@]}"; do
  case $v in
    box)  list="$dir/configs.txt"; out=out ;;
    band) list="$dir/configs_band.txt"; out=out_band ;;
    conus) list="$dir/configs_conus.txt"; out=out_conus ;;
    *) echo "不认识的漏斗：$v（可选 box、band、conus）" >&2; exit 2 ;;
  esac
  [ -f "$list" ] || { echo "没有 $list，跳过 $v"; continue; }
  order=cat
  [ "${REVERSE:-0}" = 1 ] && order=tac
  awk -v i="$i" -v n="$n" 'NR % n == i' "$list" | $order | while read -r cfg; do
    d=$(dirname "$cfg")
    if [ -f "$d/$out/summary.json" ] || [ -f "$d/timeout_$v.txt" ] || [ -f "$d/skip_$v" ]; then continue; fi
    t0=$(date +%s)
    if [ "$budget" -gt 0 ]; then
      timeout --kill-after=30 "$budget" dopgeo search-pair "$cfg" < /dev/null > "$d/search_$v.log" 2>&1
    else
      dopgeo search-pair "$cfg" < /dev/null > "$d/search_$v.log" 2>&1
    fi
    rc=$?
    sec=$(( $(date +%s) - t0 ))
    if [ $rc -eq 0 ]; then
      echo "$sec $(hostname) $(nproc)" > "$d/seconds_$v.txt"     # 用时（秒）、机器、核数：消融对比用
      echo "$(date -u +%T) 完成 $v $d（${sec}s）"
    elif [ "$budget" -gt 0 ] && { [ $rc -eq 124 ] || [ $rc -eq 137 ]; }; then
      echo "$sec $(hostname) $(nproc) budget=$budget" > "$d/timeout_$v.txt"
      echo "$(date -u +%T) 超时 $v $d（超过 ${budget}s）"
    else
      echo "$(date -u +%T) 失败 $v $d（exit $rc），见 $d/search_$v.log"
    fi
  done
done
