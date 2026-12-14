#!/usr/bin/env bash
# One independent, bounded sync loop per runtime. Workloads stay on Colab.
set -euo pipefail
attach=0
if [[ ${1:-} == --attach ]]; then attach=1; shift; fi
first=${1:?usage: watch_colab.sh [--attach] SESSION [DIRECTORY [OTHER_SESSION ...]]}
dir=${2:-logs_colab/dashboard}
shift
if (( $# )); then shift; fi
sessions=("$first" "$@")
seen=" "
for name in "${sessions[@]}"; do
    [[ $seen != *" $name "* ]] || { echo "会话名重复 $name" >&2; exit 2; }
    seen+="$name "
    [[ $name =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,62}$ ]] || { echo "无效会话名 $name" >&2; exit 2; }
done
mkdir -p "$dir"
if [[ -e "$dir/stop" ]]; then echo "本次记录已封存，请换一个输出目录" >&2; exit 2; fi
cp "$(dirname "$0")/monitor.html" "$dir/index.html"
registry="$(dirname "$0")/monitor_registry.py"
operation=create
if (( attach )); then operation=attach; fi
python3 "$registry" "$operation" "$dir" "${sessions[@]}"

transport="$(dirname "$0")/monitor_transport.py"

sync_session() {
    local name=$1 dest="$dir/$1"
    mkdir -p "$dest"
    if [[ -e "$dest/stop" ]]; then return 0; fi
    if ! mkdir "$dest/.sync" 2>/dev/null; then echo "本目录已同步 $name" >&2; return 2; fi
    trap "rmdir $(printf '%q' "$dest/.sync") 2>/dev/null || true" EXIT
    local errors=0 key=${DOPGEO_SSH_KEY:-}
    while [[ ! -f "$dir/stop" && ! -f "$dest/stop" ]]; do
        if [[ -n $key && -f $key ]]; then
            if python3 "$transport" "$name" "$dest" --key "$key" 2>"$dest/transfer.log"; then
                errors=0
                continue
            fi
            [[ ! -e "$dir/stop" && ! -e "$dest/stop" ]] || break
        fi
        if python3 "$transport" "$name" "$dest" 2>"$dest/transfer.log"; then
            errors=0
        else
            ((errors+=1))
            if (( errors >= 12 )); then
                printf 'disconnect("%s");\n' "$name" >> "$dest/live.js"
                rmdir "$dest/.sync"
                return 1
            fi
        fi
        sleep 4
    done
    printf 'finish("%s");\n' "$name" >> "$dest/live.js"
    python3 "$registry" end "$dir" "$name"
    rmdir "$dest/.sync"
}
pids=()
trap 'for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done' EXIT
for name in "${sessions[@]}"; do
    sync_session "$name" &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
trap - EXIT
exit "$status"
