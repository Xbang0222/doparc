#!/usr/bin/env bash
# Controller only. Fetch a bounded part once, fan out to independent Colab runtimes.
# On each destination verify the SHA-256 of the final concatenation before extraction.
set -euo pipefail
source_vm=${1:?usage: shuttle_colab.sh SOURCE WORKDIR PREFIX LAST_PART DEST [DEST...]}
work=${2:?}; prefix=${3:?}; last=${4:?}; shift 4
[[ $# -ge 1 && $prefix =~ ^[a-zA-Z0-9_-]+$ && $last =~ ^[a-z]$ ]] || exit 2
for s in "$source_vm" "$@";do [[ $s =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2;done
limit=${DOPGEO_TRANSFERS:-2}
[[ $limit =~ ^[1-6]$ ]] || { echo "DOPGEO_TRANSFERS must be between 1 and 6" >&2;exit 2; }
# Optional fan-out of an existing, immutable relay. As with a fresh download,
# each destination must compare the concatenation with the source SHA-256.
cached=${DOPGEO_RELAY_CACHED:-0}
[[ $cached == 0 || $cached == 1 ]] || { echo "DOPGEO_RELAY_CACHED must be 0 or 1" >&2; exit 2; }
mkdir -p "$work"
transfer_file(){
    local i
    for i in 1 2 3;do
        if timeout -k 5 150 colab "$@" 2>&1 | sed -E 's#https?://[^ ]+#<endpoint>#g';then return 0;fi
    done
    return 1
}
echo "STEP start $(date +%s)"
pids=()
wait_transfers(){
    local failed=0
    for p in "${pids[@]}"; do wait "$p" || failed=1; done
    pids=()
    return "$failed"
}
for k in {a..z}; do
    f="$prefix.part-aa$k"
    (
      if [[ $cached == 1 ]]; then
        [[ -f "$work/$f" && -s "$work/$f" && ! -L "$work/$f" ]] || { echo "Missing relay part $f" >&2; exit 1; }
        echo "STEP reused $f $(date +%s)"
      else
        transfer_file download -s "$source_vm" "/content/$f" "$work/$f.incomplete"
        mv "$work/$f.incomplete" "$work/$f"
        echo "STEP staged $f $(date +%s)"
      fi
      writers=()
      for dest in "$@"; do
         (transfer_file upload -s "$dest" "$work/$f" "/content/$f";echo "STEP sent $f $dest $(date +%s)") &
         writers+=("$!")
      done
      rc=0
      for pid in "${writers[@]}"; do wait "$pid" || rc=1;done
      exit "$rc"
    ) &
    pids+=("$!")
    if ((${#pids[@]}>=limit));then wait_transfers;fi
    if [[ $k == "$last" ]];then break; fi
done
if ((${#pids[@]}));then wait_transfers;fi
echo "STEP finish $(date +%s)"
