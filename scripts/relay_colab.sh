#!/usr/bin/env bash
# Bridge two authenticated SSH streams. All Python and batch state live on Colab.
set -euo pipefail
umask 077

usage() {
    echo "Usage: bash scripts/relay_colab.sh MAIN PEER RELEASE DATASET RUN LAST [MAIN_LANES] [PEER_LANES]" >&2
    exit 2
}
[[ $# -ge 6 && $# -le 8 ]] || usage
main=$1; peer=$2; release=$3; data=$4; run=$5; last=$6
main_lanes=${7:-1}; peer_lanes=${8:-1}
for name in "$main" "$peer" "$release" "$data"; do
    [[ "$name" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}$ ]] || usage
done
[[ $main != "$peer" && $run =~ ^[a-zA-Z0-9-]{1,64}$ && $last =~ ^[1-9][0-9]{0,6}$ ]] || usage
[[ $main_lanes =~ ^[1-8]$ && $peer_lanes =~ ^[1-8]$ ]] || usage
profile=${DOPGEO_PROFILE:-v1}
case $profile in v1|dense|motion|carrier-path|clock30) ;; *) usage ;; esac
expected=
if [[ -n ${DOPGEO_EXPECT_INPUTS:-} ]]; then
    [[ $DOPGEO_EXPECT_INPUTS =~ ^[a-f0-9]{64}$ ]] || usage
    expected="--expected-inputs $DOPGEO_EXPECT_INPUTS"
fi
key=${DOPGEO_COLAB_KEY:-$HOME/.ssh/colab_ed25519}
[[ -f $key ]] || { echo "Missing SSH key. Set DOPGEO_COLAB_KEY." >&2; exit 2; }
bridge=$(mktemp -d)
trap 'rm -f "$bridge/reply"; rmdir "$bridge"' EXIT
mkfifo "$bridge/reply"
prefix="set -e; cd /content/$release; umask 077; export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg;"
worker="exec python -u -m scripts.rank_worker /content/$data --profile $profile --run $run --lanes $peer_lanes 2>/content/peer-$run.log"
controller="exec python -u -m scripts.dispatch_colab $data /content/out-$run $main $peer \
--release $release --profile $profile $expected --run $run --last $last --local-node $main --stdio-node $peer \
--lanes $main_lanes --node-lanes $peer=$peer_lanes --require-gpu \
--monitor /content/monitor --timeout 180 --order duration 2>/content/batch-$run.log"
echo "Controller on $main. Progress in /content/batch-$run.log" >&2
# The coordinator can finish after a peer disconnect. Preserve its exit status.
set +e
colab ssh -s "$peer" -i "$key" -- "$prefix $worker" <"$bridge/reply" |
    colab ssh -s "$main" -i "$key" -- "$prefix $controller" >"$bridge/reply"
rc=("${PIPESTATUS[@]}")
set -e
if (( rc[0] != 0 )); then
    echo "Peer exited with status ${rc[0]}. Check the coordinator's retry count." >&2
fi
if (( rc[1] == 0 )); then
    echo "Verified results on $main in /content/out-$run" >&2
else
    echo "Coordinator stopped. Keep its output and repeat the same command to resume." >&2
fi
exit "${rc[1]}"
