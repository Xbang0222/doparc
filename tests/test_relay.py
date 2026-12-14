"""Exercise the two SSH data pipes using a fake client, including a disconnected peer."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from experiments.us50.cluster_input import prepare

RELAY = Path(__file__).resolve().parents[1] / "scripts" / "relay_colab.sh"


@pytest.mark.skipif(not shutil.which("bash") or os.name != "posix", reason="SSH relay needs a POSIX shell")
@pytest.mark.parametrize(("controller", "peer"), [(0, 0), (0, 23), (9, 0)])
def test_pipes_and_authoritative_controller_status(tmp_path, controller, peer):
    key = tmp_path / "placeholder file"
    key.touch()
    client = tmp_path / "colab"
    client.write_text(
        """#!/usr/bin/env bash
set -eu
[[ $1 = ssh && $2 = -s && $4 = -i && $5 = "$DOPGEO_COLAB_KEY" && $6 = -- ]]
if [[ $3 = slow ]]; then
    [[ $7 = *"scripts.rank_worker /content/inputs"*"--lanes 3"* ]]
    echo ready
    read -r reply
    [[ $reply = stop ]]
    exit "$PEER_EXIT"
fi
[[ $3 = fast && $7 = *"scripts.dispatch_colab inputs /content/out-test"*"--node-lanes slow=3"* ]]
read -r ready
[[ $ready = ready ]]
echo stop
exit "$CONTROLLER_EXIT"
"""
    )
    client.chmod(0o700)
    env = dict(
        os.environ,
        PATH=f"{tmp_path}:{os.environ['PATH']}",
        TMPDIR=str(tmp_path),
        DOPGEO_COLAB_KEY=str(key),
        PEER_EXIT=str(peer),
        CONTROLLER_EXIT=str(controller),
    )
    args = ["bash", str(RELAY), "fast", "slow", "app", "inputs", "test", "20", "5", "3"]

    def run(command):
        return subprocess.run(command, env=env, capture_output=True, text=True, timeout=8)

    result = run(args)
    assert result.returncode == controller, result.stderr
    assert ("Verified results" in result.stderr) == (controller == 0)
    assert ("Peer exited" in result.stderr) == (peer != 0)
    assert run([*args[:-1], "9"]).returncode == 2
    assert run([*args[:4], "name;bad", *args[5:]]).returncode == 2
    assert run([*args[:3], "fast", *args[4:]]).returncode == 2
    assert set(tmp_path.iterdir()) == {client, key}


def test_replay_adapter_strips_labels_and_publishes_only_complete_inputs(tmp_path):
    source = tmp_path / "raw"
    source.mkdir()
    destination = tmp_path / "replay"
    queries = []
    x = np.zeros(80001, dtype=np.float32)
    for i in range(40):
        name = f"event_{i + 1:02}"
        np.savez(source / (name + ".npz"), x=x, sr=8000)
        queries.append(dict(name=name, epoch=i * 200, withheld="hidden"))
    pairs = [queries[i : i + 2] for i in range(0, 40, 2)]
    (source / "queries.json").write_text(json.dumps(pairs))
    np.savez(source / "event_02.npz", x=x, sr=8000, withheld=1)
    with pytest.raises(ValueError, match="额外信息"):
        prepare(source, destination)
    assert not destination.exists()
    np.savez(source / "event_02.npz", x=x, sr=8000)
    prepare(source, destination)
    restored = json.loads((destination / "queries.json").read_bytes())
    assert len(restored) == 20
    assert len(list(destination.glob("*.npz"))) == 40
    assert restored[0][1] == {"name": "event_02", "epoch": 200, "duration_s": len(x) / 8000}
    with pytest.raises(FileExistsError):
        prepare(source, destination)
