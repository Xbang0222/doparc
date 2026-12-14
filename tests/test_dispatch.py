"""No credentials or remote connections required for coordinator invariants."""

import argparse
import hashlib
import importlib
import json

import pytest


@pytest.fixture()
def protocol():
    return importlib.import_module("scripts.dispatch_colab")


def test_expired_claim_cannot_win_a_retry(protocol):
    queue = protocol.Queue([("utc", 1), ("control", 1)])
    req = queue.claim("fast")
    other = queue.claim("slow")
    queue.release("fast")
    again = queue.claim("slow")
    assert queue.retries == 1 and again["lease"] != req["lease"]
    with pytest.raises(ValueError):
        queue.finish("fast", req["lease"], "utc", 1, "stale")
    queue.finish("slow", again["lease"], "utc", 1, "a")
    queue.finish("slow", other["lease"], "control", 1, "b")
    assert len(queue.done) == queue.total and not queue.todo and not queue.active
    with pytest.raises(ValueError):
        queue.finish("slow", other["lease"], "control", 1, "b")


def record():
    return dict(
        pair=1,
        mode="utc",
        profile="v1",
        prediction=dict(
            status="inconclusive",
            ranked=[],
            stats=dict(coarse_s=1.0, seconds=3.0, timings={"host_s": 1}, tracks=[10, 20]),
        ),
    )


def options(path):
    return argparse.Namespace(
        dataset="forest",
        run="replay",
        profile="v1",
        first=1,
        last=1,
        nodes=["one", "two"],
        modes=["utc"],
        out=path,
        monitor=None,
        require_gpu=True,
    )


def test_time_is_excluded_but_ranking_and_lease_are_bound(protocol):
    row = record()
    sign = protocol.signature(row)
    req = dict(lease=10, pair=1, mode="utc")
    frame = dict(lease=10, signature=sign, row=row)
    row["prediction"]["stats"]["seconds"] = 10.0
    protocol.verify_row(req, frame, "v1")
    for value in (
        dict(frame, lease=3),
        dict(frame, row=dict(row, profile="dense")),
        dict(frame, row=dict(row, pair=2)),
        dict(frame, row=dict(row, mode="control")),
    ):
        with pytest.raises(ValueError):
            protocol.verify_row(req, value, "v1")
    row["prediction"]["ranked"].append(dict(score=1.0))
    with pytest.raises(ValueError):
        protocol.verify_row(req, frame, "v1")


def test_complete_checkpoint_restores_lost_seal_and_preserves_timing(tmp_path, protocol):
    args = options(tmp_path)
    batch = protocol.Batch(args)
    info = dict(
        protocol=batch.spec["protocol"], inputs="1" * 64, code="2" * 64, count=1, startup_s=2, device="NVIDIA test"
    )
    batch.ready(batch.nodes[0], info)
    for field in ("inputs", "code", "device"):
        with pytest.raises(ValueError):
            batch.ready(batch.nodes[1], dict(info, **{field: "3" * 64}))
    path = batch.path("utc", 1)
    data = protocol.canonical(record())
    protocol.atomic(path, data)
    protocol.atomic(path.with_suffix(".sha256"), hashlib.sha256(data).hexdigest().encode())
    batch.selector.close()
    protocol.Batch(args).run()
    assert json.loads((tmp_path / "signatures.json").read_bytes()) == {"utc/01.json": protocol.signature(record())}
    timing = tmp_path / "timing.json"
    initial = timing.read_bytes()
    assert json.loads(initial)["reused"] == 1
    protocol.Batch(args).run()
    assert initial == timing.read_bytes()
    path.write_bytes(data + b" ")
    with pytest.raises(ValueError, match="断点损坏"):
        protocol.Batch(args).run()


def test_ssh_slot_is_exclusive_and_released_on_failure(tmp_path, protocol):
    flag = tmp_path / "host" / "dispatch"
    with pytest.raises(RuntimeError), protocol.channels(tmp_path, ["host"]):
        assert flag.exists()
        with pytest.raises(BlockingIOError), protocol.channels(tmp_path, ["host"]):
            pass
        assert flag.exists()
        raise RuntimeError
    assert not flag.exists()
    with protocol.dispatch_lock(flag.parent / ".channel"):
        with pytest.raises(TimeoutError), protocol.channels(tmp_path, ["host"], timeout=0):
            pass
    assert not flag.exists()


def test_parallel_eta_averages_whole_groups(protocol):
    assert protocol.service_time([28, 1, 1], 4) is None
    assert protocol.service_time([28, 1, 1, 2], 4) == 8
    assert protocol.service_time([28, 1, 1, 2, 28, 1, 1, 2], 4) == 8
    assert protocol.service_time([25, 1, 1, 1, 1], 4) == 1
    assert protocol.service_time([4, 2, 3], 1) == 3


def test_fractional_waveform_length():
    from scripts.rank_worker import valid_duration

    lengths = [n for n in range(257_000, 261_000) if (n / 8000) * 8000 != n]
    assert lengths
    for samples in (lengths[0], lengths[-1], 240_000):
        duration = samples / 8000
        assert valid_duration(samples, 8000, duration)
        for wrong in (duration + 1 / 8000, duration - 1 / 8000, duration + 0.1 / 8000, None, True, float("inf")):
            assert not valid_duration(samples, 8000, wrong)
        assert not valid_duration(samples, 0, duration)


def test_stream_peer_needs_no_colab_credentials_and_does_not_own_pipes(protocol, tmp_path):
    import os
    import selectors
    from contextlib import ExitStack

    argv = [
        "field",
        str(tmp_path),
        "master",
        "peer",
        "--release",
        "app",
        "--run",
        "test",
        "--last",
        "10",
        "--key",
        str(tmp_path / "missing-key"),
        "--local-node",
        "master",
    ]
    for flags in ([], ["--stdio-node", "master"], ["--stdio-node", "absent"]):
        with pytest.raises(SystemExit):
            protocol.parse([*argv, *flags])
    args = protocol.parse([*argv, "--stdio-node", "peer"])
    with ExitStack() as stack:
        mux = stack.enter_context(selectors.DefaultSelector())
        reader, remote_writer = os.pipe()
        remote_reader, writer = os.pipe()
        incoming = stack.enter_context(os.fdopen(reader, "rb"))
        outgoing = stack.enter_context(os.fdopen(writer, "wb"))
        peer_in = stack.enter_context(os.fdopen(remote_reader, "rb"))
        peer_out = stack.enter_context(os.fdopen(remote_writer, "wb"))
        args.peer_streams = incoming, outgoing
        node = protocol.Node("peer", args)
        node.start(mux)
        node.post({"type": "run", "lease": 1})
        assert json.loads(peer_in.readline()) == {"type": "run", "lease": 1}
        peer_out.write(b'DGR1 {"type":"rea')
        peer_out.flush()
        assert list(node.read()) == []
        peer_out.write(b'dy"}\n')
        peer_out.flush()
        assert list(node.read()) == [{"type": "ready"}]
        node.close(mux)
        node.close(mux)
        assert node.closed and not mux.get_map()
        assert json.loads(peer_in.readline()) == {"type": "stop"}
        assert not incoming.closed and not outgoing.closed


def test_duration_schedule_never_reorders_leases(protocol):
    q = protocol.Queue([("utc", 1), ("control", 1), ("utc", 2), ("control", 2), ("utc", 3)])
    for bad in ([], [1, 2], [1, 2, 0], [1, 2, True], [-1, 2, 3], [1.1, 2, 3]):
        with pytest.raises(ValueError):
            q.longest_first(bad)
    q.longest_first([34, 80, 80])
    assert list(q.todo) == [("utc", 2), ("control", 2), ("utc", 3), ("utc", 1), ("control", 1)]
    req = q.claim("fast")
    with pytest.raises(ValueError):
        q.longest_first([34, 80, 80])
    q.release("fast")
    assert q.claim("other")["pair"] == req["pair"]


def test_tail_can_wait_for_a_faster_worker(tmp_path, protocol, monkeypatch):
    args = options(tmp_path)
    args.last = 3
    batch = protocol.Batch(args)
    try:
        fast, slow = batch.nodes
        for node in batch.nodes:
            node.ok = True
            node.prev = protocol.time.monotonic()
            monkeypatch.setattr(node, "post", lambda req: None)
        fast.cost = 1.0
        slow.cost = 9.0
        batch.fill()
        assert len(fast.leases) == 2 and not slow.leases and len(batch.queue.todo) == 1
        fast.leases.popleft()
        batch.fill()
        assert len(fast.leases) == 2 and not batch.queue.todo
    finally:
        batch.selector.close()


def test_input_digest_is_pinned_for_new_and_completed_runs(tmp_path, protocol):
    args = options(tmp_path)
    args.expected_inputs = "a" * 64
    batch = protocol.Batch(args)
    try:
        fields = dict(
            protocol=batch.spec["protocol"], inputs="b" * 64, code="2" * 64, count=1, startup_s=2, device="NVIDIA test"
        )
        with pytest.raises(ValueError, match="指定的输入摘要"):
            batch.ready(batch.nodes[0], fields)
        assert not (tmp_path / "batch.json").exists()
        batch.ready(batch.nodes[0], dict(fields, inputs=args.expected_inputs))
        args.expected_inputs = "b" * 64
        with pytest.raises(ValueError, match="指定的输入摘要"):
            batch.setup()
    finally:
        batch.selector.close()
