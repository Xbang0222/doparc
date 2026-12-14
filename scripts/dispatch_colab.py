"""A bounded, pull-based batch coordinator for Colab. No NumPy, media or trajectory processing here.

Each process owns its CUDA context. Keep one more request than the number
of processes in flight so loading the next pair overlaps with ranking. The coordinator reads only job
identities, timings and result envelopes. No inbound network listener.
"""

from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import json
import os
import re
import selectors
import signal
import subprocess
import sys
import time
from collections import deque
from contextlib import ExitStack, contextmanager, redirect_stdout
from pathlib import Path

if __package__:
    from .monitor_transport import NAME
else:  # Also support direct execution on hosts that only copy these small scripts.
    from monitor_transport import NAME

HEX = re.compile("[a-f0-9]{64}")
LIMIT = 2 << 20


def canonical(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def signature(row):
    pred = row["prediction"]
    obj = dict(pred, stats={k: v for k, v in pred["stats"].items() if k not in ("coarse_s", "seconds", "timings")})
    raw = json.dumps(obj, allow_nan=False, sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()


def atomic(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as fp:
        fp.write(payload)
        fp.flush()
        os.fsync(fp.fileno())
    tmp.replace(path)


class Queue:
    """One live lease per key. Retire lost leases before returning their keys to the queue."""

    def __init__(self, keys):
        self.todo = deque(keys)
        if not self.todo or len(set(self.todo)) != len(self.todo):
            raise ValueError("任务队列为空或重复")
        self.total = len(self.todo)
        self.active = {}
        self.done = {}
        self.issued = 0
        self.retries = 0

    def longest_first(self, seconds):
        """Sort unissued tasks stably. A restart never disturbs completed IDs."""
        if not isinstance(seconds, list) or not all(type(s) is int and 1 <= s <= 86400 for s in seconds):
            raise ValueError("录音工作量无效")
        if any(i > len(seconds) for _, i in self.todo) or self.active:
            raise ValueError("录音工作量不完整或已有运行中的任务")
        self.todo = deque(sorted(self.todo, key=lambda item: -seconds[item[1] - 1]))

    def claim(self, node):
        mode, i = self.todo.popleft()
        self.issued += 1
        lease = self.issued
        self.active[lease] = (node, mode, i)
        return dict(type="run", lease=lease, mode=mode, pair=i)

    def release(self, node):
        lost = [k for k, v in self.active.items() if v[0] == node]
        for k in reversed(lost):
            self.todo.appendleft(self.active.pop(k)[1:])
        self.retries += len(lost)

    def finish(self, node, lease, mode, i, digest):
        if self.active.get(lease) != (node, mode, i) or (mode, i) in self.done:
            raise ValueError("结果已经过期或不属于该实例")
        del self.active[lease]
        self.done[mode, i] = digest


def verify_row(req, frame, profile):
    row = frame["row"]
    if (
        frame["lease"] != req["lease"]
        or req["pair"] != row["pair"]
        or req["mode"] != row["mode"]
        or row["profile"] != profile
        or row["prediction"]["status"] not in ("candidate", "inconclusive")
        or signature(row) != frame["signature"]
    ):
        raise ValueError("检索结果与预定任务或校验摘要不符")


def service_time(intervals, lanes):
    """Mean seconds per completion over the latest complete groups of lane returns."""
    count = len(intervals) // lanes * lanes
    if not count:
        return None
    return sum(list(intervals)[-count:]) / count


class Node:
    def __init__(self, name, args):
        self.name = name
        self.leases = deque()
        self.ok = False
        self.closed = False
        self.proc = None
        self.reader = self.writer = None
        self.buffer = bytearray()
        self.last = time.monotonic()
        self.cost = None
        self.completed = 0
        self.startup = None
        self.device = None
        self.prev = None
        self.error = None
        self.stopping = False
        self.args = args
        self.lanes = getattr(args, "node_lanes", {}).get(name, getattr(args, "lanes", 1))
        self.intervals = deque(maxlen=3 * self.lanes)

    def start(self, selector):
        a = self.args
        # A worker on another machine may be connected by a pair of existing,
        # authenticated SSH streams. No credentials travel to the coordinator.
        if self.name == a.stdio_node:
            self.reader, self.writer = a.peer_streams
            selector.register(self.reader, selectors.EVENT_READ, self)
            return
        command = (
            f"set -e; cd /content/{a.release}; export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 "
            f"OMP_NUM_THREADS=1; exec python -u -m scripts.rank_worker /content/{a.dataset} "
            f"--profile {a.profile} --run {a.run} --lanes {self.lanes} 2>/content/dispatch.log"
        )
        cmd = (
            ["bash", "-c", command]
            if self.name == a.local_node
            else ["colab", "ssh", "-s", self.name, "-i", str(a.key), "--", command]
        )
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            bufsize=0,
        )
        self.reader, self.writer = self.proc.stdout, self.proc.stdin
        selector.register(self.reader, selectors.EVENT_READ, self)

    def post(self, request):
        raw = canonical(request) + b"\n"
        if self.writer.write(raw) != len(raw):
            raise BrokenPipeError("发送任务失败")
        self.writer.flush()

    def read(self):
        data = os.read(self.reader.fileno(), 65536)
        if not data:
            raise EOFError()
        self.buffer.extend(data)
        if len(self.buffer) > LIMIT:
            raise ValueError("远端返回帧超出限制")
        while b"\n" in self.buffer:
            raw, _, self.buffer = self.buffer.partition(b"\n")
            if raw.startswith(b"DGR1 "):
                self.last = time.monotonic()
                yield json.loads(raw[5:])

    def close(self, selector):
        if self.reader is None or self.closed:
            return
        self.closed = True
        selector.unregister(self.reader)
        if self.proc is None:
            # The transport owns these streams. Never close a caller's stdio.
            if not self.stopping:
                try:
                    self.post({"type": "stop"})
                except OSError:
                    pass
            return
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=1.5 if self.stopping else 0.1)
        except subprocess.TimeoutExpired:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(self.proc.pid, sig)
                    self.proc.wait(timeout=1)
                    break
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    pass
        self.proc.stdout.close()


def dashboard(path, info):
    if path is not None:
        encoded = base64.b64encode(canonical(info))
        atomic(path / "batch.js", b'batchSnapshot("' + encoded + b'");\n')


@contextmanager
def dispatch_lock(path):
    # Never unlink the lock inode while a second process can have it open.
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@contextmanager
def channels(monitor, names, *, timeout=8.0):
    """Move collectors to read-only snapshots before using the single SSH slot."""
    with ExitStack() as stack:
        if monitor:
            folders = [monitor / n for n in sorted(set(names))]
            for folder in folders:
                folder.mkdir(exist_ok=True, parents=True)
                stack.enter_context(dispatch_lock(folder / ".dispatch.lock"))
                flag = folder / "dispatch"
                flag.touch()
                stack.callback(flag.unlink, missing_ok=True)
            deadline = time.monotonic() + timeout
            for folder in folders:
                while True:
                    try:
                        stack.enter_context(dispatch_lock(folder / ".channel"))
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError("等待监控释放远程通道超时") from None
                        time.sleep(0.1)
                    else:
                        break
        yield


class Batch:
    def __init__(self, args):
        self.args = args
        self.started = time.monotonic()
        self.directory = args.out
        self.directory.mkdir(exist_ok=True, parents=True)
        self.profile = args.profile
        self.spec = dict(
            protocol="dopgeo.worker/1",
            dataset=args.dataset,
            profile=args.profile,
            first=args.first,
            last=args.last,
            run=args.run,
            modes=args.modes,
        )
        self.queue = Queue([(mode, i) for i in range(args.first, args.last + 1) for mode in args.modes])
        self.nodes = [Node(n, args) for n in args.nodes]
        self.events = []
        self.selector = selectors.DefaultSelector()
        self.meta = None
        self.reused = 0
        self.previous = 0.0
        self.weighted = False

    def path(self, mode, i):
        return self.directory / mode / f"{i:02}.json"

    def check_inputs(self, digest):
        expected = getattr(self.args, "expected_inputs", None)
        if expected and expected != digest:
            raise ValueError("该批数据与指定的输入摘要不符")

    def setup(self):
        meta = self.directory / "batch.json"
        if not meta.exists():
            if any(self.directory.glob("*/*.json")):
                raise ValueError("存在没有批次清单的历史预测")
            return
        self.meta = json.loads(meta.read_bytes())
        self.check_inputs(self.meta["inputs"])
        if self.meta["spec"] != self.spec:
            raise ValueError("断点设置不相同")
        pending = deque()
        while self.queue.todo:
            mode, i = self.queue.todo.popleft()
            path = self.path(mode, i)
            stamp = path.with_suffix(".sha256")
            if not path.exists() or not stamp.exists():
                pending.append((mode, i))
                continue
            raw = path.read_bytes()
            row = json.loads(raw)
            if (
                hashlib.sha256(raw).hexdigest() != stamp.read_text()
                or row["pair"] != i
                or row["mode"] != mode
                or row["profile"] != self.profile
            ):
                raise ValueError("断点损坏，拒绝合并")
            if row["prediction"]["status"] not in ("candidate", "inconclusive"):
                raise ValueError("断点未包含有效检索结论")
            self.queue.done[mode, i] = signature(row)
            self.reused += 1
        self.queue.todo = pending

    def ready(self, node, frame):
        if (
            frame["protocol"] != self.spec["protocol"]
            or frame["count"] < self.args.last
            or not all(HEX.fullmatch(frame[k]) for k in ("inputs", "code"))
            or node.ok
        ):
            raise ValueError("无效的远程检索进程")
        self.check_inputs(frame["inputs"])
        identity = dict(spec=self.spec, inputs=frame["inputs"], code=frame["code"])
        if self.meta is None:
            self.meta = identity
            atomic(self.directory / "batch.json", canonical(identity))
        if self.meta != identity:
            raise ValueError("服务器输入或程序版本不一致")
        if frame.get("lanes", 1) != node.lanes:
            raise ValueError("工作进程数与计划不一致")
        if self.args.require_gpu and not str(frame["device"]).lower().startswith("nvidia"):
            raise ValueError("本次性能测量要求 GPU 节点")
        if not self.weighted and getattr(self.args, "order", "input") == "duration":
            self.queue.longest_first(frame["seconds"])
            self.weighted = True
        node.ok = True
        node.startup = frame["startup_s"]
        node.device = frame["device"]
        node.prev = time.monotonic()
        print(f"STEP {node.name} 就绪 · {node.device}", flush=True)

    def result(self, node, frame):
        if not node.leases:
            raise ValueError("未分配的结果")
        req = next((r for r in node.leases if r["lease"] == frame["lease"]), None)
        if req is None:
            raise ValueError("返回了已失效的任务凭据")
        verify_row(req, frame, self.profile)
        row = frame["row"]
        mode, i = row["mode"], row["pair"]
        path = self.path(mode, i)
        payload = canonical(row)
        atomic(path, payload)
        atomic(path.with_suffix(".sha256"), hashlib.sha256(payload).hexdigest().encode())
        self.queue.finish(node.name, req["lease"], mode, i, frame["signature"])
        node.leases.remove(req)
        now = time.monotonic()
        elapsed = max(0.001, now - node.prev)
        # A cold start is paid by all lanes at once. Average complete groups of
        # returns so a burst of near-simultaneous results cannot inflate the ETA.
        node.intervals.append(elapsed)
        node.cost = service_time(node.intervals, node.lanes)
        node.prev = now
        node.completed += 1
        self.events.append(
            dict(
                worker=node.name,
                mode=mode,
                pair=i,
                digest=frame["signature"],
                seconds=elapsed,
                at=now - self.started,
                recovered=frame["recovered"],
            )
        )
        print(f"STEP {node.name} · {mode} {i} · 已合并 {len(self.queue.done)}/{self.queue.total}", flush=True)

    def report(self, state):
        now = time.monotonic()
        if now - self.previous < 0.5 and state == "running":
            return
        self.previous = now
        nodes = {
            n.name: dict(
                complete=n.completed,
                pending=len(n.leases),
                device=n.device,
                lanes=n.lanes,
                startup_s=n.startup,
                seconds_per_job=n.cost,
                offline=n.error is not None,
                current=(str(n.leases[0]["pair"]) + " · " + n.leases[0]["mode"]) if n.leases else "",
            )
            for n in self.nodes
        }
        speed = sum(1 / n.cost for n in self.nodes if not n.closed and n.cost and n.completed >= 2)
        waiting = self.queue.total - len(self.queue.done)
        info = dict(
            schema="dopgeo.batch/1",
            dataset=self.args.dataset,
            run=self.args.run,
            state=state,
            timestamp=time.time(),
            total=self.queue.total,
            done=len(self.queue.done),
            reused=self.reused,
            elapsed_s=now - self.started,
            retries=self.queue.retries,
            order=getattr(self.args, "order", "input"),
            remaining_s=round(waiting / speed) if speed and state == "running" else None,
            nodes=nodes,
        )
        dashboard(self.args.monitor, info)
        if state != "running":
            info.update(events=self.events)
            atomic(self.directory / ("timing.json" if state == "complete" else "interrupted.json"), canonical(info))
        return info

    def lose(self, node, cause):
        node.error = type(cause).__name__
        self.queue.release(node.name)
        node.leases.clear()
        node.close(self.selector)
        print(f"STEP {node.name} 连接已断，未完成任务交回队列 · {node.error}", flush=True)

    def fill(self):
        # Balance projected completion time using service time observed on each worker.
        # Only one extra request per runtime, including when several processes share a GPU.
        while self.queue.todo:
            active = [n for n in self.nodes if n.ok and not n.closed]
            if not active:
                break

            def finish(n):
                return (len(n.leases) + 1) * (n.cost or 1.0) - min(n.cost or 1.0, time.monotonic() - n.prev)

            eligible = [n for n in active if len(n.leases) < n.lanes + 1]
            if not eligible:
                break
            best = min(eligible, key=finish)
            if (
                len(self.queue.todo) <= sum(n.lanes for n in active)
                and all(n.cost for n in active)
                and finish(best) > 1.1 * min(map(finish, active))
            ):
                # A busy fast worker can finish the tail before a free but slow
                # one. Only defer if all rates have been measured in this run.
                break
            req = self.queue.claim(best.name)
            try:
                best.post(req)
                best.leases.append(req)
            except OSError as exc:
                self.lose(best, exc)

    def seal(self):
        if len(self.queue.done) != self.queue.total or self.queue.active or self.queue.todo:
            raise ValueError("批次尚有未完成任务")
        entries = {f"{k}/{i:02}.json": v for (k, i), v in self.queue.done.items()}
        path = self.directory / "signatures.json"
        payload = canonical(entries)
        if path.exists() and path.read_bytes() != payload:
            raise ValueError("断点与已封存结果不一致")
        atomic(path, payload)

    def run(self, *, reserved=False):
        with ExitStack() as locks:
            locks.callback(self.selector.close)
            locks.enter_context(dispatch_lock(self.directory / ".lock"))
            self.setup()
            if not self.queue.todo:
                self.seal()
                if not (self.directory / "timing.json").exists():
                    self.report("complete")
                print("STEP 全部结果已核对，无需重算")
                return
            if not reserved:
                locks.enter_context(channels(self.args.monitor, self.args.nodes))
            try:
                for n in self.nodes:
                    n.start(self.selector)
                self.report("running")
                while len(self.queue.done) < self.queue.total:
                    if all(n.closed for n in self.nodes):
                        raise ConnectionError("没有在线检索进程，保留已完成的断点")
                    for key, _ in self.selector.select(timeout=0.5):
                        node = key.data
                        try:
                            for frame in node.read():
                                if frame["type"] == "ready":
                                    self.ready(node, frame)
                                elif frame["type"] == "result":
                                    self.result(node, frame)
                                    # Optional recovery drill, closing only this client's transport.
                                    if (
                                        self.args.drop_after
                                        and len(self.events) == self.args.drop_after
                                        and len(self.nodes) > 1
                                        and node.leases
                                    ):
                                        self.lose(node, ConnectionAbortedError())
                                        break
                                else:
                                    raise ValueError("未知协议消息")
                        except (OSError, EOFError) as exc:
                            self.lose(node, exc)
                    for node in self.nodes:
                        if not node.closed and time.monotonic() - node.last > self.args.timeout:
                            self.lose(node, TimeoutError())
                    self.fill()
                    self.report("running")
                self.seal()
                self.report("complete")
            except BaseException:
                self.report("interrupted")
                raise
            finally:
                for n in self.nodes:
                    if n.ok and not n.closed:
                        try:
                            n.post({"type": "stop"})
                            n.stopping = True
                        except OSError:
                            pass
                for n in self.nodes:
                    n.close(self.selector)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset")
    p.add_argument("out", type=Path)
    p.add_argument("nodes", nargs="+")
    p.add_argument("--release", required=True)
    p.add_argument("--expected-inputs", help="复用已分发输入时指定 batch.json 的 inputs 摘要")
    p.add_argument("--order", choices=("input", "duration"), default="input", help="保留输入顺序，或优先分配长录音")
    p.add_argument("--run", required=True)
    p.add_argument("--first", type=int, default=1)
    p.add_argument("--last", type=int, required=True)
    p.add_argument("--profile", choices=("v1", "dense", "motion", "carrier-path", "clock30"), default="v1")
    p.add_argument("--modes", choices=("utc", "control"), default=["utc", "control"], nargs="+")
    p.add_argument("--monitor", type=Path)
    p.add_argument("--lanes", type=int, choices=range(1, 9), default=1, help="每台 GPU 的独立检索进程数")
    p.add_argument("--node-lanes", action="append", default=[], metavar="NAME=N", help="覆盖指定机器的并发度")
    p.add_argument("--local-node", help="在当前 Colab 计算节点运行此工作进程，调度也留在该节点")
    p.add_argument("--stdio-node", help="通过已接好的标准输入输出连接另一台工作机")
    p.add_argument("--key", type=Path, default=Path.home() / ".ssh/colab_ed25519")
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--require-gpu", action="store_true", help="拒绝非 NVIDIA GPU 工作进程")
    p.add_argument("--drop-after", type=int, help="仅演练，主动断开一条本地通道，保留 GPU 实例")
    a = p.parse_args(argv)
    if a.expected_inputs is not None and not HEX.fullmatch(a.expected_inputs):
        p.error("输入摘要须为小写 SHA-256")
    if not all(NAME.fullmatch(x) for x in [a.release, a.dataset, *a.nodes]) or not re.fullmatch(
        "[a-zA-Z0-9-]{1,64}", a.run
    ):
        p.error("标识符无效")
    if not 1 <= a.first <= a.last or len(set(a.modes)) != len(a.modes) or len(set(a.nodes)) != len(a.nodes):
        p.error("任务范围无效、节点或时钟重复")
    special = [n for n in (a.local_node, a.stdio_node) if n is not None]
    if len(special) != len(set(special)) or not set(special).issubset(a.nodes):
        p.error("本机进程和标准流进程须为列表中的不同节点")
    if not 5 <= a.timeout <= 3600 or (set(a.nodes).difference(special) and not a.key.is_file()):
        p.error("直连 Colab 节点需要可用的密钥文件，超时须为 5 至 3600 秒")
    by_name = {}
    for entry in a.node_lanes:
        name, _, count = entry.partition("=")
        if name not in a.nodes or name in by_name or not re.fullmatch("[1-8]", count):
            p.error("每台机器至多指定一次并发度，范围 1–8")
        by_name[name] = int(count)
    a.node_lanes = by_name
    return a


if __name__ == "__main__":
    os.umask(0o077)
    args = parse()
    if args.stdio_node:
        args.peer_streams = (sys.stdin.buffer, sys.stdout.buffer)
        with redirect_stdout(sys.stderr):
            Batch(args).run()
    else:
        Batch(args).run()
