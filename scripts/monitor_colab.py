"""在 Colab 上取样并写原子快照。仅记录硬件统计、任务别名和计数，无命令行或音频内容。"""

import argparse
import fcntl
import json
import os
import re
import subprocess
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import psutil


def device():
    fields = "name,utilization.gpu,memory.used,memory.total,power.draw"
    try:
        line = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits", "-i", "0"],
            text=True, timeout=3,
        )
        name, gpu, used, total, power = line.strip().split(", ")
        return name, int(gpu), int(used), int(total), power
    except (OSError, subprocess.SubprocessError, ValueError):
        return "N/A", None, 0, 0, "N/A"


def archive_progress(data,tail):
    """上游同时下载数个卷。每卷只取最大完成数，重试不得反复相加。"""
    item = r"(?:外部录音|澳洲录音) · FSD50K\.(eval|dev)_audio\.(z0[1-5]|zip) · (\d+)/(\d+) 分片"
    latest = re.match(item, tail)
    if latest:
        part = latest[1]
    else:
        done = re.match(r"已核对 FSD50K\.(eval|dev)_audio\.(?:z0[1-5]|zip)\b",tail)
        if not done:
            return None
        part=done[1]
    expected=6 if part=="dev" else 2
    volumes={}
    for batch,volume,current,total in re.findall(r"STEP "+item,data):
        if batch!=part:
            continue
        value,limit=int(current),int(total)
        previous=volumes.get(volume,(0,limit))
        if not 0<=value<=limit or previous[1]!=limit:
            return None
        volumes[volume]=(max(value,previous[0]),limit)
    keys={"zip"}|{f"z0{i}" for i in range(1,expected)}
    if set(volumes)!=keys:
        return None
    count=sum(row[0] for row in volumes.values())
    size=sum(row[1] for row in volumes.values())
    return f"STEP FSD50K 汇总 · {expected} 卷 · {count}/{size} 分片"


def batch_progress(data, tail):
    """并行任务的组号为任务标识。只用不同的完成记录或全局计数表示总进度。"""
    field=r"近飞 · (\d+)/(\d+) 站 · (utc|control) · (\d+) 次"
    latest=re.match(field,tail)
    if latest:
        total=int(latest[2])
        steps=re.findall(r"^STEP "+field,data,re.M)
        if total<1 or any(int(n)!=total or not 1<=int(i)<=total for i,n,_,_ in steps):
            return None
        seen={(int(i),mode) for i,_,mode,_ in steps}
        searches=max((int(k) for *_,k in steps),default=0)
        return f"STEP 近飞批次 · {len(seen)}/{2*total} · 已检索 {searches} 次"
    if tail.startswith(("模拟直播 · 第 ", "时钟复核 · ")):
        all_counts=re.findall(r"^STEP 时钟复核 · (\d+)/(\d+) 个试验完成",data,re.M)
        if all_counts:
            total=int(all_counts[-1][1])
            if total>0 and all(int(n)==total and int(k)<=total for k,n in all_counts):
                done=max(int(k) for k,_ in all_counts)
                label=f"STEP 直播批次 · {done}/{total}"
                if tail.startswith("模拟直播"):
                    label+=" · "+tail.split("\n",1)[0][7:72]
                return label
    return None


def progress(path):
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 64 * 1024))
        data = stream.read().decode(errors="replace")
    # Several workers may write the same log. Retain a failure warning while
    # showing the progress of a surviving worker. Never display raw exceptions.
    head, sep, tail = data.rpartition("STEP ")
    failure = r"Traceback \(|No module named|\bERROR:|^error:"
    if re.search(failure, tail, re.M):
        return "异常，查看日志"
    if sep and re.search(failure, head, re.M):
        return "部分任务异常 · " + tail.split("\n", 1)[0][:85]
    # 忽略自动修复器的 "Found 2 errors (2 fixed, 0 remaining)"。取最近一次测试摘要。
    result=re.findall(r"^\s*(?:=+\s*)?(\d+ (?:failed|passed|skipped|deselected|errors?)\b.*)$",tail,re.M)
    if result:
        return ", ".join(re.findall(r"\d+ (?:failed|passed|skipped|deselected|errors?)\b",result[-1]))
    grouped=archive_progress(data,tail) if "FSD50K." in tail else batch_progress(data,tail)
    if grouped:
        return grouped
    n = sum(len(m) for m in re.findall(r"^[.EFxXs]+(?=\s|$)", tail, re.M))
    if n:
        return f"已返回 {n} 项"
    return "STEP " + tail.split("\n", 1)[0][:90] if sep else "等待输出"


def live_logs(paths, proc=Path("/proc")):
    """Find logs held open for writing, including shell redirects for quiet phases.

    Observe only the allow-listed paths. Neither command lines nor fd details
    leave the VM. Unknown ownership is not a reason to claim a job is running.
    """
    expected = {str(p.resolve()): p for p in paths}
    found = set()
    if not proc.is_dir() or not expected:
        return found
    for pid in proc.iterdir():
        if not pid.name.isdecimal():
            continue
        try:
            for entry in (pid/"fd").iterdir():
                try:
                    path = expected.get(os.readlink(entry))
                    if path is None or path in found:
                        continue
                    info = (pid/"fdinfo"/entry.name).read_text()
                    flags = re.search(r"^flags:\s+([0-7]+)", info, re.M)
                    if flags and int(flags[1], 8) & os.O_ACCMODE in (os.O_WRONLY, os.O_RDWR):
                        found.add(path)
                except OSError:
                    continue  # writer closed or a process exited during sampling
        except OSError:
            continue
    return found


class JobTracker:
    """Archive unchanged output once, even when other experiments keep running."""

    def __init__(self, paths):
        self.paths = tuple(paths)
        self.cache = {}

    def collect(self):
        active = live_logs(self.paths)
        jobs, history = {}, {}
        stamps = []
        for path in self.paths:
            try:
                st = path.stat()
            except FileNotFoundError:
                continue
            stamps.append((st.st_mtime_ns, st.st_ino, st.st_size, path))
        for changed, inode, size, path in sorted(stamps,reverse=True):
            tag = (changed, inode, size)
            if self.cache.get(path, (None,))[0] != tag:
                try:
                    self.cache[path] = (tag, progress(path))
                except FileNotFoundError:
                    continue
            bucket = jobs if path in active else history
            bucket[path.stem] = self.cache[path][1]
        return jobs, history


def network():
    links = [c for name, c in psutil.net_io_counters(pernic=True).items() if name != "lo"]
    return time.monotonic(), sum(c.bytes_recv for c in links), sum(c.bytes_sent for c in links)


def rates(before, after):
    elapsed = after[0] - before[0]
    return {
        key: round(max(0, new - old) * 8e-6 / elapsed, 3) if elapsed > 0 else None
        for key, old, new in zip(("down", "up"), before[1:], after[1:], strict=True)
    }


def benchmark(path):
    if not path or not path.is_file():
        return {}
    values = {"down": [], "up": []}
    expected = {"down": "50000000", "up": "20000000"}
    for line in path.read_text().splitlines():
        parts = line.split()
        if (len(parts) == 5 and parts[0] in values and parts[1] == "200" and parts[3] == expected[parts[0]]
                and len(parts[-1]) < 15 and parts[-1].isascii() and parts[-1].isdigit()
                and 0 < int(parts[-1]) < 10**13):
            values[parts[0]].append(int(parts[-1]) * 8e-6)
    return {k: round(median(v), 1) for k, v in values.items() if v}


def snapshot(path, content):
    temp = path.with_suffix(".tmp")
    temp.write_text(content)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="*", type=Path)
    parser.add_argument("--out", type=Path, default=Path("telemetry"))
    parser.add_argument("--interval", type=float, default=2)
    parser.add_argument("--speed", type=Path, help="可选的测速日志，仅读 HTTP 200 结果")
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    if not 0.2 <= args.interval <= 60:
        parser.error("采样间隔必须在 0.2 到 60 秒之间")
    lock = (out / "monitor.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("该目录已有采集器运行")
    samples = deque(maxlen=int(300 / args.interval) + 1)
    peak = 0
    last = out/"live.json"
    if last.exists():
        previous=json.loads(last.read_text())
        samples.extend(previous.get("samples",[])[-samples.maxlen:])
        peak=previous.get("peak",0)
    before = network()
    tracker = JobTracker(args.jobs)
    psutil.cpu_percent()
    while not (out / "stop").exists():
        time.sleep(args.interval)
        name, gpu, used, total, power = device()
        peak = max(used, peak)
        mem = psutil.virtual_memory()
        disk = psutil.disk_usage(out)
        after = network()
        row = dict(timestamp=time.time(), time=datetime.now(timezone.utc).strftime("%H:%M:%S"), device=name, gpu=gpu,
                   watt=float(power) if power.replace(".", "", 1).isdigit() else None,
                   disk=round(disk.used/2**30,1),disk_total=round(disk.total/2**30,1),
                   vram=used, capacity=total, cpu=psutil.cpu_percent(), cores=psutil.cpu_count(),
                   **rates(before, after), received=after[1], sent=after[2],
                   ram=round((mem.total - mem.available) / 2**30, 1), memory=round(mem.total / 2**30, 1))
        before = after
        jobs, history = tracker.collect()
        samples.append(row)
        with (out / "samples.jsonl").open("a") as stream:
            print(json.dumps(row), file=stream)
        payload = dict(version=2,samples=list(samples),jobs=jobs,history=history,peak=peak,speed=benchmark(args.speed),
                       timestamp=row["timestamp"])
        snapshot(out / "live.json",json.dumps(payload))
        lines = [f"  dopgeo    /    Colab   ·   {row['time']} UTC", "  " + "─" * 56,
                 f"  {name}    {gpu if gpu is not None else '—'} %    {power} W",
                 f"  显存  {used:,} / {total:,} MiB    峰值 {peak:,} MiB",
                 f"  CPU   {row['cpu']} %  ({row['cores']} 核)    内存 {row['ram']} / {row['memory']} GiB", ""]
        lines.append(f"  网络 ↓{row['down']} Mbps  ↑{row['up']} Mbps")
        for key in ("gpu", "cpu"):
            series = "".join(" ▁▂▃▄▅▆▇█"[round((x[key] or 0) * 8 / 100)] for x in list(samples)[-48:])
            lines.append(f"  {key.upper()} │{series:>48}│")
        lines += ["", *(f"  {key:14} {value}" for key, value in jobs.items())]
        snapshot(out / "live.txt", "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
