"""计算后端：CPU（NumPy）还是 GPU（CuPy）。

为什么要单独一个模块：
  - **没装 cupy 也要能用**：这里不在模块顶层 import cupy，`import dopgeo` 和所有 CPU 代码完全不受影响。
  - 在一次性子进程检查 CuPy 和设备，避免在决定后端之前就让当前进程初始化 CUDA。
    几何工作进程用 spawn 独立启动，显式绑定 CPU。
  - 记录"实际用了哪个后端、为什么"，写进日志和 summary.json，方便复现实验。

配置：`[search] backend = "auto" | "cpu" | "gpu"`
  - "cpu"  ：只用 NumPy。
  - "gpu"  ：必须用 GPU；没装 cupy 或没有可用显卡就报错（不悄悄退回，免得以为在用 GPU）。
  - "auto" ：有可用 GPU 就用，否则退回 CPU（日志里写明原因）。
环境变量 `DOPGEO_BACKEND` 可以覆盖配置（方便同一份配置分别跑 CPU / GPU 做对比）。
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass

CHOICES = ("auto", "cpu", "gpu")

# 子进程里运行的检测脚本：只报告设备信息，不做任何计算
_PROBE = r"""
import json
try:
    import cupy as cp
    n = cp.cuda.runtime.getDeviceCount()
    if n < 1:
        print(json.dumps({"ok": False, "reason": "cupy 找不到 CUDA 设备"}))
    else:
        p = cp.cuda.runtime.getDeviceProperties(0)
        free, total = cp.cuda.runtime.memGetInfo()
        name = p["name"].decode() if isinstance(p["name"], bytes) else str(p["name"])
        # 真跑一个小内核，确认驱动、编译器（NVRTC）都能用
        x = cp.arange(8, dtype=cp.float64)
        assert float((x * x).sum()) == 140.0
        print(json.dumps({"ok": True, "name": name, "mem_total": int(total), "mem_free": int(free),
                          "cupy": cp.__version__, "cuda_runtime": int(cp.cuda.runtime.runtimeGetVersion()),
                          "cuda_driver": int(cp.cuda.runtime.driverGetVersion()),
                          "cc": f"{p['major']}.{p['minor']}"}))
except Exception as e:  # noqa: BLE001
    print(json.dumps({"ok": False, "reason": f"{type(e).__name__}: {e}"}))
"""

_probe_cache: dict | None = None


def probe_gpu(timeout: float = 120.0) -> dict:
    """在一次性子进程里检测 GPU。返回 {"ok": bool, ...}。结果在本进程内缓存。

    设备初始化失败或超时也能向当前进程返回诊断结果。
    """
    global _probe_cache
    if _probe_cache is not None:
        return _probe_cache
    if importlib.util.find_spec("cupy") is None:
        _probe_cache = {"ok": False, "reason": "没有安装 cupy（pip install -e \".[gpu]\"）"}
        return _probe_cache
    try:
        r = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True, timeout=timeout)
        line = (r.stdout.strip().splitlines() or [""])[-1]
        _probe_cache = json.loads(line) if line.startswith("{") else {
            "ok": False, "reason": f"检测子进程异常退出（返回码 {r.returncode}）：{r.stderr.strip()[-300:]}"}
    except (subprocess.TimeoutExpired, OSError) as e:
        _probe_cache = {"ok": False, "reason": f"检测子进程失败：{type(e).__name__}: {e}"}
    return _probe_cache


@dataclass(frozen=True)
class Backend:
    """解析后的计算后端。"""
    name: str                 # 实际使用："cpu" 或 "gpu"
    requested: str            # 配置里写的："auto" / "cpu" / "gpu"
    reason: str               # 为什么是这个结果（写进日志）
    device: str | None = None
    mem_total: int | None = None
    info: dict | None = None  # 检测到的版本号等

    @property
    def is_gpu(self) -> bool:
        return self.name == "gpu"

    def to_dict(self) -> dict:
        return asdict(self)

    def describe(self) -> str:
        if self.is_gpu:
            gb = (self.mem_total or 0) / 2**30
            return f"GPU（{self.device}，显存 {gb:.0f} GB；配置 backend={self.requested!r}）"
        return f"CPU / NumPy（配置 backend={self.requested!r}；{self.reason}）"


CPU = Backend("cpu", "cpu", "配置指定 CPU")


def resolve(requested: str | None = "auto") -> Backend:
    """把配置值解析成实际后端。环境变量 DOPGEO_BACKEND 优先。"""
    env = os.environ.get("DOPGEO_BACKEND")
    req = (env or requested or "auto").strip().lower()
    src = "环境变量 DOPGEO_BACKEND" if env else "配置"
    if req not in CHOICES:
        raise ValueError(f"backend 只能是 {CHOICES} 之一，{src}里写的是 {req!r}")
    if req == "cpu":
        return Backend("cpu", req, f"{src}指定 CPU")
    p = probe_gpu()
    if p.get("ok"):
        return Backend("gpu", req, f"{src}={req}，检测到 GPU", device=p.get("name"), mem_total=p.get("mem_total"),
                       info={k: v for k, v in p.items() if k not in ("ok", "name", "mem_total")})
    if req == "gpu":
        raise RuntimeError(f"配置要求 backend=\"gpu\"，但 GPU 不可用：{p.get('reason')}")
    return Backend("cpu", req, f"没有可用 GPU，退回 CPU：{p.get('reason')}")


def batch_size(bytes_per_item: int, limit: int, *, available: int | None = None) -> int:
    """按显存余量选择批次上限。给 CUDA 上下文、常驻数据和并行作业留出空间。"""
    if bytes_per_item <= 0 or limit <= 0:
        raise ValueError("批次大小、单项字节数须为正")
    if available is None:
        import cupy as cp

        free, total = cp.cuda.runtime.memGetInfo()
        pool = cp.get_default_memory_pool()
        available = min(total, free + pool.free_bytes())
        if pool.get_limit():
            available = min(available, pool.get_limit() - pool.used_bytes())
    fraction = float(os.getenv("DOPGEO_GPU_MEMORY_FRACTION", "0.45"))
    if not 0 < fraction <= 0.9:
        raise ValueError("DOPGEO_GPU_MEMORY_FRACTION 须在 (0, 0.9] 内")
    budget = int(available * fraction)
    if budget < bytes_per_item:
        raise MemoryError(f"单项预计需要 {bytes_per_item:,} 字节，当前 GPU 批次预算仅 {budget:,} 字节")
    return min(limit, budget // bytes_per_item)
