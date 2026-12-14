"""pytest 公共设置。

1. 默认禁止联网：没有标 @pytest.mark.network 的测试一旦尝试连外网就直接报错，
   保证测试离线、可重复（CI 上也不会因为网络抖动而失败）。
2. `search_globals`：search.py 用模块级字典 `_G` 保存全局状态（store、打分器……），
   用到它的测试结束后要恢复原状，避免测试之间互相污染。
3. 计算后端：普通测试默认用 CPU（`DOPGEO_BACKEND=cpu`），在有 GPU 的机器上结果也完全一样、可重复；
   想让全部测试走 GPU：`DOPGEO_BACKEND=gpu pytest`。标了 @pytest.mark.gpu 的测试没有 GPU 时自动跳过；
   在 GPU 服务器上验收时加 `DOPGEO_REQUIRE_GPU=1`，GPU 不可用就直接报错，不会悄悄跳过。
"""

from __future__ import annotations

import os
import socket

import pytest

os.environ["MPLBACKEND"] = "Agg"  # 隔离 Colab 宿主注入的 notebook 后端，测试始终离屏绘制
os.environ.setdefault("DOPGEO_BACKEND", "cpu")


def pytest_collection_modifyitems(config, items):
    gpu_items = [it for it in items if it.get_closest_marker("gpu")]
    if not gpu_items:
        return
    from dopgeo import backend

    p = backend.probe_gpu()
    if p.get("ok"):
        return
    if os.environ.get("DOPGEO_REQUIRE_GPU") == "1":
        raise pytest.UsageError(f"DOPGEO_REQUIRE_GPU=1，但没有可用 GPU：{p.get('reason')}")
    skip = pytest.mark.skip(reason=f"没有可用 GPU：{p.get('reason')}")
    for it in gpu_items:
        it.add_marker(skip)


@pytest.fixture(autouse=True)
def _block_network(request, monkeypatch):
    if request.node.get_closest_marker("network"):
        return

    def _refuse(*args, **kwargs):
        raise RuntimeError("测试默认禁止联网；确实需要联网的测试请加 @pytest.mark.network")

    real_connect = socket.socket.connect

    def _connect(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6):
            _refuse()
        return real_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", _connect)
    monkeypatch.setattr(socket, "getaddrinfo", _refuse)


@pytest.fixture
def search_globals():
    """返回 search._G，并在测试结束后恢复它原来的内容。"""
    from dopgeo.search import _G, _PLANS

    saved = dict(_G)
    yield _G
    _G.clear()
    _G.update(saved)
    _PLANS.clear()


@pytest.fixture(scope="session")
def validate_recording():
    """Check serialized reports from all adapters against the packaged contract."""
    from jsonschema import Draft202012Validator

    from dopgeo.api import recording_schema

    schema = recording_schema()
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema).validate
