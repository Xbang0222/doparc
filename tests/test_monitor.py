"""Check collector lifetimes and safe transfer without starting a Colab runtime."""

import base64
import importlib
import json

import pytest


@pytest.fixture()
def monitor():
    return tuple(importlib.import_module("scripts.monitor_"+x) for x in ("colab","registry","transport"))


def test_log_lifetime_is_based_on_writers_not_recent_output(tmp_path,monitor,monkeypatch):
    sampler,_,_=monitor
    log=tmp_path/"job.log"
    stale=tmp_path/"former.log"
    log.write_text("STEP 执行中")
    stale.write_text("STEP 到达终点")
    proc=tmp_path/"proc"
    for pid,path,flags in (("1",log,"0100001"),("2",stale,"0100000")):
        root=proc/pid
        (root/"fd").mkdir(parents=True)
        (root/"fdinfo").mkdir()
        (root/"fd/1").symlink_to(path)
        (root/"fdinfo/1").write_text(f"pos: 0\nflags: {flags}\n")
    live=sampler.live_logs
    monkeypatch.setattr(sampler,"live_logs",lambda files:live(files,proc))
    tracker=sampler.JobTracker([log,stale])
    assert tracker.collect()==({"job":"STEP 执行中"},{"former":"STEP 到达终点"})
    (proc/"1/fd/1").unlink()
    with monkeypatch.context() as m:
        m.setattr(sampler,"progress",lambda p:pytest.fail("closed log was opened again"))
        assert tracker.collect()[0]=={}
    (proc/"1/fd/1").symlink_to(log)
    log.write_text("STEP 从断点恢复")
    assert tracker.collect()[0]=={"job":"STEP 从断点恢复"}
    assert live([log],tmp_path/"no_proc")==set()


def test_registry_does_not_equate_disconnect_with_shutdown(tmp_path,monitor):
    _,reg,_=monitor
    reg.update(tmp_path,"create",["active","closed"])
    reg.update(tmp_path,"end",["closed"])
    reg.update(tmp_path,"attach",["new"])
    text=(tmp_path/"cluster.js").read_text()
    assert json.loads(text[7:-3])=={"active":"active","closed":"ended","new":"active"}
    reg.update(tmp_path,"confirm",["closed"])
    reg.update(tmp_path,"end",["closed"])
    assert '"closed":"shutdown"' in (tmp_path/"cluster.js").read_text()
    for name in ("closed","../other","a/b","a\n"):
        with pytest.raises(ValueError):
            reg.update(tmp_path,"attach",[name])


def test_transport_preserves_last_good_frame(tmp_path,monitor):
    _,_,sync=monitor
    payload=json.dumps(dict(version=2,samples=[{}],timestamp=4,jobs={"tag":"</script>"})).encode()
    sync.publish(tmp_path,"valid",payload)
    file=tmp_path/"live.js"
    assert file.read_text()=='receive("valid","'+base64.b64encode(payload).decode()+'");\n'
    before=file.read_bytes()
    for data in (b"",b"{}",b"{"):
        with pytest.raises(ValueError):
            sync.publish(tmp_path,"valid",data)
        assert file.read_bytes()==before


def test_network_counters_and_speed_measurement(tmp_path,monitor):
    sampler,_,_=monitor
    assert sampler.rates((0,1,2),(2,250001,4))==dict(down=1.,up=0.)
    assert sampler.rates((2,2,2),(1,1,1))==dict(down=None,up=None)
    f=tmp_path/"net"
    f.write_text("up 200 3 20000000 1250000\nup 200 3 1 200\ndown 500 2 50000000 180\n")
    assert sampler.benchmark(f)=={"up":10.0}


def test_worker_failure_does_not_hide_sibling_progress(tmp_path,monitor):
    sampler,_,_=monitor
    path=tmp_path/"job.log"
    path.write_text("STEP 粗搜\nTraceback (most recent call last):\nValueError: /confidential\n")
    assert sampler.progress(path)=="异常，查看日志"
    with path.open("a") as f:
        f.write("STEP 已处理 70 项\n")
    assert sampler.progress(path)=="部分任务异常 · 已处理 70 项"

def test_archive_counts_parallel_volumes_and_never_counts_retries(tmp_path,monitor):
    sampler,_,_=monitor
    path=tmp_path/"archive.log"
    records=[
        "STEP 外部录音 · FSD50K.eval_audio.z01 · 2/48 分片",
        "STEP 外部录音 · FSD50K.eval_audio.zip · 3/46 分片",
        "STEP 外部录音 · FSD50K.eval_audio.zip · 1/46 分片",
    ]
    path.write_text(records[0]+"\n")
    assert sampler.progress(path)==records[0]
    path.write_text("\n".join(records))
    assert sampler.progress(path)=="STEP FSD50K 汇总 · 2 卷 · 5/94 分片"
    volumes=[f"STEP 外部录音 · FSD50K.dev_audio.z0{k} · {k}/48 分片" for k in range(1,6)]
    volumes.append("STEP 外部录音 · FSD50K.dev_audio.zip · 6/35 分片")
    path.write_text("\n".join(records+volumes))
    assert sampler.progress(path)=="STEP FSD50K 汇总 · 6 卷 · 21/275 分片"
    path.write_text("\n".join(volumes+["STEP 外部录音 · FSD50K.dev_audio.zip · 36/35 分片"]))
    assert "汇总" not in sampler.progress(path)
    path.write_text("\n".join(records+["STEP 跨来源特征 · fsd · 200/9686"]))
    assert sampler.progress(path)=="STEP 跨来源特征 · fsd · 200/9686"

def test_collector_counts_only_delivered_batches(tmp_path, monitor):
    sampler, _, _ = monitor
    path = tmp_path/"batch.log"
    path.write_text("STEP 近飞 · 7/12 站 · utc · 1 次\n"*2+"STEP 近飞 · 3/12 站 · control · 4 次\n")
    assert sampler.progress(path)=="STEP 近飞批次 · 2/24 · 已检索 4 次"
    path.write_text("STEP 时钟复核 · 11/20 个试验完成\nSTEP 时钟复核 · 10/20 个试验完成\n"
                    "STEP 模拟直播 · 第 7/10 组 · control · 共同时间偏移 · 初搜 3/13 · 10 秒\n")
    assert sampler.progress(path)=="STEP 直播批次 · 11/20 · 第 7/10 组 · control · 共同时间偏移 · 初搜 3/13 · 10 秒"
    path.write_text("Found 2 errors (2 fixed, 0 remaining).\n7 passed in 2.3s\n6 passed, 1 deselected in 1.1s\n")
    assert sampler.progress(path)=="6 passed, 1 deselected"
    path.write_text("Found 2 errors (2 fixed, 0 remaining).\n")
    assert sampler.progress(path)=="等待输出"
