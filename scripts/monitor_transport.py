"""Read-only Colab transports with idle deadlines and process-group cleanup (macOS/Linux)."""

from __future__ import annotations

import argparse
import base64
import binascii
import fcntl
import json
import os
import re
import select
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

REMOTE="""cd /content/telemetry || exit 1
for i in $(seq 1 180); do
    test -s live.json || exit 1
    printf 'DG1 '; base64 -w0 live.json; printf '\\n'
    test ! -e stop || exit 0
    sleep 2
done"""
NAME=re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}")
MAX_BYTES=4<<20


@contextmanager
def child(command,**opts):
    # The CLI, OpenSSH and websocket proxy form a process tree. Killing only
    # the CLI can leave the proxy holding the output pipe indefinitely.
    proc=subprocess.Popen(command,stdin=subprocess.DEVNULL,start_new_session=True,**opts)
    try:
        yield proc
    finally:
        for sig in (signal.SIGTERM,signal.SIGKILL):
            try:
                os.killpg(proc.pid,sig)
            except ProcessLookupError:
                break
            try:
                proc.wait(timeout=1.)
            except subprocess.TimeoutExpired:
                pass
        proc.wait()
        if proc.stdout:
            proc.stdout.close()


def publish(dest,name,data):
    if not NAME.fullmatch(name) or len(data)>MAX_BYTES:
        raise ValueError("会话名或快照大小无效")
    frame=json.loads(data)
    if frame.get("version")!=2 or not frame.get("samples") or "timestamp" not in frame:
        raise ValueError("无效监控记录")
    # A damaged frame must not overwrite the last complete one. Never eval
    # remote data in a local file origin.
    encoded=base64.b64encode(data).decode("ascii")
    tmp=dest/"next.js"
    tmp.write_text(f'receive("{name}","{encoded}");\n')
    tmp.replace(dest/"live.js")


def streaming(dest,name,key,*,timeout=28.):
    # Hold a separate, stable inode until the proxy subprocess has exited.
    with (dest/".channel").open("a") as channel:
        try:
            fcntl.flock(channel,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return 1
        return _stream(dest,name,key,timeout=timeout)


def _stream(dest,name,key,*,timeout):
    # The CLI allows a single SSH channel per runtime. Fall back to read-only
    # snapshot downloads while the batch controller owns that channel.
    if (dest/"dispatch").exists():
        return 1
    cmd=["colab","ssh","-s",name,"-i",key,"--",REMOTE]
    line=bytearray()
    deadline=time.monotonic()+timeout
    with child(cmd,stdout=subprocess.PIPE) as proc:
        while not stopped(dest):
            if (dest/"dispatch").exists():
                return 1
            if time.monotonic()>=deadline:
                raise TimeoutError("遥测连接已超时")
            if not select.select([proc.stdout],[],[],1.)[0]:
                continue
            data=os.read(proc.stdout.fileno(),65536)
            if not data:
                return proc.wait(timeout=3.)
            line.extend(data)
            if len(line)>2*MAX_BYTES:
                raise ValueError("遥测帧过大")
            while b"\n" in line:
                current,_,line=line.partition(b"\n")
                if current.startswith(b"DG1 "):
                    publish(dest,name,base64.b64decode(current[4:].strip(),validate=True))
                    deadline=time.monotonic()+timeout
    return 0


def stopped(dest):
    return (dest/"stop").exists() or (dest.parent/"stop").exists()


def fetch(dest,name,*,timeout=35.):
    path=dest/"next.json"
    path.unlink(missing_ok=True)
    command=["colab","download","-s",name,"/content/telemetry/live.json",str(path)]
    with child(command,stdout=subprocess.DEVNULL) as proc:
        end=time.monotonic()+timeout
        while proc.poll() is None:
            if stopped(dest):
                return 0
            if time.monotonic()>=end:
                raise TimeoutError("遥测下载已超时")
            time.sleep(.25)
        if proc.returncode:
            return 1
    if path.stat().st_size>MAX_BYTES:
        raise ValueError("快照过大")
    publish(dest,name,path.read_bytes())
    path.replace(dest/"live.json")
    return 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("dest",type=Path)
    p.add_argument("--key")
    a=p.parse_args()
    if not NAME.fullmatch(a.name):
        p.error("无效会话名")

    def terminate(*_):
        raise SystemExit(143)

    signal.signal(signal.SIGTERM,terminate)
    try:
        return streaming(a.dest,a.name,a.key) if a.key else fetch(a.dest,a.name)
    except (OSError,ValueError,binascii.Error,subprocess.TimeoutExpired) as exc:
        print(str(exc),file=sys.stderr)
        return 1


if __name__=="__main__":
    sys.exit(main())
