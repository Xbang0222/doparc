"""Keep the browser's local session list independent of the live polling loops.

Only the owner of a runtime can confirm a shutdown. Losing the network or closing
the local sampler never implies that billing has ended.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import re
from pathlib import Path

if __package__:
    from .monitor_transport import NAME
else:  # Also support direct execution on hosts that only copy these small scripts.
    from monitor_transport import NAME


def update(root, action, names):
    if not names or any(not NAME.fullmatch(name) for name in names):
        raise ValueError("会话名无效")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".registry.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = root / "cluster.js"
        # Optional controller feed exists even on runs without distributed work.
        try:
            (root/"batch.js").touch(exist_ok=False)
        except FileExistsError:
            pass
        active = {}
        if path.exists():
            text = path.read_text()
            # Import earlier, append-only register([...]) records without executing them.
            if text.startswith("roster("):
                active = json.loads(text.removeprefix("roster(").removesuffix(");\n"))
            else:
                for group in re.findall(r"register\(\[(.*?)\]\);", text):
                    for name in re.findall(r'"([\w-]+)"', group):
                        if NAME.fullmatch(name):
                            active[name] = "ended" if (root / name / "stop").is_file() else "active"
        if action == "create":
            if active and any(state == "active" for state in active.values()):
                raise ValueError("目录已有活动采集，请用 --attach 或新目录")
            action = "attach"
        for name in names:
            if action == "attach":
                if (root / name / "stop").exists() or active.get(name) in ("ended", "shutdown"):
                    raise ValueError("该名称的记录已封存，请改用新目录")
                active[name] = "active"
            elif action in ("end", "confirm"):
                if name not in active:
                    raise ValueError("会话未登记")
                if active[name] != "shutdown":
                    active[name] = "shutdown" if action == "confirm" else "ended"
            else:
                raise ValueError("未知监控操作")
        for key, state in active.items():
            if not NAME.fullmatch(key) or state not in ("active", "ended", "shutdown"):
                raise ValueError("监控目录的会话清单损坏")
        if action in ("end", "confirm"):
            for name in names:
                (root / name).mkdir(exist_ok=True)
                (root / name / "stop").touch()
        tmp = path.with_suffix(".tmp")
        tmp.write_text("roster(" + json.dumps(active, separators=(",", ":")) + ");\n")
        tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("create", "attach", "end", "confirm"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    update(args.directory, args.action, args.names)
