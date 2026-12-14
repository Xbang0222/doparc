"""Package a loopback-only browser adapter. No third-party resources or persistent media."""

from __future__ import annotations

import re
import secrets
import webbrowser
from importlib.resources import files
from pathlib import Path

from flask import Flask, Response, abort, request, send_file
from waitress import create_server

from .. import __version__, api
from .service import MAX_BYTES, Busy, Jobs, Workspace, parameters


def create_app(*, out="artifacts/studio", archive=None, terrain=None, backend="auto", workers=4, port=8765):
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("本机端口须为 1–65535")
    if type(workers) is not int or not 1 <= workers <= 64 or backend not in ("auto", "gpu", "cpu"):
        raise ValueError("工作进程数或计算设备无效")
    settings = Workspace(
        Path(out).resolve(),
        Path(archive) if archive else api.default_archive(),
        Path(terrain) if terrain else None,
        backend,
        workers,
    )
    app = Flask(__name__, static_folder=None)
    app.config.update(MAX_CONTENT_LENGTH=MAX_BYTES, MAX_FORM_PARTS=40, MAX_FORM_MEMORY_SIZE=256 * 1024)
    token = secrets.token_hex(32)
    host = f"127.0.0.1:{port}"
    jobs = Jobs(settings)
    app.extensions["dopgeo"] = jobs
    assets = files(__package__)

    def asset(name):
        return assets.joinpath(name).read_text(encoding="utf-8")

    @app.before_request
    def local_only():
        if request.host != host or request.remote_addr != "127.0.0.1":
            abort(403)
        if request.headers.get("Sec-Fetch-Site") == "cross-site":
            abort(403)
        if request.method == "POST":
            if request.headers.get("Origin") != "http://" + host:
                abort(403)
            if not secrets.compare_digest(request.headers.get("X-Dopgeo", "").encode(), token.encode()):
                abort(403)

    @app.after_request
    def response_headers(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["Referrer-Policy"] = "no-referrer"
        policy = (
            "default-src 'none'; img-src 'self' blob: data:; object-src 'none'; base-uri 'none'; "
            "form-action 'none'; frame-ancestors 'self'; "
        )
        if request.endpoint == "output":
            policy += "style-src 'unsafe-inline'; script-src 'unsafe-inline'"
        else:
            policy += "connect-src 'self'; frame-src 'self'; style-src 'self'; script-src 'self'"
        response.headers["Content-Security-Policy"] = policy
        return response

    @app.errorhandler(413)
    def size_error(_err):
        return {"error": "单次请求总量不能超过 2 GiB"}, 413

    @app.get("/")
    def home():
        return asset("studio.html").replace("__TOKEN__", token).replace("__VERSION__", __version__)

    @app.get("/doparc.png")
    def logo():
        return Response(assets.joinpath("doparc.png").read_bytes(), mimetype="image/png")

    @app.get("/studio.css")
    def style():
        return Response(asset("studio.css"), mimetype="text/css")

    @app.get("/studio.js")
    def code():
        return Response(asset("studio.js"), mimetype="text/javascript")

    @app.post("/jobs")
    def create():
        try:
            audio = request.files.getlist("file")
            params = parameters(request.form, len(audio), settings)
            key = jobs.submit(audio, params)
        except ValueError as exc:
            return {"error": str(exc)}, 400
        except Busy as exc:
            return {"error": str(exc)}, 429
        except OSError:
            return {"error": "无法暂存文件，请检查磁盘空间"}, 503
        return {"id": key}, 202

    def status(key):
        task = jobs.get(key) if re.fullmatch("[0-9a-f]{32}", key) else None
        if task is None:
            abort(404)
        return task

    @app.get("/jobs/<key>")
    def current(key):
        return status(key)

    @app.get("/jobs/<key>/<name>")
    def output(key, name):
        if name not in ("index.html", "analysis.json") or status(key)["state"] != "done":
            abort(404)
        path = settings.out / key / name
        if not path.is_file() or path.resolve() != path:
            abort(404)
        return send_file(path, as_attachment=name == "analysis.json", conditional=False)

    return app


def serve(*, port=8765, open_browser=False, **settings):
    app = create_app(port=port, **settings)
    try:
        server = create_server(
            app,
            host="127.0.0.1",
            port=port,
            max_request_body_size=MAX_BYTES,
            threads=4,
            expose_tracebacks=False,
            ident="dopgeo",
        )
        try:
            url = f"http://127.0.0.1:{port}/"
            print("本机录音分析", url, "  按 Ctrl+C 退出", flush=True)
            if open_browser:
                webbrowser.open(url)
            server.run()
        finally:
            server.close()
    finally:
        app.extensions["dopgeo"].close()
