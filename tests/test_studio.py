"""Browser adapter contracts, temporary storage, origin checks and bounded execution."""

from __future__ import annotations

import io
import json
import re
import threading

import pytest
from werkzeug.datastructures import MultiDict

from dopgeo import api
from dopgeo.web import create_app
from dopgeo.web.service import MAX_FILES, parameters

BASE = "http://127.0.0.1:8765"


@pytest.fixture
def studio(tmp_path):
    app = create_app(out=tmp_path / "out", archive=tmp_path / "days", backend="cpu")
    app.testing = True
    client = app.test_client()
    reply = client.get("/", base_url=BASE)
    token = re.search(r'name="dopgeo" content="([a-f0-9]{64})"', reply.get_data(as_text=True))[1]
    jobs = app.extensions["dopgeo"]
    try:
        yield client, jobs, {"Origin": BASE, "X-Dopgeo": token}
    finally:
        jobs.close()


def test_installed_brand_uses_a_same_origin_png(studio):
    client, _, _ = studio
    page = client.get("/", base_url=BASE)
    assert b"Doparc" in page.data and b"/doparc.png" in page.data
    logo = client.get("/doparc.png", base_url=BASE)
    assert logo.mimetype == "image/png" and logo.data.startswith(b"\x89PNG\r\n\x1a\n")
    assert client.get("/doparc.png", base_url=BASE, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403


def upload(client, headers, **fields):
    return client.post(
        "/jobs", base_url=BASE, headers=headers, data={"file": (io.BytesIO(b"demo"), "../private-name.mp4"), **fields}
    )


def test_loopback_adapter_and_routes(studio):
    client, _, headers = studio
    assert client.get("/", base_url="http://other.invalid:8765").status_code == 403
    assert client.get("/", base_url=BASE, environ_overrides={"REMOTE_ADDR": "192.0.2.43"}).status_code == 403
    for field in ({"Origin": "https://another.invalid"}, {"X-Dopgeo": "other"}, {"Sec-Fetch-Site": "cross-site"}):
        assert upload(client, headers | field).status_code == 403
    for path in ("/", "/studio.js", "/studio.css"):
        r = client.get(path, base_url=BASE)
        assert r.status_code == 200 and r.cache_control.no_store
        assert "default-src 'none'" in r.headers["Content-Security-Policy"]
    assert client.get("/jobs/unknown", base_url=BASE).status_code == 404


def test_uploads_only_expose_anonymous_report(studio, monkeypatch):
    client, jobs, headers = studio
    paths_seen = []

    def analyze(paths, out, **kw):
        paths_seen.extend(paths)
        assert paths[0].name == "stream-0" and paths[0].read_bytes() == b"demo"
        assert kw["near"] == api.Area(11.0, -16.0, 3100)
        assert kw["clock"] == api.ClockPlan(-2, 2, 1, 0.5)
        assert not kw.get("fetch") and not kw.get("save_private")
        assert kw["archive"] == jobs.settings.archive
        kw["progress"]("核对中")
        out.mkdir(parents=True)
        (out / "private-ranking.json").write_text("never send")
        (out / "index.html").write_text("review")
        (out / "analysis.json").write_text("{}")
        return dict(selected=1, search={"accepted": False})

    monkeypatch.setattr(api, "analyze", analyze)
    posted = upload(client, headers, mode="near", clock="metadata", lat="11", lon="-16", radius="3.1")
    assert posted.status_code == 202
    key = posted.json["id"]
    jobs.close()
    assert len(paths_seen) == 1 and not paths_seen[0].parent.exists()
    state = client.get("/jobs/" + key, base_url=BASE).json
    assert state["state"] == "done" and state["searched"]
    for name, status in [
        ("index.html", 200),
        ("analysis.json", 200),
        ("private-ranking.json", 404),
        ("another.html", 404),
    ]:
        res = client.get(f"/jobs/{key}/{name}", base_url=BASE)
        assert res.status_code == status
        res.close()
    assert "private" not in json.dumps(state)


def test_invalid_fields_cannot_request_download(studio):
    client, jobs, headers = studio
    for fields in [
        dict(mode="sound", fetch="1"),
        dict(mode="weird"),
        dict(mode="joint"),
        dict(mode="joint", clock="manual"),
        dict(mode="joint", clock="manual", start="2026-05-15T00:00"),
        dict(mode="near", clock="metadata", lat="nan", lon="8", radius="0"),
        dict(mode="near", clock="metadata", lat="3"),
        dict(mode="joint", clock="metadata", delay="custom", low="30", high="-1"),
    ]:
        assert upload(client, headers, **fields).status_code == 400
    with pytest.raises(ValueError):
        parameters(MultiDict(), MAX_FILES + 1, jobs.settings)
    assert client.post("/jobs", base_url=BASE, headers=headers).status_code == 400
    assert not jobs.records


def test_waiting_slot_saturated_and_cleanup_on_error(studio, monkeypatch):
    client, jobs, headers = studio
    gate = threading.Event()
    entered = threading.Event()
    seen = []

    def block(paths, out, **kw):
        seen.extend(paths)
        kw["progress"]("检查声音")
        entered.set()
        assert gate.wait(8)
        raise ValueError("/private-name.mp4")

    monkeypatch.setattr(api, "analyze", block)
    try:
        first = upload(client, headers).json["id"]
        assert entered.wait(3)
        second = upload(client, headers).json["id"]
        assert jobs.get(first)["state"] == "running" and jobs.get(second)["state"] == "queued"
        assert upload(client, headers).status_code == 429
    finally:
        gate.set()
        jobs.close()
    assert len(seen) == 2 and all(not f.exists() for f in seen)
    assert jobs.get(first)["state"] == jobs.get(second)["state"] == "failed"
    assert "private-name" not in json.dumps(jobs.records)
    assert client.get(f"/jobs/{first}/index.html", base_url=BASE).status_code == 404
