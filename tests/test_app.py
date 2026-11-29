"""The app's API and job manager, with a stand-in engine (no model)."""

import io
import threading
import time
from typing import ClassVar

import pytest
from PIL import Image

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from indic_ocr_harness.app.jobs import CANCELLED, DONE, FAILED, JobManager
from indic_ocr_harness.app.server import create_app, validate_image
from indic_ocr_harness.config import HarnessConfig
from indic_ocr_harness.engines import EngineSpec
from indic_ocr_harness.errors import EngineError, ReadCancelled
from indic_ocr_harness.results import PageResult


class FakeEngine:
    """Reads instantly unless the file name says otherwise: SLOW (until cancelled), FAIL, CRASH."""

    instances: ClassVar[list["FakeEngine"]] = []

    def __init__(self, spec, on_event):
        self.spec, self.on_event = spec, on_event
        self.cancelled = threading.Event()
        self.closed = False
        self.reads = 0
        FakeEngine.instances.append(self)

    def read(self, path, script=None, name=None):
        self.reads += 1
        self.on_event({"stage": "reading", "message": "whole page", "tokens": 16})
        if "SLOW" in name:
            for _ in range(500):
                if self.cancelled.wait(0.01):
                    raise ReadCancelled("cancelled")
        if "FAIL" in name:
            raise EngineError("the worker died")
        if "CRASH" in name:
            raise RuntimeError("bug")
        w, h = Image.open(path).size
        return PageResult(
            image=name,
            width=w,
            height=h,
            text=f"{self.spec.engine} read {name} script={script}",
            blocks=[],
            config=HarnessConfig(),
            flags={},
            harvested_dates={},
            recognizer_seconds=1.0,
            wall_seconds=1.0,
            page_read={"mode": "page_first", "accepted": True} if self.spec.engine == "patram" else None,
        )

    def cancel(self):
        self.cancelled.set()

    def close(self):
        self.closed = True


LOCAL = "http://127.0.0.1:8000"


def png(w=64, h=48) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), "white").save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def manager(tmp_path):
    FakeEngine.instances.clear()
    m = JobManager(tmp_path / "jobs", lambda spec, ev: FakeEngine(spec, ev))
    yield m
    m.shutdown()


@pytest.fixture
def client(manager):
    with TestClient(create_app(manager), base_url=LOCAL, headers={"X-Indic-OCR": "1"}) as c:
        yield c


def wait(client, job_id, statuses=(DONE, FAILED, CANCELLED), timeout=10):
    t = time.time()
    while time.time() - t < timeout:
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in statuses:
            return j
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} stuck in {j['status']}")


def submit(client, name="page.png", data=None, **form):
    form = {"engine": "bodhan", "harness": "true", **form}
    return client.post("/api/jobs", files={"file": (name, png() if data is None else data, "image/png")}, data=form)


def test_index_and_health(client):
    r = client.get("/")
    assert r.status_code == 200 and "Indic OCR Bench" in r.text
    h = client.get("/api/health").json()
    assert h["engines"]["bodhan"]["precisions"] == ["float32", "bfloat16", "int8"]
    assert h["engines"]["patram"]["precisions"] == ["int8", "bfloat16"]
    assert "ready" in h["engines"]["patram"] and any("Bodhan" in a for a in h["attribution"])
    assert h["loaded"] is None and h["running"] is None


def test_a_job_runs_and_its_result_downloads(client):
    r = submit(client, "हस्तलिखित.png", script="beng")
    assert r.status_code == 201, r.text
    j = wait(client, r.json()["id"])
    assert j["status"] == DONE and j["summary"]["chars"] > 0 and j["elapsed"] is not None
    assert j["spec"]["label"] == "Bodhan, harness, float32"
    rec = client.get(f"/api/jobs/{j['id']}/result").json()
    assert rec["text"] == "bodhan read हस्तलिखित.png script=beng"
    md = client.get(f"/api/jobs/{j['id']}/result?format=md")
    assert md.text == rec["text"]
    assert (
        md.headers["content-disposition"]
        == "attachment; filename=\"_________.md\"; filename*=UTF-8''%E0%A4%B9%E0%A4%B8%E0%A5%8D%E0%A4%A4%E0%A4%B2%E0%A4%BF%E0%A4%96%E0%A4%BF%E0%A4%A4.md"
    )
    assert client.get(f"/api/jobs/{j['id']}/result?format=pdf").status_code == 422
    img = client.get(f"/api/jobs/{j['id']}/image")
    assert img.status_code == 200 and img.content == png()
    assert client.get("/api/jobs").json()[0]["id"] == j["id"]


@pytest.mark.parametrize(
    "form, data, status, message",
    [
        ({}, b"not an image", 422, "not a readable image"),
        ({}, b"", 422, "empty"),
        ({"engine": "tesseract"}, None, 422, "engine"),
        ({"engine": "patram", "precision": "float32"}, None, 422, "precision"),
        ({"script": "latn"}, None, 422, "script"),
        ({"device": "tpu"}, None, 422, "device"),
    ],
)
def test_bad_submissions_are_refused(client, form, data, status, message):
    r = submit(client, data=data, **form)
    assert r.status_code == status and message in r.json()["detail"]


def test_validate_image_limits():
    assert validate_image(png()) == ".png"
    with pytest.raises(ValueError, match="out of range"):
        validate_image(png(8, 8))
    buf = io.BytesIO()
    Image.new("RGB", (40, 40)).save(buf, format="GIF")
    with pytest.raises(ValueError, match="unsupported image format"):
        validate_image(buf.getvalue())


def test_cancel_a_running_job_and_the_next_one_runs(client):
    slow = submit(client, "SLOW.png").json()
    wait(client, slow["id"], statuses=("running",))
    nxt = submit(client, "next.png").json()
    assert client.get(f"/api/jobs/{nxt['id']}").json()["status"] == "queued"
    assert client.post(f"/api/jobs/{slow['id']}/cancel").status_code == 200
    assert wait(client, slow["id"])["status"] == CANCELLED
    assert wait(client, nxt["id"])["status"] == DONE


def test_cancel_a_queued_job(client):
    slow = submit(client, "SLOW.png").json()
    queued = submit(client, "q.png").json()
    client.post(f"/api/jobs/{queued['id']}/cancel")
    assert client.get(f"/api/jobs/{queued['id']}").json()["status"] == CANCELLED
    client.post(f"/api/jobs/{slow['id']}/cancel")
    wait(client, slow["id"])
    assert FakeEngine.instances[0].reads == 1  # the cancelled job never ran


def test_switching_engines_closes_the_loaded_one(client):
    a = submit(client, "a.png").json()
    wait(client, a["id"])
    b = submit(client, "b.png", engine="patram", harness="false").json()
    jb = wait(client, b["id"])
    assert jb["spec"]["label"] == "Patram, no harness, int8"
    first, second = FakeEngine.instances
    assert first.closed and not second.closed
    c = submit(client, "c.png", engine="patram", harness="false").json()
    wait(client, c["id"])
    assert len(FakeEngine.instances) == 2  # same spec: the engine is reused
    assert client.get("/api/health").json()["loaded"]["engine"] == "patram"
    assert client.post("/api/engine/unload").json()["loaded"] is None and second.closed


def test_failures_are_reported_and_the_engine_is_rebuilt(client):
    f = wait(client, submit(client, "FAIL.png").json()["id"])
    assert f["status"] == FAILED and "worker died" in f["error"]
    c = wait(client, submit(client, "CRASH.png").json()["id"])
    assert c["status"] == FAILED and "RuntimeError: bug" in c["error"]
    ok = wait(client, submit(client, "ok.png").json()["id"])
    assert ok["status"] == DONE and len(FakeEngine.instances) == 3
    assert client.get(f"/api/jobs/{f['id']}/result").status_code == 409


def test_delete_and_missing_jobs(client):
    j = wait(client, submit(client).json()["id"])
    assert client.delete(f"/api/jobs/{j['id']}").status_code == 204
    for path in (f"/api/jobs/{j['id']}", f"/api/jobs/{j['id']}/result", f"/api/jobs/{j['id']}/image"):
        assert client.get(path).status_code == 404
    assert client.post("/api/jobs/nope/cancel").status_code == 404
    slow = submit(client, "SLOW.png").json()
    wait(client, slow["id"], statuses=("running",))
    assert client.delete(f"/api/jobs/{slow['id']}").status_code == 409
    assert client.post("/api/engine/unload").status_code == 409
    client.post(f"/api/jobs/{slow['id']}/cancel")
    wait(client, slow["id"])


def test_queue_limit(tmp_path):
    m = JobManager(tmp_path / "j", lambda s, e: FakeEngine(s, e), max_queued=1)
    try:
        m.submit(EngineSpec(), png(), "SLOW.png", ".png")
        deadline = time.time() + 5
        while m.state()["running"] is None and time.time() < deadline:
            time.sleep(0.01)
        m.submit(EngineSpec(), png(), "a.png", ".png")
        with pytest.raises(OverflowError):
            m.submit(EngineSpec(), png(), "b.png", ".png")
    finally:
        for inst in FakeEngine.instances:
            inst.cancel()
        m.shutdown()


def test_jobs_survive_a_restart_and_interrupted_ones_are_marked(tmp_path):
    m = JobManager(tmp_path / "j", lambda s, e: FakeEngine(s, e))
    done = m.submit(EngineSpec(), png(), "ok.png", ".png")
    deadline = time.time() + 5
    while m.get(done.id).status != DONE and time.time() < deadline:
        time.sleep(0.01)
    slow = m.submit(EngineSpec(), png(), "SLOW.png", ".png")
    while m.get(slow.id).status != "running" and time.time() < deadline:
        time.sleep(0.01)
    # simulate a crash: a second manager reads the same folder while the job is still marked running on disk
    m2 = JobManager(tmp_path / "j", lambda s, e: FakeEngine(s, e))
    try:
        assert m2.get(done.id).status == DONE and m2.result(m2.get(done.id))["text"].startswith("bodhan read")
        assert m2.get(slow.id).status == FAILED and "interrupted" in m2.get(slow.id).error
    finally:
        for inst in FakeEngine.instances:
            inst.cancel()
        m.shutdown()
        m2.shutdown()


def test_old_jobs_are_pruned(tmp_path):
    m = JobManager(tmp_path / "j", lambda s, e: FakeEngine(s, e), keep=2)
    try:
        ids = []
        for i in range(4):
            j = m.submit(EngineSpec(), png(), f"{i}.png", ".png")
            ids.append(j.id)
            deadline = time.time() + 5
            while m.get(j.id).status != DONE and time.time() < deadline:
                time.sleep(0.01)
        m.submit(EngineSpec(), png(), "last.png", ".png")  # pruning runs on submit
        assert ids[0] not in m.jobs and not (tmp_path / "j" / ids[0]).exists()
    finally:
        m.shutdown()


def test_state_changes_need_the_same_origin_header(manager):
    with TestClient(create_app(manager), base_url=LOCAL) as c:  # no header: what a page from another site could send
        r = c.post("/api/jobs", files={"file": ("p.png", png(), "image/png")}, data={"engine": "bodhan"})
        assert r.status_code == 403
        assert c.post("/api/jobs/x/cancel").status_code == 403
        assert c.delete("/api/jobs/x").status_code == 403
        assert c.post("/api/engine/unload").status_code == 403
        assert c.get("/api/health").status_code == 200  # reads are fine
    assert manager.list() == []


def test_unknown_host_headers_are_refused(manager):
    with TestClient(create_app(manager), base_url="http://evil.example") as c:  # DNS rebinding
        assert c.get("/api/jobs").status_code == 400
    with TestClient(create_app(manager), base_url="http://127.0.0.1:8000") as c:
        assert c.get("/api/jobs").status_code == 200
    with TestClient(create_app(manager, allowed_hosts=["*"]), base_url="http://192.168.1.9:8000") as c:
        assert c.get("/api/jobs").status_code == 200
