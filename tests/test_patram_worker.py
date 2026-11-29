"""The Patram worker process, its protocol and the client, with a stand-in model (tests/fake_patram.py)."""

import os
import sys
import threading
import time
from pathlib import Path

import pytest
from PIL import Image

from indic_ocr_harness.model.cache import ReadCache
from indic_ocr_harness.patram import env as patram_env
from indic_ocr_harness.patram.client import PatramRecognizer, PatramWorker, ReadCancelled, WorkerError

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the worker uses Unix sockets")
TESTS = Path(__file__).parent


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv(patram_env.HOME_ENV, str(tmp_path / "home"))
    return tmp_path / "home"


def make_worker(home) -> PatramWorker:
    shim = patram_env.package_shim()
    return PatramWorker(
        python=sys.executable,
        factory="fake_patram:FakeModel",
        extra_env={"PYTHONPATH": os.pathsep.join([str(shim), str(TESTS)])},
        start_timeout=60,
    )


@pytest.fixture
def worker(home):
    w = make_worker(home)
    yield w
    w.close()


def page(w=320, h=200):
    return Image.new("RGB", (w, h), "white")


def test_hello_load_read_score_and_logs(worker):
    v = worker.start()
    assert v["harness"] and v["python"] and int(v["pid"]) == worker.proc.pid
    logs = []
    info = worker.load("snap", int8_cache=None, on_log=logs.append)
    assert info["int8"] is True and logs == ["loading fake weights"]
    r = worker.read(page(), "hello", 100, ban="latex")
    assert r["text"] == "read 320x200: hello ban=latex" and r["hit"] is False
    assert worker.score(page(), "p", ["a", "bb"]) == [(-0.1, [-0.1]), (-0.2, [-0.1, -0.1])]
    # large payloads both ways
    big = worker.read(page(2400, 3300), "BIG", 100)
    assert len(big["text"]) > 10000


def test_errors_are_reported_and_the_worker_keeps_serving(worker):
    worker.load("snap")
    with pytest.raises(WorkerError, match="ValueError: fake failure"):
        worker.read(page(), "FAIL", 10)
    assert worker.read(page(), "ok", 10)["text"].startswith("read")
    with pytest.raises(WorkerError, match="FileNotFoundError"):
        worker.load("missing-snap")


def test_read_before_load_is_an_error(worker):
    worker.start()
    with pytest.raises(WorkerError, match="no model loaded"):
        worker.read(page(), "x", 10)


def test_progress_and_cancel(worker):
    worker.load("snap")
    seen = []
    threading.Timer(0.3, worker.cancel).start()
    t = time.time()
    with pytest.raises(ReadCancelled):
        worker.read(page(), "SLOW", 100000, on_progress=seen.append)
    assert time.time() - t < 10 and seen and seen == sorted(seen)
    # the next read is not cancelled
    assert worker.read(page(), "SLOW", 64)["text"].startswith("read")


def test_a_dead_worker_is_reported_with_its_log(worker):
    worker.load("snap")
    with pytest.raises(WorkerError, match="died"):
        worker.read(page(), "CRASH", 10)
    assert not worker.alive
    worker.load("snap")  # a new worker starts on the next request
    assert worker.read(page(), "ok", 10)["text"].startswith("read")


def test_the_worker_exits_when_the_client_closes(worker):
    worker.start()
    proc = worker.proc
    worker.close()
    assert proc.poll() is not None


def test_start_failure_is_reported(home):
    w = PatramWorker(python=sys.executable, factory="no_such_module:X", start_timeout=30)
    with pytest.raises(WorkerError, match="exited at start"):
        w.start()
    w.close()


def test_the_worker_rejects_a_wrong_key(worker):
    from multiprocessing import AuthenticationError
    from multiprocessing.connection import Client

    worker.start()
    address = str(worker._dir / "w.sock")
    with pytest.raises((AuthenticationError, OSError, EOFError)):
        Client(address, family="AF_UNIX", authkey=b"wrong")


def test_recognizer_caches_reads_and_scores(home):
    w = make_worker(home)
    cache = ReadCache()
    rec = PatramRecognizer("snap", cache, worker=w, max_new_tokens=500)
    try:
        img = page()
        out = rec.read([(img, "one"), (img, "two")], max_new=[100, 100])
        assert [r["text"] for r in out] == ["read 320x200: one", "read 320x200: two"]
        assert all(not r["cached"] for r in out)
        again = rec.read([(img, "one")], max_new=[100])
        assert again[0]["cached"] and again[0]["text"] == "read 320x200: one"
        assert rec.score(img, "p", ["x"]) == rec.score(img, "p", ["x"])
        assert all(k.startswith("score:") or len(k) == 40 for k in cache)
        assert rec.tag == "|patram1.5-7b-int8dec"
    finally:
        rec.close()
    assert not w.alive


def test_recognizer_cache_only_mode_does_not_start_a_worker(home):
    from indic_ocr_harness.errors import CacheMissError

    w = make_worker(home)
    rec = PatramRecognizer("snap", ReadCache(), worker=w, allow_compute=False)
    with pytest.raises(CacheMissError):
        rec.read([(page(), "x")])
    assert w.proc is None


def test_package_shim_follows_the_package(home):
    shim = patram_env.package_shim()
    link = shim / "indic_ocr_harness"
    assert link.is_symlink() and (link / "patram" / "worker.py").exists()
    link.unlink()
    link.symlink_to(home, target_is_directory=True)  # stale target
    assert (patram_env.package_shim() / "indic_ocr_harness" / "patram").exists()


def test_worker_python_explains_what_is_missing(home, monkeypatch):
    monkeypatch.delenv(patram_env.PYTHON_ENV, raising=False)
    with pytest.raises(patram_env.EnvironmentSetupError, match="setup patram"):
        patram_env.worker_python()
    monkeypatch.setenv(patram_env.PYTHON_ENV, str(home / "nope"))
    with pytest.raises(patram_env.EnvironmentSetupError, match="does not exist"):
        patram_env.worker_python()
    monkeypatch.setenv(patram_env.PYTHON_ENV, sys.executable)
    assert patram_env.worker_python() == Path(sys.executable)
    assert patram_env.status()["ready"] is True
