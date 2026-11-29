"""The app's page in Chromium, against a stand-in engine: upload, choose the model, read, see and download the text.

Needs the Python ``playwright`` package and a Chromium (``playwright install chromium``, or set
``PLAYWRIGHT_CHROMIUM`` to an existing binary). Skipped otherwise.
"""

import os
import socket
import sys
import threading
import time

import pytest

pytest.importorskip("fastapi")
pw = pytest.importorskip("playwright.sync_api")

import uvicorn  # noqa: E402

from indic_ocr_harness.app.jobs import JobManager  # noqa: E402
from indic_ocr_harness.app.server import create_app  # noqa: E402
from test_app import FakeEngine, png  # noqa: E402

pytestmark = pytest.mark.browser


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("INDIC_OCR_PATRAM_PYTHON", sys.executable)  # Patram counts as set up
    monkeypatch.setenv("INDIC_OCR_HARNESS_HOME", str(tmp_path / "home"))
    FakeEngine.instances.clear()
    manager = JobManager(tmp_path / "jobs", lambda spec, ev: FakeEngine(spec, ev))
    port = free_port()
    srv = uvicorn.Server(uvicorn.Config(create_app(manager), host="127.0.0.1", port=port, log_level="warning"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    deadline = time.time() + 10
    while not srv.started and time.time() < deadline:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True
    t.join(10)


@pytest.fixture
def page(server):
    with pw.sync_playwright() as p:
        exe = os.environ.get("PLAYWRIGHT_CHROMIUM") or None
        try:
            browser = p.chromium.launch(executable_path=exe)
        except pw.Error as e:
            pytest.skip(f"no Chromium: {e}")
        ctx = browser.new_context(accept_downloads=True)
        pg = ctx.new_page()
        errors: list[str] = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(server)
        yield pg
        browser.close()
        assert not errors, errors


def test_read_a_page_end_to_end(page, tmp_path):
    img = tmp_path / "पृष्ठ.png"
    img.write_bytes(png(200, 120))
    run = page.locator("#run")
    assert run.is_disabled()  # no file yet
    page.set_input_files("#file", str(img))
    page.click("label[for=e-patram]")
    assert page.locator("#h-on-l").inner_text() == "Whole page first"
    options = page.locator("#precision option").all_inner_texts()
    assert options == ["int8 (default)", "bfloat16"]
    page.click("label[for=h-off]")
    assert "One read of the whole page" in page.locator("#harness-hint").inner_text()
    page.select_option("#script", "beng")
    run.click()
    page.wait_for_selector(".job .pill.done", timeout=15000)
    out = page.locator("pre.out")
    out.wait_for(timeout=15000)
    assert out.inner_text() == "patram read पृष्ठ.png script=beng"
    assert "Patram, no harness, int8" in page.locator("#view .kv").inner_text()
    with page.expect_download() as dl:
        page.click("text=Download .md")
    assert dl.value.suggested_filename == "पृष्ठ.md"
    page.click("#view .tabs button:has-text('JSON')")
    assert '"text"' in page.locator("pre.out").inner_text()
    assert "Bodhan AI" in page.locator("footer").inner_text()


def test_cancel_and_error_states(page, tmp_path):
    slow, bad = tmp_path / "SLOW.png", tmp_path / "FAIL.png"
    slow.write_bytes(png())
    bad.write_bytes(png())
    page.set_input_files("#file", str(slow))
    page.click("#run")
    page.wait_for_selector(".job .pill.running", timeout=15000)
    page.click("#view button:has-text('Cancel')")
    page.wait_for_selector(".job .pill.cancelled", timeout=15000)
    page.set_input_files("#file", str(bad))
    page.click("#run")
    page.wait_for_selector(".job .pill.failed", timeout=15000)
    assert "worker died" in page.locator("#view").inner_text()


def test_bad_upload_is_explained(page, tmp_path):
    fake = tmp_path / "notes.png"
    fake.write_bytes(b"not really a png")
    page.set_input_files("#file", str(fake))
    page.click("#run")
    page.wait_for_selector("#form-msg .notice", timeout=15000)
    assert "not a readable image" in page.locator("#form-msg").inner_text()


def test_patram_not_set_up_is_explained(page, monkeypatch, tmp_path):
    monkeypatch.setenv("INDIC_OCR_PATRAM_PYTHON", str(tmp_path / "missing-python"))
    page.reload()
    page.set_input_files("#file", str(_png_file(tmp_path)))
    page.click("label[for=e-patram]")
    page.wait_for_selector("#env-msg .notice.bad")
    assert "indic-ocr-harness setup patram" in page.locator("#env-msg").inner_text()
    assert page.locator("#run").is_disabled()
    page.click("label[for=e-bodhan]")
    assert page.locator("#run").is_enabled()


def _png_file(tmp_path):
    p = tmp_path / "p.png"
    p.write_bytes(png())
    return p
