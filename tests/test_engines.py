"""``OCR`` and ``EngineSpec``: Patram with and without the harness through a real worker process running the stand-in
model (tests/fake_patram.py), and Bodhan's layout taken from the fake runtime."""

import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from fakes import Block, PageResult, fake_runtime
from indic_ocr_harness import engines
from indic_ocr_harness.engines import OCR, EngineSpec, default_int8_cache, patram_config
from indic_ocr_harness.errors import ModelUnavailableError, ReadCancelled
from indic_ocr_harness.patram import PAGE_MAX_NEW, PAGE_PROMPT
from indic_ocr_harness.patram import env as patram_env
from indic_ocr_harness.patram.client import PatramWorker

TESTS = Path(__file__).parent
unix_only = pytest.mark.skipif(sys.platform == "win32", reason="the worker uses Unix sockets")


def test_spec_defaults_labels_and_validation():
    assert EngineSpec().label == "Bodhan, harness, float32"
    assert EngineSpec("patram").label == "Patram, whole page first, int8"
    assert EngineSpec("patram", harness=False, precision="bfloat16").label == "Patram, no harness, bfloat16"
    assert EngineSpec("bodhan", harness=False, precision="int8").to_dict()["precision"] == "int8"
    assert EngineSpec("patram", harness=False).needs_bodhan is False
    assert EngineSpec("patram").needs_bodhan and EngineSpec("bodhan", harness=False).needs_bodhan
    with pytest.raises(ValueError, match="engine"):
        EngineSpec("tesseract")
    with pytest.raises(ValueError, match="precision"):
        EngineSpec("patram", precision="float32")
    with pytest.raises(ValueError, match="precision"):
        EngineSpec("bodhan", precision="int4")


def test_patram_config_is_whole_page_first():
    cfg = patram_config()
    assert cfg.harness and cfg.page_first is not None
    assert (cfg.page_first.prompt, cfg.page_first.max_new, cfg.page_first.clamp) == (PAGE_PROMPT, PAGE_MAX_NEW, False)


def fake_snapshot(tmp_path) -> Path:
    snap = tmp_path / "patram-snap"
    snap.mkdir()
    for f in ("config.json", "model.safetensors.index.json", "modeling_patram15.py", "processor_config.json"):
        (snap / f).write_text("{}" if f.endswith(".json") else "")
    return snap


def test_resolve_patram_snapshot(tmp_path):
    snap = fake_snapshot(tmp_path)
    assert engines.resolve_patram_snapshot(str(snap)) == snap
    (snap / "config.json").unlink()
    with pytest.raises(ModelUnavailableError, match=r"missing config\.json"):
        engines.resolve_patram_snapshot(str(snap))
    with pytest.raises(ModelUnavailableError, match="no Patram snapshot directory"):
        engines.resolve_patram_snapshot(str(tmp_path / "nope"))


def test_default_int8_cache_follows_the_snapshot(tmp_path, monkeypatch):
    monkeypatch.setenv(patram_env.HOME_ENV, str(tmp_path / "home"))
    snap = fake_snapshot(tmp_path)
    a = default_int8_cache(snap)
    assert a.parent == tmp_path / "home" / "int8" and a.name.startswith("patram-")
    (snap / "config.json").write_text('{"changed": 1}')
    assert default_int8_cache(snap) != a


@pytest.fixture
def patram(tmp_path, monkeypatch):
    """Builds OCR('patram', ...) whose worker runs the stand-in model; Bodhan's runtime is the fake one."""
    monkeypatch.setenv(patram_env.HOME_ENV, str(tmp_path / "home"))
    snap = fake_snapshot(tmp_path)
    rt = fake_runtime()
    blocks: list[Block] = []
    rt.layout_model = lambda device: SimpleNamespace(close=lambda: None)
    rt.detect = lambda model, image, name: PageResult(name, image.width, image.height, [b.copy() for b in blocks])
    monkeypatch.setattr(engines, "resolve_snapshot", lambda *a, **k: tmp_path)
    monkeypatch.setattr(engines.BodhanRuntime, "load", staticmethod(lambda snap: rt))
    made = []

    def worker():
        shim = patram_env.package_shim()
        w = PatramWorker(
            python=sys.executable,
            factory="fake_patram:FakeModel",
            extra_env={"PYTHONPATH": os.pathsep.join([str(shim), str(TESTS)])},
        )
        made.append(w)
        return w

    def make(harness=True, **kw):
        return OCR("patram", harness=harness, patram_model=str(snap), int8_cache=False, worker_factory=worker, **kw)

    make.blocks, make.workers = blocks, made
    yield make
    for w in made:
        w.close()


@unix_only
def test_patram_without_the_harness_is_one_whole_page_read(patram):
    events = []
    with patram(harness=False, on_event=events.append) as ocr:
        page = ocr.read(Image.new("RGB", (640, 480), "white"), name="p1")
        assert page.text == f"read 640x480: {PAGE_PROMPT}" and page.blocks == [] and page.flags == {}
        assert page.page_read["mode"] == "whole_page" and page.image == "p1"
        looped = ocr.read(Image.new("RGB", (777, 480), "white"))
        assert looped.text == "abc abc" and looped.flags == {"page_read": "stopped: looped"}
    assert {"stage": "done"}.items() <= events[-1].items() or events[-1]["stage"] == "done"
    assert any(e.get("stage") == "reading" for e in events)


@unix_only
def test_patram_whole_page_first_keeps_a_good_page_read(patram):
    patram.blocks.append(Block(0, "text", "Text", [10, 10, 300, 100], 0.9))
    with patram() as ocr:
        page = ocr.read(Image.new("RGB", (640, 480), "white"))
    assert page.text == f"read 640x480: {PAGE_PROMPT}"
    assert page.page_read["accepted"] is True
    assert [b.text for b in page.blocks] == [""]  # the blocks were not read


@unix_only
def test_patram_whole_page_first_falls_back_to_the_blocks(patram):
    patram.blocks.append(Block(0, "text", "Text", [10, 10, 300, 100], 0.9))
    with patram() as ocr:
        page = ocr.read(Image.new("RGB", (777, 480), "white"))
    assert page.page_read["accepted"] is False and page.page_read["why"] == "looped"
    assert "Transcribe" in page.text  # the block was read with the harness's own prompt


@unix_only
def test_patram_reads_are_cached_across_calls(patram, tmp_path):
    cache = tmp_path / "reads.json"
    with patram(harness=False, cache=str(cache)) as ocr:
        ocr.read(Image.new("RGB", (640, 480), "white"))
    with patram(harness=False, cache=str(cache)) as ocr:
        page = ocr.read(Image.new("RGB", (640, 480), "white"))
        assert page.page_read["pieces"][0]["cached"] is True
    assert patram.workers[1].proc is None  # the second engine never started its worker


@unix_only
def test_cancel_stops_a_patram_read(patram, monkeypatch):
    monkeypatch.setattr(engines, "PAGE_PROMPT", "SLOW", raising=False)
    import indic_ocr_harness.patram as p

    monkeypatch.setattr(p, "PAGE_PROMPT", "SLOW")
    events = []
    with patram(harness=False, on_event=events.append) as ocr:
        ocr.warm_up()
        threading.Timer(0.5, ocr.cancel).start()
        with pytest.raises(ReadCancelled):
            ocr.read(Image.new("RGB", (640, 480), "white"))
        progress = [e for e in events if "tokens" in e]
        assert progress and all(e["message"] == "decoding" for e in progress)  # replaces the last loading message
        monkeypatch.setattr(p, "PAGE_PROMPT", "after")
        assert ocr.read(Image.new("RGB", (640, 480), "white")).text == "read 640x480: after"


@unix_only
def test_close_stops_the_worker(patram):
    ocr = patram(harness=False)
    ocr.warm_up()
    w = patram.workers[0]
    assert w.alive
    ocr.close()
    assert not w.alive
