"""Both engines with the real models. Skipped unless their snapshots are given:

INDIC_OCR_HARNESS_MODEL=/path/to/bodhan pytest -m model tests/test_engines_models.py
INDIC_OCR_HARNESS_MODEL=/path/to/bodhan INDIC_OCR_PATRAM_MODEL=/path/to/patram pytest -m patram tests/test_engines_models.py

The Patram tests also need the worker environment (``indic-ocr-harness setup patram`` or ``INDIC_OCR_PATRAM_PYTHON``)
and ~12 GB of free memory; the first one builds the int8 cache (~10 minutes on 4 cores) unless it exists.
"""

import os
import threading

import pytest
from PIL import Image, ImageDraw

from indic_ocr_harness import OCR, ReadCancelled

BODHAN = os.environ.get("INDIC_OCR_HARNESS_MODEL")
PATRAM = os.environ.get("INDIC_OCR_PATRAM_MODEL")
LINES = ["Meeting held on 14-3-26", "Total amount 4510", "Next meeting 23-6-25"]


def synthetic_page() -> Image.Image:
    img = Image.new("RGB", (900, 600), "white")
    d = ImageDraw.Draw(img)
    for i, line in enumerate(LINES):
        d.text((80, 80 + 60 * i), line, fill="black", font_size=36)
    return img


@pytest.mark.model
@pytest.mark.skipif(not BODHAN, reason="INDIC_OCR_HARNESS_MODEL not set")
@pytest.mark.parametrize("harness", [False, True])
def test_bodhan_int8_reads_like_float32(harness):
    texts = {}
    for precision in ("float32", "int8"):
        with OCR("bodhan", harness=harness, precision=precision, bodhan_model=BODHAN, threads=os.cpu_count()) as ocr:
            texts[precision] = ocr.read(synthetic_page()).text
    for line in LINES:
        assert line.split()[-1] in texts["float32"]
        assert line.split()[-1] in texts["int8"]


patram = [
    pytest.mark.patram,
    pytest.mark.skipif(not (PATRAM and BODHAN), reason="INDIC_OCR_PATRAM_MODEL and INDIC_OCR_HARNESS_MODEL not set"),
]


@pytest.fixture(scope="module")
def patram_ocr():
    events = []
    with OCR(
        "patram", harness=True, patram_model=PATRAM, bodhan_model=BODHAN, threads=os.cpu_count(), on_event=events.append
    ) as ocr:
        ocr.warm_up()
        ocr.events = events
        yield ocr


@pytest.mark.usefixtures("patram_ocr")
class TestPatram:
    pytestmark = patram

    def test_loads_int8(self, patram_ocr):
        info = patram_ocr._patram.load_info
        assert info["int8"] is True and info["device"] == "cpu"
        assert info["from_cache"] or info["wrote_cache"]

    def test_whole_page_first_reads_the_numbers(self, patram_ocr):
        page = patram_ocr.read(synthetic_page())
        assert page.page_read["mode"] == "page_first"
        for value in ("4510", "14-3-26"):
            assert value in page.text
        assert any(e.get("stage") == "reading" and e.get("tokens") for e in patram_ocr.events)

    def test_cancel_and_continue(self, patram_ocr):
        img = synthetic_page().resize((1800, 1200))  # a new image: not in the read cache
        threading.Timer(15, patram_ocr.cancel).start()
        with pytest.raises(ReadCancelled):
            patram_ocr.read(img)
        assert "4510" in patram_ocr.read(synthetic_page()).text  # cached, and the worker still serves


@pytest.mark.patram
@pytest.mark.skipif(not PATRAM, reason="INDIC_OCR_PATRAM_MODEL not set")
def test_patram_without_the_harness_needs_no_bodhan(monkeypatch):
    monkeypatch.delenv("INDIC_OCR_HARNESS_MODEL", raising=False)
    with OCR("patram", harness=False, patram_model=PATRAM, bodhan_model="/no/bodhan/here", threads=os.cpu_count()) as ocr:
        page = ocr.read(synthetic_page())
    assert "4510" in page.text and page.page_read["mode"] == "whole_page"
