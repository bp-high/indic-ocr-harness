"""A stand-in for ``patram.model.PatramModel`` that the real worker process can load (``--factory
fake_patram:FakeModel``), so the worker, the protocol and the client are tested without the 15 GB model.

Behaviour by prompt: ``LOOP`` (or an image 777 px wide) returns a looped read, ``SLOW`` decodes slowly (progress, cancel), ``FAIL`` raises,
``CRASH`` kills the process, ``BIG`` returns a long text; anything else returns ``"read <w>x<h>: <prompt>"``.
"""

from __future__ import annotations

import os
import time

from indic_ocr_harness.patram.protocol import Cancelled


class FakeModel:
    def __init__(self, snapshot, int8_cache=None, device="cpu", threads=None, quantize=True, log_fn=None):
        self.snapshot, self.int8_cache, self.device, self.quantize = snapshot, int8_cache, device, quantize
        self.log = log_fn or (lambda m: None)
        self.reads = 0

    def load(self):
        if "missing" in str(self.snapshot):
            raise FileNotFoundError(f"no snapshot at {self.snapshot}")
        self.log("loading fake weights")
        return {"seconds": 0.0, "device": self.device, "int8": self.quantize, "from_cache": False}

    def read(self, image, prompt, max_new, ban=None, loop_stop=True, cancel=None, on_progress=None):
        self.reads += 1
        w, h = image.size
        if "CRASH" in prompt:
            os._exit(3)
        if "FAIL" in prompt:
            raise ValueError("fake failure")
        if "SLOW" in prompt:
            for n in range(0, max_new, 16):
                if cancel is not None and cancel.is_set():
                    raise Cancelled
                if on_progress:
                    on_progress(n)
                time.sleep(0.02)
        if "LOOP" in prompt or w == 777:  # 777 px wide: a page whose whole-page read loops
            return {"text": "abc abc", "ntok": max_new, "lp": -0.2, "hit": True, "loop": True, "sec": 0.01, "batch": 1}
        text = ("पंक्ति " * 2000).strip() if "BIG" in prompt else f"read {w}x{h}: {prompt}" + (f" ban={ban}" if ban else "")
        return {"text": text, "ntok": 10, "lp": -0.1, "hit": False, "loop": False, "sec": 0.01, "batch": 1, "reads": self.reads}

    def score(self, image, prompt, texts):
        return [(-0.1 * (i + 1), [-0.1] * len(t)) for i, t in enumerate(texts)]
