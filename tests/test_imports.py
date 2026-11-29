"""Importing the package and its submodules stays light: no torch, transformers or FastAPI until they are used."""

import subprocess
import sys

MODULES = [
    "indic_ocr_harness",
    "indic_ocr_harness.cli",
    "indic_ocr_harness.engines",
    "indic_ocr_harness.patram",
    "indic_ocr_harness.patram.client",
    "indic_ocr_harness.patram.env",
    "indic_ocr_harness.app.jobs",
    "indic_ocr_harness.app.server",
]


def test_imports_are_light():
    code = (
        "import sys\n"
        + "".join(f"import {m}\n" for m in MODULES)
        + ("heavy = [m for m in ('torch', 'transformers', 'fastapi', 'uvicorn') if m in sys.modules]\nprint(heavy)")
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "[]"
