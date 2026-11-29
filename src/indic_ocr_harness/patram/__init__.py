"""BharatGen Patram 1.5 7B as a recognizer, run in its own worker process and Python environment.

Patram's modelling code (``trust_remote_code``) targets transformers 4.57.6, while the harness and Bodhan need
transformers 5.7.0, so Patram cannot share the main process (see ``docs/ENGINES.md``). The pieces:

- ``model``: loading (int8 decoder, local int8 cache), reads and scoring. Runs **in the worker**.
- ``worker``: the worker's server loop. Runs **in the worker**.
- ``client``: ``PatramWorker`` (starts and talks to the worker) and ``PatramRecognizer`` (a ``Recognizer`` whose
  generate and score calls go to the worker). Runs in the main process.
- ``env``: finds or creates the worker's Python environment.

This module imports nothing heavy; both sides import it.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

REPO = "bharatgenai/Patram1.5-7B"
REVISION = "02bef1fe7f87ee19288aacca852a7314567e3d96"
"""The Patram snapshot revision the harness is validated against."""
PAGE_PROMPT = "give me ocr for this page"
"""Patram's model card's OCR prompt, used for whole-page reads."""
PAGE_MAX_NEW = 6144
"""Token cap of a whole-page read: a filled ledger form needs ~2,400 tokens of Hindi text before markup."""
REQUIRED_FILES = ("config.json", "model.safetensors.index.json", "modeling_patram15.py", "processor_config.json")
ATTRIBUTION = "Patram 1.5 by BharatGen (Apache-2.0)."


def snapshot_identity(snapshot: Path) -> str:
    """Identity of a snapshot's weights: SHA-1 of its shard index and config (a snapshot directory need not carry
    its revision). Names the int8 cache and is checked against its stamp."""
    h = hashlib.sha1()
    for name in ("model.safetensors.index.json", "config.json"):
        h.update((Path(snapshot) / name).read_bytes())
    return h.hexdigest()
