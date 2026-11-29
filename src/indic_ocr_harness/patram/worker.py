"""The Patram worker process: ``python -m indic_ocr_harness.patram.worker --address <socket>``.

Started by ``client.PatramWorker`` in the Patram environment. It listens on a Unix socket, authenticated with the key
in ``INDIC_OCR_WORKER_KEY`` (hex), and accepts two connections: ``main`` (requests) and ``control`` (cancel).

Requests are dicts ``{"op": ..., ...}``. Replies are dicts with ``type``:
- ``"progress"`` (``tokens``) and ``"log"`` (``message``), zero or more, while a request runs;
- then exactly one ``"result"`` (``value``), ``"error"`` (``error``, ``traceback``) or ``"cancelled"``.

Ops:
- ``hello`` -> versions;
- ``load`` (snapshot, int8_cache, device, threads, quantize) -> load info;
- ``read`` (image PNG bytes, prompt, max_new, ban, loop_stop) -> a read record;
- ``score`` (image, prompt, texts) -> [[mean, [per-token]]];
- ``shutdown`` -> None, then exit.

The worker exits when the main connection closes (the client went away), so it never outlives its client.
"""

from __future__ import annotations

import argparse
import importlib
import io
import os
import platform
import sys
import threading
import traceback
from multiprocessing.connection import Connection, Listener
from typing import Any

from .protocol import KEY_ENV, Cancelled

ROLE_TIMEOUT = 30.0


def _versions() -> dict[str, str]:
    import torch
    import transformers

    from .._version import __version__

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "harness": __version__,
        "pid": str(os.getpid()),
        "mps": str(bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())),
    }


def _factory(path: str) -> Any:
    mod, _, attr = path.partition(":")
    return getattr(importlib.import_module(mod), attr)


class Server:
    def __init__(self, main: Connection, control: Connection, factory: Any) -> None:
        self.main, self.control, self.factory = main, control, factory
        self.cancel = threading.Event()
        self.model: Any = None
        self._send_lock = threading.Lock()

    def send(self, msg: dict[str, Any]) -> None:
        with self._send_lock:
            self.main.send(msg)

    def watch_control(self) -> None:
        while True:
            try:
                msg = self.control.recv()
            except (EOFError, OSError):
                return
            if msg.get("op") == "cancel":
                self.cancel.set()

    def handle(self, msg: dict[str, Any]) -> Any:
        from PIL import Image

        op = msg.get("op")
        if op == "hello":
            return _versions()
        if op == "load":
            self.model = self.factory(
                msg["snapshot"],
                int8_cache=msg.get("int8_cache"),
                device=msg.get("device", "cpu"),
                threads=msg.get("threads"),
                quantize=msg.get("quantize", True),
                log_fn=lambda m: self.send({"type": "log", "message": m}),
            )
            return self.model.load()
        if op in ("read", "score"):
            if self.model is None:
                raise RuntimeError("no model loaded (send 'load' first)")
            img = Image.open(io.BytesIO(msg["image"])).convert("RGB")
            if op == "score":
                return [list(x) for x in self.model.score(img, msg["prompt"], list(msg["texts"]))]
            self.cancel.clear()
            return self.model.read(
                img,
                msg["prompt"],
                int(msg["max_new"]),
                ban=msg.get("ban"),
                loop_stop=msg.get("loop_stop", True),
                cancel=self.cancel,
                on_progress=lambda n: self.send({"type": "progress", "tokens": n}),
            )
        raise ValueError(f"unknown op {op!r}")

    def serve(self) -> None:
        threading.Thread(target=self.watch_control, daemon=True).start()
        while True:
            try:
                msg = self.main.recv()
            except (EOFError, OSError):
                return  # the client went away
            if msg.get("op") == "shutdown":
                self.send({"type": "result", "value": None})
                return
            try:
                self.send({"type": "result", "value": self.handle(msg)})
            except Exception as e:  # reported to the client; the worker keeps serving
                if isinstance(e, Cancelled):
                    self.send({"type": "cancelled"})
                else:
                    self.send({"type": "error", "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="indic_ocr_harness.patram.worker")
    p.add_argument("--address", help="Unix socket path to listen on")
    p.add_argument("--factory", default="indic_ocr_harness.patram.model:PatramModel", help="model class (module:attr)")
    p.add_argument("--check", action="store_true", help="print the environment's versions as JSON and exit")
    args = p.parse_args(argv)
    if args.check:
        import json

        importlib.import_module(args.factory.partition(":")[0])
        print(json.dumps(_versions()))
        return 0
    key = os.environ.pop(KEY_ENV, "")
    if not args.address or not key:
        p.error("--address and INDIC_OCR_WORKER_KEY are required")
    factory = _factory(args.factory)
    with Listener(args.address, family="AF_UNIX", authkey=bytes.fromhex(key)) as listener:
        conns: dict[str, Connection] = {}
        while len(conns) < 2:
            c = listener.accept()
            if not c.poll(ROLE_TIMEOUT):
                c.close()
                continue
            role = c.recv().get("role")
            if role in ("main", "control") and role not in conns:
                conns[role] = c
            else:
                c.close()
    Server(conns["main"], conns["control"], factory).serve()
    return 0


if __name__ == "__main__":
    sys.exit(main())
