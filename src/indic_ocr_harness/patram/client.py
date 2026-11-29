"""The main-process side of Patram: ``PatramWorker`` (starts and talks to the worker) and ``PatramRecognizer``.

``PatramRecognizer`` is a ``Recognizer``. The read cache, token budgets, bans, ``solo_retry`` and the harness's gates
work unchanged, and only the generate and score calls go to the worker. Reads are cached under the tag
``|patram1.5-7b-int8dec`` (``|patram1.5-7b-bf16`` without int8), so they never mix with Bodhan's reads of the
same crop and prompt.
"""

from __future__ import annotations

import contextlib
import io
import logging
import os
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from multiprocessing.connection import Client, Connection
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..errors import CacheMissError, EngineError, ReadCancelled
from ..model.cache import ReadCache, read_key
from ..model.recognizer import Recognizer
from . import env as patram_env
from .protocol import KEY_ENV

if TYPE_CHECKING:
    from PIL.Image import Image

log = logging.getLogger(__name__)

DEFAULT_FACTORY = "indic_ocr_harness.patram.model:PatramModel"


class WorkerError(EngineError):
    """The Patram worker failed: it could not start, it reported an error, or it died."""


__all__ = ["PatramRecognizer", "PatramWorker", "ReadCancelled", "WorkerError"]


def _png(img: Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class PatramWorker:
    """One Patram worker process.

    Args:
        python: interpreter of the Patram environment (default: ``env.worker_python()``).
        factory: the model class the worker builds (``module:attr``; tests use a stand-in).
        extra_env: added to the worker's environment.
        start_timeout: seconds to wait for the worker to accept connections.

    Thread safety: one request at a time (a lock serialises them). ``cancel()`` may be called from another thread.
    """

    def __init__(
        self,
        python: str | os.PathLike[str] | None = None,
        factory: str = DEFAULT_FACTORY,
        extra_env: dict[str, str] | None = None,
        start_timeout: float = 120.0,
    ) -> None:
        self.python = Path(python) if python else None
        self.factory = factory
        self.extra_env = dict(extra_env or {})
        self.start_timeout = start_timeout
        self.proc: subprocess.Popen[bytes] | None = None
        self._main: Connection | None = None
        self._control: Connection | None = None
        self._dir: Path | None = None
        self._log: Any = None
        self._lock = threading.Lock()
        self._control_lock = threading.Lock()
        self.versions: dict[str, str] = {}

    # -- lifecycle --------------------------------------------------------------------------------------------- #
    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    @property
    def log_path(self) -> Path | None:
        return self._dir / "worker.log" if self._dir else None

    def log_tail(self, n: int = 20) -> str:
        try:
            assert self.log_path is not None
            return "\n".join(self.log_path.read_text(errors="replace").strip().splitlines()[-n:])
        except (OSError, AssertionError):
            return ""

    def start(self) -> dict[str, str]:
        if self.alive:
            return self.versions
        self.close()
        py = self.python or patram_env.worker_python()
        self._dir = Path(tempfile.mkdtemp(prefix="ioh-patram-"))
        os.chmod(self._dir, 0o700)
        address = str(self._dir / "w.sock")
        key = secrets.token_bytes(32)
        env = patram_env.worker_env()
        env.update(self.extra_env)
        env[KEY_ENV] = key.hex()
        self._log = open(self._dir / "worker.log", "wb")  # noqa: SIM115  (closed in close())
        self.proc = subprocess.Popen(
            [str(py), "-m", "indic_ocr_harness.patram.worker", "--address", address, "--factory", self.factory],
            stdin=subprocess.DEVNULL,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=str(self._dir),
            start_new_session=True,  # a Ctrl-C in a terminal reaches the client, which then stops the worker
        )
        deadline = time.monotonic() + self.start_timeout
        while True:
            if not self.alive:
                raise WorkerError(f"the Patram worker exited at start:\n{self.log_tail()}")
            try:
                self._main = Client(address, family="AF_UNIX", authkey=key)
                self._main.send({"role": "main"})
                self._control = Client(address, family="AF_UNIX", authkey=key)
                self._control.send({"role": "control"})
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if time.monotonic() > deadline:
                    self.close()
                    raise WorkerError(f"the Patram worker did not start within {self.start_timeout:.0f}s") from None
                time.sleep(0.2)
        self.versions = self.call("hello")
        log.info("Patram worker %s: %s", self.versions.get("pid"), self.versions)
        return self.versions

    def close(self, timeout: float = 15.0) -> None:
        """Ask the worker to exit; kill it if it does not."""
        if self._main is not None and self.alive:
            with contextlib.suppress(OSError):
                self._main.send({"op": "shutdown"})
        for c in (self._main, self._control):
            if c is not None:
                with contextlib.suppress(OSError):
                    c.close()
        self._main = self._control = None
        if self.proc is not None:
            try:
                self.proc.wait(timeout)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.proc = None
        if self._log is not None:
            self._log.close()
            self._log = None
        if self._dir is not None:
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None

    def __enter__(self) -> PatramWorker:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- requests ---------------------------------------------------------------------------------------------- #
    def call(
        self,
        op: str,
        on_progress: Callable[[int], None] | None = None,
        on_log: Callable[[str], None] | None = None,
        **payload: Any,
    ) -> Any:
        """Send one request and wait for its result, passing progress and log messages to the callbacks."""
        with self._lock:
            if self._main is None or not self.alive:
                raise WorkerError("the Patram worker is not running")
            try:
                self._main.send({"op": op, **payload})
                while True:
                    msg = self._main.recv()
                    kind = msg.get("type")
                    if kind == "progress":
                        if on_progress:
                            on_progress(int(msg["tokens"]))
                    elif kind == "log":
                        log.info("patram: %s", msg["message"])
                        if on_log:
                            on_log(msg["message"])
                    elif kind == "result":
                        return msg["value"]
                    elif kind == "cancelled":
                        raise ReadCancelled("the read was cancelled")
                    elif kind == "error":
                        log.debug("worker traceback:\n%s", msg.get("traceback", ""))
                        raise WorkerError(f"Patram worker: {msg['error']}")
            except (EOFError, ConnectionResetError, BrokenPipeError) as e:
                code = self.proc.poll() if self.proc else None
                tail = self.log_tail()
                self.close()
                hint = " (killed: probably out of memory)" if code in (-9, 137) else ""
                raise WorkerError(f"the Patram worker died (exit code {code}){hint}:\n{tail}") from e

    def cancel(self) -> None:
        """Cancel the read in progress (no-op when idle). The read raises ``ReadCancelled`` within a few tokens."""
        with self._control_lock:
            if self._control is not None and self.alive:
                with contextlib.suppress(OSError):
                    self._control.send({"op": "cancel"})

    def load(
        self,
        snapshot: str | os.PathLike[str],
        int8_cache: str | os.PathLike[str] | None = None,
        device: str = "cpu",
        threads: int | None = None,
        quantize: bool = True,
        on_log: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        self.start()
        return self.call(
            "load",
            on_log=on_log,
            snapshot=str(snapshot),
            int8_cache=str(int8_cache) if int8_cache else None,
            device=device,
            threads=threads,
            quantize=quantize,
        )

    def read(
        self,
        image: Image,
        prompt: str,
        max_new: int,
        ban: str | None = None,
        loop_stop: bool = True,
        on_progress: Callable[[int], None] | None = None,
    ) -> dict[str, Any]:
        return self.call(
            "read", on_progress=on_progress, image=_png(image), prompt=prompt, max_new=max_new, ban=ban, loop_stop=loop_stop
        )

    def score(self, image: Image, prompt: str, texts: Sequence[str]) -> list[tuple[float, list[float]]]:
        return [(float(m), list(t)) for m, t in self.call("score", image=_png(image), prompt=prompt, texts=list(texts))]


class PatramRecognizer(Recognizer):
    """A ``Recognizer`` whose reads run in a ``PatramWorker``.

    Args:
        snapshot: the Patram snapshot directory.
        cache: the read cache.
        int8_cache: the int8 checkpoint directory (None: quantise on every load).
        quantize: int8 decoder (default) or bf16.
        device, threads: for the worker's model.
        max_new_tokens, loop_stop, allow_compute, solo_retry: as for ``Recognizer``.
        worker: an existing worker (default: a new one, started on the first read the cache cannot answer).
        on_log: load progress messages.

    ``on_progress`` (attribute) receives the token count of the read in progress.
    """

    def __init__(
        self,
        snapshot: str | os.PathLike[str],
        cache: ReadCache,
        *,
        int8_cache: str | os.PathLike[str] | None = None,
        quantize: bool = True,
        device: str = "cpu",
        threads: int | None = None,
        max_new_tokens: int = 2048,
        loop_stop: bool = True,
        allow_compute: bool = True,
        solo_retry: bool = False,
        worker: PatramWorker | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(
            None,  # type: ignore[arg-type]  (no Bodhan runtime: the worker holds the model)
            cache,
            dtype=None,
            device=device,
            max_new_tokens=max_new_tokens,
            loop_stop=loop_stop,
            batch_size=1,
            allow_compute=allow_compute,
            solo_retry=solo_retry,
        )
        self.tag = "|patram1.5-7b-int8dec" if quantize else "|patram1.5-7b-bf16"
        self.snapshot, self.int8_cache, self.quantize, self.threads = snapshot, int8_cache, quantize, threads
        self.worker = worker or PatramWorker()
        self.on_log = on_log
        self.on_progress: Callable[[int], None] | None = None
        self.load_info: dict[str, Any] = {}

    @property
    def backend(self) -> PatramWorker:
        if self._backend is None:
            if not self.allow_compute:
                raise CacheMissError("a read is not in the cache and allow_compute is False")
            t = time.time()
            self.load_info = self.worker.load(
                self.snapshot,
                self.int8_cache,
                device=self.device,
                threads=self.threads,
                quantize=self.quantize,
                on_log=self.on_log,
            )
            self._backend = self.worker
            log.info("Patram loaded in %.0fs: %s", time.time() - t, self.load_info)
        return self._backend

    def close(self) -> None:
        self.cache.flush()
        self.worker.close()
        self._backend = None

    def _run(self, idx: list[int], items: Sequence[tuple[Image, str]], keys: list[str], max_new: int, ban: str | None) -> None:
        worker = self.backend
        for i in idx:
            if self.cancel_event is not None and self.cancel_event.is_set():
                raise ReadCancelled("the read was cancelled")
            img, prompt = items[i]
            rec = worker.read(img, prompt, max_new, ban=ban, loop_stop=self.loop_stop, on_progress=self.on_progress)
            self.cache[keys[i]] = rec
            self.cache.flush()
            self.stats["tokens"] += rec["ntok"]
            self.stats["seconds"] += rec["sec"]

    def score(self, img: Image, prompt: str, texts: Sequence[str]) -> list[tuple[float, list[float]]]:
        import hashlib
        import json

        k = (
            "score:"
            + hashlib.sha1(
                (read_key(img, prompt, 0, self.tag) + json.dumps(list(texts), ensure_ascii=False)).encode()
            ).hexdigest()
        )
        if k in self.cache:
            return [(float(m), list(t)) for m, t in self.cache[k]["scores"]]
        out = self.backend.score(img, prompt, texts)
        self.cache[k] = {"scores": [[m, t] for m, t in out]}
        self.cache.flush()
        return out
