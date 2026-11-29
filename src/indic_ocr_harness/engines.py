"""``OCR``: read a page with Bodhan or Patram, with or without the harness.

- ``"bodhan"``, ``harness=False``: the model card's pipeline (``HarnessConfig.plain()``).
- ``"bodhan"``, ``harness=True``: the full harness (``HarnessConfig()``).
- ``"patram"``, ``harness=False``: one whole-page read with Patram's OCR prompt.
- ``"patram"``, ``harness=True``: whole page first. The harness reads the blocks only when that read loops, hits the
  cap or is degenerate.

See ``docs/ENGINES.md`` for why Patram's harness mode is "whole page first" and why Patram runs in a worker process.

>>> from indic_ocr_harness import OCR
>>> with OCR("patram", harness=True) as ocr:
...     print(ocr.read("page.jpg").text)
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .api import Harness, ImageInput, load_image
from .config import HarnessConfig, PageFirstConfig
from .errors import ModelUnavailableError, ReadCancelled
from .model.bodhan import PINNED_REVISION, BodhanRuntime, resolve_snapshot
from .model.cache import ReadCache, open_cache
from .results import PageResult

log = logging.getLogger(__name__)

ENGINES = ("bodhan", "patram")
PRECISIONS = {"bodhan": ("float32", "bfloat16", "int8"), "patram": ("int8", "bfloat16")}
DEFAULT_PRECISION = {"bodhan": "float32", "patram": "int8"}

Event = dict[str, Any]
"""A progress event: ``{"stage": ..., "message": ..., "tokens": ...}`` (keys optional)."""


@dataclass(frozen=True)
class EngineSpec:
    """What to run. ``precision`` None means the engine's default (Bodhan float32, Patram int8)."""

    engine: str = "bodhan"
    harness: bool = True
    precision: str | None = None
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.engine not in ENGINES:
            raise ValueError(f"engine must be one of {ENGINES}, got {self.engine!r}")
        if self.precision is not None and self.precision not in PRECISIONS[self.engine]:
            raise ValueError(f"{self.engine} precision must be one of {PRECISIONS[self.engine]}, got {self.precision!r}")

    @property
    def resolved_precision(self) -> str:
        return self.precision or DEFAULT_PRECISION[self.engine]

    @property
    def needs_bodhan(self) -> bool:
        """Bodhan's snapshot is needed for its recognizer, or for the layout model of Patram's harness mode."""
        return self.engine == "bodhan" or self.harness

    @property
    def label(self) -> str:
        mode = ("whole page first" if self.engine == "patram" else "harness") if self.harness else "no harness"
        return f"{self.engine.capitalize()}, {mode}, {self.resolved_precision}"

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "precision": self.resolved_precision, "label": self.label}


def patram_config() -> HarnessConfig:
    """Patram's harness mode: whole page first, the default harness as the fallback."""
    from .patram import PAGE_MAX_NEW, PAGE_PROMPT

    return HarnessConfig(page_first=PageFirstConfig(max_new=PAGE_MAX_NEW, prompt=PAGE_PROMPT, clamp=False))


def resolve_patram_snapshot(
    model: str | os.PathLike[str] | None = None,
    revision: str | None = None,
    token: str | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    local_files_only: bool = False,
) -> Path:
    """Path to a Patram snapshot: ``model`` if it is a directory, else a download of repo ``model`` (default
    ``bharatgenai/Patram1.5-7B`` at the pinned revision). Only the files inference needs are downloaded (no example
    videos)."""
    from .patram import REPO, REQUIRED_FILES, REVISION

    model = REPO if model is None else model
    path = Path(model).expanduser()
    if path.is_dir():
        snap = path
    elif str(model).startswith((".", "~", os.sep)) or str(model).count("/") > 1:
        raise ModelUnavailableError(f"no Patram snapshot directory at {path}")
    else:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

        try:
            snap = Path(
                snapshot_download(
                    str(model),
                    revision=revision or REVISION,
                    token=token,
                    cache_dir=cache_dir,
                    local_files_only=local_files_only,
                    allow_patterns=["*.json", "*.py", "*.safetensors", "*.txt", "*.jinja", "LICENSE", "NOTICE", "README.md"],
                )
            )
        except (HfHubHTTPError, LocalEntryNotFoundError, OSError, ValueError) as e:
            raise ModelUnavailableError(
                f"cannot get {model}: {type(e).__name__}. The repository is gated: accept its terms on "
                f"https://huggingface.co/{REPO}, then set HF_TOKEN or run `hf auth login`."
            ) from e
    missing = [f for f in REQUIRED_FILES if not (snap / f).exists()]
    if missing:
        raise ModelUnavailableError(f"{snap} is not a Patram 1.5 snapshot (missing {', '.join(missing)})")
    return snap


def release_memory() -> None:
    """Collect garbage and hand freed heap pages back to the OS (glibc keeps them otherwise, so a closed model would
    still count against the machine's memory)."""
    import gc

    gc.collect()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass  # not glibc (macOS returns freed memory on its own)


def default_int8_cache(snapshot: Path) -> Path:
    from .patram import snapshot_identity
    from .patram.env import data_dir

    return data_dir() / "int8" / f"patram-{snapshot_identity(snapshot)[:12]}"


class OCR:
    """Bodhan or Patram, with or without the harness, behind one ``read()``.

    Args:
        engine: ``"bodhan"`` or ``"patram"``.
        harness: the harness on (Patram: whole page first) or off.
        precision: Bodhan ``"float32"`` (default), ``"bfloat16"``, ``"int8"``; Patram ``"int8"`` (default),
            ``"bfloat16"`` (15.6 GB).
        device: ``"cpu"`` (validated); ``"mps"`` / ``"cuda"`` experimental.
        threads: torch CPU threads.
        bodhan_model, patram_model: snapshot directories or Hugging Face repo ids (default: the pinned repos).
        token: Hugging Face token for the gated repos (default ``HF_TOKEN`` or the stored login). Never logged.
        model_cache_dir, local_files_only: passed to ``huggingface_hub.snapshot_download``.
        cache: read cache (a ``.json`` path, a ``ReadCache``, or None for memory).
        int8_cache: Patram's int8 checkpoint directory; True (default) for the data directory, False for none.
        patram_python: the Patram worker's interpreter (default: ``indic-ocr-harness setup patram``'s venv).
        on_event: progress events (``Event``), from the thread that calls ``read``.
        worker_factory: builds the Patram worker (default ``PatramWorker(python=patram_python)``).

    Models load on the first ``read``. ``cancel()`` may be called from another thread.
    """

    def __init__(
        self,
        engine: str = "bodhan",
        *,
        harness: bool = True,
        precision: str | None = None,
        device: str = "cpu",
        threads: int | None = None,
        bodhan_model: str | os.PathLike[str] | None = None,
        patram_model: str | os.PathLike[str] | None = None,
        token: str | None = None,
        model_cache_dir: str | os.PathLike[str] | None = None,
        local_files_only: bool = False,
        cache: str | os.PathLike[str] | ReadCache | None = None,
        int8_cache: bool | str | os.PathLike[str] = True,
        patram_python: str | os.PathLike[str] | None = None,
        on_event: Callable[[Event], None] | None = None,
        worker_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.spec = EngineSpec(engine, harness, precision, device)
        self.threads = threads
        self.bodhan_model, self.patram_model = bodhan_model, patram_model
        self.token, self.model_cache_dir, self.local_files_only = token, model_cache_dir, local_files_only
        self.cache = open_cache(cache)
        self.int8_cache = int8_cache
        self.patram_python = patram_python
        self.on_event = on_event
        self.worker_factory = worker_factory
        self._cancel = threading.Event()
        self._harness: Harness | None = None
        self._patram: Any = None  # PatramRecognizer
        self._lock = threading.Lock()
        if threads:
            import torch

            torch.set_num_threads(threads)

    # -- lifecycle ------------------------------------------------------------------------------------------------ #
    def _emit(self, **event: Any) -> None:
        if self.on_event is not None:
            try:
                self.on_event(event)
            except Exception:  # a broken listener must not break a read
                log.exception("on_event failed")

    def load(self) -> None:
        """Resolve the snapshots and prepare the engine (the weights themselves load on the first read)."""
        if self._harness is not None or self._patram is not None:
            return
        spec = self.spec
        rt = None
        if spec.needs_bodhan:
            self._emit(stage="loading", message="Bodhan snapshot")
            snap = resolve_snapshot(
                self.bodhan_model,
                revision=PINNED_REVISION,
                token=self.token,
                cache_dir=self.model_cache_dir,
                local_files_only=self.local_files_only,
            )
            rt = BodhanRuntime.load(snap)
        if spec.engine == "bodhan":
            from .model.recognizer import Recognizer

            rec = Recognizer(rt, self.cache, dtype=spec.resolved_precision, device=spec.device)  # type: ignore[arg-type]
            rec.cancel_event = self._cancel
            cfg = HarnessConfig() if spec.harness else HarnessConfig.plain()
            self._harness = Harness.from_parts(rt, rec, cfg, spec.device)  # type: ignore[arg-type]
            return
        from .patram.client import PatramRecognizer, PatramWorker

        self._emit(stage="loading", message="Patram snapshot")
        psnap = resolve_patram_snapshot(
            self.patram_model, token=self.token, cache_dir=self.model_cache_dir, local_files_only=self.local_files_only
        )
        int8 = spec.resolved_precision == "int8"
        cache_dir = None
        if int8 and self.int8_cache:
            cache_dir = default_int8_cache(psnap) if self.int8_cache is True else Path(self.int8_cache)
        rec = PatramRecognizer(
            psnap,
            self.cache,
            int8_cache=cache_dir,
            quantize=int8,
            device=spec.device,
            threads=self.threads,
            worker=self.worker_factory() if self.worker_factory else PatramWorker(python=self.patram_python),
            on_log=lambda m: self._emit(stage="loading", message=m),
        )
        rec.cancel_event = self._cancel
        rec.on_progress = lambda n: self._emit(stage="reading", message="decoding", tokens=n)
        self._patram = rec
        if spec.harness:
            self._harness = Harness.from_parts(rt, rec, patram_config(), spec.device)  # type: ignore[arg-type]

    def warm_up(self) -> None:
        """Load the weights now instead of on the first read (Patram: starts the worker)."""
        self.load()
        rec = self._patram or (self._harness.recognizer if self._harness else None)
        if rec is not None:
            self._emit(stage="loading", message="model weights")
            rec.backend  # noqa: B018  (loads)

    def close(self) -> None:
        """Release the models (stops Patram's worker) and persist the read cache."""
        if self._harness is not None:
            self._harness.close()
        if self._patram is not None:
            self._patram.close()
        self._harness = self._patram = None
        release_memory()

    def __enter__(self) -> OCR:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def cancel(self) -> None:
        """Cancel the read in progress: ``read`` raises ``ReadCancelled`` within a few tokens."""
        self._cancel.set()
        if self._patram is not None:
            self._patram.worker.cancel()

    # -- reading ------------------------------------------------------------------------------------------------ #
    def read(self, image: ImageInput, *, script: str | None = None, name: str | None = None) -> PageResult:
        """Read one page. ``script``: the page's script if not Devanagari (``beng``, ``guru``, ``gujr``, ``orya``;
        harness modes only)."""
        with self._lock:
            self._cancel.clear()
            self.load()
            t = time.time()
            try:
                if self.spec.engine == "patram" and not self.spec.harness:
                    page = self._read_patram_page(image, name)
                else:
                    assert self._harness is not None
                    cfg = self._harness.config.replace(script=script) if script else None
                    self._emit(stage="reading", message="layout and blocks" if self.spec.engine == "bodhan" else "whole page")
                    page = self._harness.read(image, config=cfg, name=name)
            except ReadCancelled:
                self._emit(stage="cancelled")
                raise
            finally:
                self.cache.flush()
            self._emit(stage="done", message=f"{time.time() - t:.0f}s")
            return page

    def _read_patram_page(self, image: ImageInput, name: str | None) -> PageResult:
        """Patram without the harness: one whole-page read, its text as is."""
        from .patram import PAGE_MAX_NEW, PAGE_PROMPT

        t = time.time()
        img, default_name = load_image(image)
        self._emit(stage="reading", message="whole page")
        rec = self._patram.read([(img, PAGE_PROMPT)], max_new=[PAGE_MAX_NEW])[0]
        trace = {
            "mode": "whole_page",
            "pieces": [
                {k: rec.get(k) for k in ("ntok", "lp", "hit", "loop", "sec", "cached", "mem_stop", "stopped_at") if k in rec}
            ],
        }
        return PageResult(
            image=name or default_name,
            width=img.width,
            height=img.height,
            text=rec["text"],
            blocks=[],
            config=HarnessConfig.plain(),
            flags={
                "page_read": "stopped: "
                + ("looped" if rec.get("loop") else "memory limit" if rec.get("mem_stop") else "token cap")
            }
            if rec["hit"]
            else {},
            harvested_dates={},
            recognizer_seconds=float(rec.get("sec") or 0.0),
            wall_seconds=time.time() - t,
            page_read=trace,
        )

    def describe(self) -> dict[str, Any]:
        return self.spec.to_dict()
