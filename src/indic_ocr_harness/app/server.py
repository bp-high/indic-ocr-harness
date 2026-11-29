"""The local web app: ``indic-ocr-harness app`` (needs the ``[app]`` extra: FastAPI, uvicorn, python-multipart).

Serves a one-page UI and a small JSON API on 127.0.0.1. Models and settings come from the environment:

- ``HF_TOKEN``: Hugging Face token for the gated repositories (or ``hf auth login``);
- ``INDIC_OCR_BODHAN_MODEL`` / ``INDIC_OCR_PATRAM_MODEL``: local snapshot directories instead of downloads;
- ``INDIC_OCR_THREADS``: torch CPU threads;
- ``INDIC_OCR_HARNESS_HOME``: the data directory (uploads, results, int8 weights, the Patram environment).
"""

# No ``from __future__ import annotations`` here: FastAPI resolves the endpoint annotations, and FastAPI's names are
# imported inside create_app (the module must import without the [app] extra).
import contextlib
import io
import ipaddress
import logging
import os
import threading
import webbrowser
from importlib import resources
from pathlib import Path
from typing import Any

from .. import __version__
from ..engines import ENGINES, PRECISIONS, EngineSpec
from ..model.bodhan import ATTRIBUTION as BODHAN_ATTRIBUTION
from ..patram import ATTRIBUTION as PATRAM_ATTRIBUTION
from .jobs import SCRIPTS, JobManager

log = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 40 * 1024 * 1024
MAX_PIXELS = 80_000_000
IMAGE_SUFFIX = {"JPEG": ".jpg", "PNG": ".png", "TIFF": ".tif", "WEBP": ".webp", "BMP": ".bmp"}
LICENSE_NOTE = (
    "Runs the models on this computer. Bodhan is under the Bodhan AI Open Model License: making it available to others "
    "over a network counts as Hosting and needs Bodhan AI's written approval."
)


def default_engine_factory(threads: int | None = None) -> Any:
    from ..engines import OCR

    def make(spec: EngineSpec, on_event: Any) -> OCR:
        return OCR(
            spec.engine,
            harness=spec.harness,
            precision=spec.precision,
            device=spec.device,
            threads=threads,
            bodhan_model=os.environ.get("INDIC_OCR_BODHAN_MODEL") or None,
            patram_model=os.environ.get("INDIC_OCR_PATRAM_MODEL") or None,
            on_event=on_event,
        )

    return make


def validate_image(data: bytes) -> str:
    """The upload's file suffix, if it is an image the models can read; raises ValueError otherwise."""
    from PIL import Image, UnidentifiedImageError

    if not data:
        raise ValueError("the file is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(f"the file is larger than {MAX_UPLOAD_BYTES // 2**20} MB")
    limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt = im.format or ""
            w, h = im.size
            im.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as e:
        raise ValueError(f"not a readable image ({type(e).__name__})") from e
    finally:
        Image.MAX_IMAGE_PIXELS = limit
    if fmt not in IMAGE_SUFFIX:
        raise ValueError(f"unsupported image format {fmt or 'unknown'}; use JPEG, PNG, TIFF, WebP or BMP")
    if w * h > MAX_PIXELS or min(w, h) < 16:
        raise ValueError(f"image size {w}x{h} is out of range")
    return IMAGE_SUFFIX[fmt]


def content_disposition(filename: str) -> str:
    """An attachment header for any file name: an ASCII fallback plus the UTF-8 name (RFC 6266 / 5987)."""
    from urllib.parse import quote

    ascii_name = "".join(c if 32 <= ord(c) < 127 and c not in '"\\' else "_" for c in filename)
    return f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(filename)}"


def engine_status() -> dict[str, Any]:
    """Per engine: what is needed and whether it is set up (cheap checks only)."""
    from ..patram import env as patram_env

    tok = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    if not tok:
        try:
            from huggingface_hub import get_token

            tok = bool(get_token())
        except Exception:
            tok = False
    local = {e: Path(os.environ.get(f"INDIC_OCR_{e.upper()}_MODEL") or "/nonexistent").is_dir() for e in ENGINES}
    return {
        "bodhan": {"precisions": PRECISIONS["bodhan"], "ready": True, "local": local["bodhan"]},
        "patram": {"precisions": PRECISIONS["patram"], "local": local["patram"], **patram_env.status()},
        "hf_token": tok,
        "needs_token": not tok and not all(local.values()),
    }


CSRF_HEADER = "X-Indic-OCR"
"""Every request that changes something must carry this header. A web page from another origin cannot add it
without a CORS preflight, which the app never grants, so other sites cannot submit or cancel jobs."""
LOOPBACK_HOSTS = ["127.0.0.1", "localhost", "[::1]", "::1"]


def create_app(manager: JobManager, allowed_hosts: list[str] | None = None) -> Any:
    """The FastAPI app. ``allowed_hosts``: Host header values to accept (default: loopback names only, against DNS
    rebinding); ``["*"]`` accepts any."""
    from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
    from starlette.middleware.trustedhost import TrustedHostMiddleware

    def same_origin(request: Request) -> None:
        if request.headers.get(CSRF_HEADER) != "1":
            raise HTTPException(403, f"missing the {CSRF_HEADER} header")

    @contextlib.asynccontextmanager
    async def lifespan(_: Any) -> Any:
        yield
        manager.shutdown()

    app = FastAPI(title="indic-ocr-harness", version=__version__, docs_url="/api/docs", redoc_url=None, lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts or LOOPBACK_HOSTS)
    guard = [Depends(same_origin)]
    index = resources.files("indic_ocr_harness.app").joinpath("static/index.html").read_text(encoding="utf-8")

    def job_or_404(job_id: str) -> Any:
        job = manager.get(job_id)
        if job is None:
            raise HTTPException(404, "no such job")
        return job

    @app.get("/", response_class=HTMLResponse)
    def home() -> str:
        return index

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "version": __version__,
            "engines": engine_status(),
            "scripts": [s for s in SCRIPTS if s],
            "attribution": [BODHAN_ATTRIBUTION, PATRAM_ATTRIBUTION],
            "license_note": LICENSE_NOTE,
            **manager.state(),
        }

    @app.post("/api/jobs", status_code=201, dependencies=guard)
    async def submit(
        file: UploadFile = File(...),  # noqa: B008  (FastAPI's way to declare an upload)
        engine: str = Form("bodhan"),
        harness: bool = Form(True),
        precision: str = Form(""),
        script: str = Form(""),
        device: str = Form("cpu"),
    ) -> dict[str, Any]:
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        try:
            suffix = validate_image(data)
            if engine not in ENGINES:
                raise ValueError(f"engine must be one of {ENGINES}")
            if device not in ("cpu", "mps", "cuda"):
                raise ValueError("device must be cpu, mps or cuda")
            spec = EngineSpec(engine, harness, precision or None, device)
            name = Path(file.filename or "page").name[:120] or "page"
            job = manager.submit(spec, data, name, suffix, script or None)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        except OverflowError as e:
            raise HTTPException(429, str(e)) from e
        return job.public()

    @app.get("/api/jobs")
    def jobs(limit: int = 50) -> list[dict[str, Any]]:
        return [j.public() for j in manager.list(max(1, min(limit, 200)))]

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str) -> dict[str, Any]:
        return job_or_404(job_id).public()

    @app.get("/api/jobs/{job_id}/result")
    def result(job_id: str, format: str = "json") -> Any:
        job = job_or_404(job_id)
        rec = manager.result(job)
        if rec is None:
            raise HTTPException(409, f"the job is {job.status}")
        stem = Path(job.filename).stem or job.id
        if format == "json":
            return JSONResponse(rec)
        if format in ("md", "txt"):
            return PlainTextResponse(
                rec.get("text", ""),
                media_type="text/markdown; charset=utf-8" if format == "md" else "text/plain; charset=utf-8",
                headers={"Content-Disposition": content_disposition(f"{stem}.{format}")},
            )
        raise HTTPException(422, "format must be json, md or txt")

    @app.get("/api/jobs/{job_id}/image")
    def image(job_id: str) -> Any:
        job = job_or_404(job_id)
        return FileResponse(manager.input_path(job))

    @app.post("/api/jobs/{job_id}/cancel", dependencies=guard)
    def cancel(job_id: str) -> dict[str, Any]:
        job = manager.cancel(job_id)
        if job is None:
            raise HTTPException(404, "no such job")
        return job.public()

    @app.delete("/api/jobs/{job_id}", status_code=204, dependencies=guard)
    def delete(job_id: str) -> None:
        try:
            if not manager.delete(job_id):
                raise HTTPException(404, "no such job")
        except RuntimeError as e:
            raise HTTPException(409, str(e)) from e

    @app.post("/api/engine/unload", dependencies=guard)
    def unload() -> dict[str, Any]:
        if not manager.unload():
            raise HTTPException(409, "a job is running")
        return manager.state()

    return app


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def serve(host: str = "127.0.0.1", port: int = 8000, open_browser: bool = True, data_dir: Path | None = None) -> int:
    try:
        import uvicorn
    except ImportError:
        log.error('the app needs its extra: pip install "indic-ocr-harness[app]"')
        return 1
    from ..patram.env import data_dir as default_data_dir

    root = Path(data_dir) if data_dir else default_data_dir() / "app"
    threads = int(os.environ["INDIC_OCR_THREADS"]) if os.environ.get("INDIC_OCR_THREADS") else None
    manager = JobManager(root / "jobs", default_engine_factory(threads))
    exposed = not _is_loopback(host)
    app = create_app(manager, allowed_hosts=["*"] if exposed else None)
    if exposed:
        log.warning(
            "listening on %s: anyone who can reach this address can use the app (in Docker, publish the port on "
            "127.0.0.1 only, as compose.yaml does). %s",
            host,
            LICENSE_NOTE,
        )
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '::') else host}:{port}/"
    print(f"indic-ocr-harness app on {url}  (Ctrl-C to stop)", flush=True)
    if open_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
    return 0
