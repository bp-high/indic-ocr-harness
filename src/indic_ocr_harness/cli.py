"""Command line: ``indic-ocr-harness read | setup | prepare | doctor | app | download | show-config``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import __version__
from .config import HarnessConfig
from .model.bodhan import ATTRIBUTION, DEFAULT_REPO, PINNED_REVISION

log = logging.getLogger("indic_ocr_harness")

BODHAN_PRECISIONS = ("float32", "bfloat16", "float16", "int8", "checkpoint")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="indic-ocr-harness",
        description="OCR harness around the open-weights Bodhan indic-ocr model, and BharatGen's Patram 1.5.",
        epilog=ATTRIBUTION,
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-v", "--verbose", action="count", default=0, help="-v: progress, -vv: every recognizer batch")

    models = argparse.ArgumentParser(add_help=False)
    models.add_argument(
        "--model", default=None, help=f"Bodhan snapshot directory or Hugging Face repo (default {DEFAULT_REPO})"
    )
    models.add_argument("--revision", default=PINNED_REVISION, help="Bodhan snapshot revision (default: the pinned one)")
    models.add_argument("--patram-model", default=None, help="Patram snapshot directory or Hugging Face repo")
    models.add_argument("--model-cache-dir", default=None, help="Hugging Face cache directory")

    r = sub.add_parser("read", parents=[common, models], help="read page images")
    r.add_argument("images", nargs="+", type=Path, help="page images")
    r.add_argument("--engine", choices=["bodhan", "patram"], default="bodhan", help="the OCR model (default bodhan)")
    r.add_argument(
        "--plain",
        "--no-harness",
        dest="plain",
        action="store_true",
        help="harness off: Bodhan's model card pipeline, or one whole-page read with Patram",
    )
    r.add_argument("--script", default=None, help="the pages' script, if not Devanagari (beng, guru, gujr, orya)")
    r.add_argument("--device", default="cpu", help="cpu (validated), mps or cuda (experimental)")
    r.add_argument(
        "--precision", default=None, help="bodhan: float32 (default), bfloat16, int8; patram: int8 (default), bfloat16"
    )
    r.add_argument("--dtype", default=None, choices=BODHAN_PRECISIONS, help="Bodhan recognizer dtype (same as --precision)")
    r.add_argument("--no-loop-stop", action="store_true", help="Bodhan: let looping reads run to the token cap")
    r.add_argument("--solo-retry", action="store_true", help="Bodhan: re-read alone a batched read that hit the cap or looped")
    r.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    r.add_argument("--cache", type=Path, default=None, help="read cache (.json); makes runs resumable")
    out = r.add_mutually_exclusive_group()
    out.add_argument("--out", type=Path, default=None, help="write all pages to one JSON file {page id: record}; resumes")
    out.add_argument("--out-dir", type=Path, default=None, help="write <page id>.md and <page id>.json per page")

    s = sub.add_parser("setup", parents=[common], help="create the Patram worker's Python environment")
    s.add_argument("what", choices=["patram"])
    s.add_argument("--force", action="store_true", help="rebuild it even if it is up to date")
    s.add_argument("--python", default=None, help="base interpreter for the venv (default: this one)")

    pr = sub.add_parser("prepare", parents=[common, models], help="download a model and build its int8 weights now")
    pr.add_argument("engine", choices=["bodhan", "patram"])
    pr.add_argument("--precision", default=None, help="as for read")
    pr.add_argument("--threads", type=int, default=None)

    sub.add_parser("doctor", parents=[common], help="check the installation: versions, environments, memory")

    a = sub.add_parser("app", parents=[common], help="the local web app for trying the models on your pages")
    a.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1: this computer only)")
    a.add_argument("--port", type=int, default=8000)
    a.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    a.add_argument("--data-dir", type=Path, default=None, help="where uploads and results are kept (default: the data dir)")

    sub.add_parser("show-config", help="print the default config as JSON")

    d = sub.add_parser("download", parents=[common, models], help="download a model snapshot (gated: accept its terms first)")
    d.add_argument("engine", nargs="?", choices=["bodhan", "patram"], default="bodhan")
    return p


def _logging(verbose: int) -> None:
    level = logging.WARNING if not verbose else logging.INFO if verbose == 1 else logging.DEBUG
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)


def _cmd_show_config(args: argparse.Namespace) -> int:
    print(json.dumps(HarnessConfig().describe(), indent=1))
    return 0


def _cmd_download(args: argparse.Namespace) -> int:
    if args.engine == "patram":
        from .engines import resolve_patram_snapshot

        print(resolve_patram_snapshot(args.patram_model, cache_dir=args.model_cache_dir))
        return 0
    from .model.bodhan import resolve_snapshot

    print(resolve_snapshot(args.model, revision=args.revision, cache_dir=args.model_cache_dir))
    return 0


def _cmd_setup(args: argparse.Namespace) -> int:
    from .patram import env

    env.setup(force=args.force, python=args.python, log_fn=lambda m: print(m, file=sys.stderr, flush=True))
    return 0


def _cmd_prepare(args: argparse.Namespace) -> int:
    from .engines import OCR

    def show(e: dict[str, Any]) -> None:
        if e.get("message"):
            print(f"[{e.get('stage')}] {e['message']}", file=sys.stderr, flush=True)

    with OCR(
        args.engine,
        harness=False,
        precision=args.precision,
        threads=args.threads,
        bodhan_model=args.model,
        patram_model=args.patram_model,
        model_cache_dir=args.model_cache_dir,
        on_event=show,
    ) as ocr:
        ocr.warm_up()
        print(json.dumps({"ready": ocr.describe(), "load": getattr(ocr._patram, "load_info", None)}, indent=1))
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    print(json.dumps(doctor(), indent=1))
    return 0


def doctor() -> dict[str, Any]:
    """What is installed and ready, without loading a model."""
    import platform

    from .patram import env

    info: dict[str, Any] = {"harness": __version__, "python": platform.python_version(), "platform": platform.platform()}
    try:
        import torch
        import transformers

        info["torch"] = torch.__version__
        info["transformers"] = transformers.__version__
        info["devices"] = (
            ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + (["cuda"] if torch.cuda.is_available() else [])
        )
    except ImportError as e:
        info["torch"] = f"missing ({e})"
    try:
        import psutil

        vm = psutil.virtual_memory()
        info["memory_gb"] = {"total": round(vm.total / 1e9, 1), "available": round(vm.available / 1e9, 1)}
    except ImportError:
        pass
    info["data_dir"] = str(env.data_dir())
    info["patram_env"] = env.status()
    if info["patram_env"].get("ready"):
        try:
            info["patram_env"]["versions"] = env.check()
        except env.EnvironmentSetupError as e:
            info["patram_env"] = {"ready": False, "reason": str(e)}
    int8 = env.data_dir() / "int8"
    info["patram_int8_caches"] = sorted(p.name for p in int8.iterdir()) if int8.is_dir() else []
    return info


def _cmd_app(args: argparse.Namespace) -> int:
    from .app.server import serve

    return serve(host=args.host, port=args.port, open_browser=not args.no_browser, data_dir=args.data_dir)


def _pages(args: argparse.Namespace) -> tuple[list[tuple[str, Path]], dict[str, Any]] | None:
    done: dict[str, Any] = {}
    if args.out and args.out.exists():
        done = json.loads(args.out.read_text(encoding="utf-8"))
    ids = [img.stem for img in args.images]
    if len(set(ids)) != len(ids):
        log.error("page ids (file stems) must be unique")
        return None
    todo = [(i, img) for i, img in zip(ids, args.images, strict=True) if i not in done]
    if len(todo) < len(ids):
        log.warning("%d of %d pages already in %s", len(ids) - len(todo), len(ids), args.out)
    return todo, done


def _write_pages(
    args: argparse.Namespace, todo: list[tuple[str, Path]], done: dict[str, Any], read: Callable[[Path], Any]
) -> int:
    failed = 0
    for pid, img in todo:
        try:
            page = read(img)
        except Exception:
            log.exception("%s failed", img)
            failed += 1
            continue
        log.info("%s: %.0fs wall, %.0fs recognizer", pid, page.wall_seconds, page.recognizer_seconds)
        if args.out:
            done[pid] = page.to_record()
            args.out.parent.mkdir(parents=True, exist_ok=True)
            tmp = args.out.with_name(args.out.name + ".tmp")
            tmp.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(args.out)
        elif args.out_dir:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            (args.out_dir / f"{pid}.md").write_text(page.text + "\n", encoding="utf-8")
            (args.out_dir / f"{pid}.json").write_text(page.to_json(indent=1), encoding="utf-8")
        else:
            if len(todo) > 1:
                print(f"<!-- page: {pid} -->")
            print(page.text)
            sys.stdout.flush()
    return 1 if failed else 0


def _cmd_read(args: argparse.Namespace) -> int:
    pages = _pages(args)
    if pages is None:
        return 2
    todo, done = pages
    if args.engine == "patram":
        return _read_patram(args, todo, done)
    from .api import Harness

    if args.precision and args.dtype and args.precision != args.dtype:
        log.error("--precision and --dtype disagree")
        return 2
    dtype = args.precision or args.dtype or "float32"
    if dtype not in BODHAN_PRECISIONS:
        log.error("Bodhan precision must be one of %s", ", ".join(BODHAN_PRECISIONS))
        return 2
    cfg = HarnessConfig.plain() if args.plain else HarnessConfig()
    if args.script:
        cfg = cfg.replace(script=args.script)
    with Harness(
        cfg,
        model=args.model,
        revision=args.revision,
        model_cache_dir=args.model_cache_dir,
        device=args.device,
        dtype=None if dtype == "checkpoint" else dtype,
        loop_stop=not args.no_loop_stop,
        solo_retry=args.solo_retry,
        cache=args.cache,
        num_threads=args.threads,
    ) as h:
        return _write_pages(args, todo, done, h.read)


def _read_patram(args: argparse.Namespace, todo: list[tuple[str, Path]], done: dict[str, Any]) -> int:
    from .engines import OCR

    ignored = [
        f for f, on in (("--dtype", args.dtype), ("--no-loop-stop", args.no_loop_stop), ("--solo-retry", args.solo_retry)) if on
    ]
    if ignored:
        log.error("%s apply to Bodhan only", ", ".join(ignored))
        return 2

    def show(e: dict[str, Any]) -> None:
        if e.get("message"):
            log.info("[%s] %s", e.get("stage"), e["message"])

    with OCR(
        "patram",
        harness=not args.plain,
        precision=args.precision,
        device=args.device,
        threads=args.threads,
        bodhan_model=args.model,
        patram_model=args.patram_model,
        model_cache_dir=args.model_cache_dir,
        cache=args.cache,
        on_event=show,
    ) as ocr:
        return _write_pages(args, todo, done, lambda img: ocr.read(img, script=args.script))


COMMANDS: dict[str, Callable[[argparse.Namespace], int]] = {
    "read": _cmd_read,
    "setup": _cmd_setup,
    "prepare": _cmd_prepare,
    "doctor": _cmd_doctor,
    "app": _cmd_app,
    "show-config": _cmd_show_config,
    "download": _cmd_download,
}


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    _logging(getattr(args, "verbose", 0))
    from .errors import HarnessError

    try:
        return COMMANDS[args.cmd](args)
    except HarnessError as e:
        log.error("%s", e)
        return 1
    except ValueError as e:  # bad option values (e.g. a precision the engine does not have)
        log.error("%s", e)
        return 2


if __name__ == "__main__":
    sys.exit(main())
