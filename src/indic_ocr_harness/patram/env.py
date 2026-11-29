"""The Patram worker's Python environment: where it lives, creating it, and checking it.

Layout under the data directory (``INDIC_OCR_HARNESS_HOME``, default ``~/.cache/indic-ocr-harness``):

    envs/patram/            the venv (pinned requirements.txt)
    envs/patram/stamp.json  hash of the requirements it was built from
    envs/patram-pkg/        a symlink to this package, put on the worker's PYTHONPATH
    int8/patram-<rev>/      the int8 checkpoint (see model.py)

The worker imports the harness through ``patram-pkg``, not through an installed copy, so it always runs the same
code as the main process. ``INDIC_OCR_PATRAM_PYTHON`` points to an interpreter you manage yourself instead; that
environment must satisfy requirements.txt.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from ..errors import HarnessError

log = logging.getLogger(__name__)

PYTHON_ENV = "INDIC_OCR_PATRAM_PYTHON"
HOME_ENV = "INDIC_OCR_HARNESS_HOME"
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"


class EnvironmentSetupError(HarnessError):
    """The Patram worker environment is missing, out of date or broken."""


def data_dir() -> Path:
    return Path(os.environ.get(HOME_ENV) or Path.home() / ".cache" / "indic-ocr-harness").expanduser()


def requirements_file() -> Path:
    return Path(__file__).with_name("requirements.txt")


def requirements_hash() -> str:
    return hashlib.sha1(requirements_file().read_bytes()).hexdigest()[:12]


def env_dir() -> Path:
    return data_dir() / "envs" / "patram"


def _venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def package_shim() -> Path:
    """A directory holding only a symlink ``indic_ocr_harness`` -> this package; it goes on the worker's PYTHONPATH.
    Recreated when the package moves (a reinstall, another checkout)."""
    shim = data_dir() / "envs" / "patram-pkg"
    link = shim / "indic_ocr_harness"
    target = Path(__file__).resolve().parent.parent
    if link.is_symlink() and link.resolve() == target:
        return shim
    shim.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(target, target_is_directory=True)
    return shim


def worker_python() -> Path:
    """The interpreter for the worker: ``INDIC_OCR_PATRAM_PYTHON``, else the managed venv if it is current."""
    override = os.environ.get(PYTHON_ENV)
    if override:
        p = Path(override).expanduser()
        if not p.exists():
            raise EnvironmentSetupError(f"{PYTHON_ENV}={override} does not exist")
        return p
    py = _venv_python(env_dir())
    if not py.exists():
        raise EnvironmentSetupError("the Patram environment is not set up: run `indic-ocr-harness setup patram`")
    try:
        stamp = json.loads((env_dir() / "stamp.json").read_text())
    except (OSError, ValueError):
        stamp = {}
    if stamp.get("requirements") != requirements_hash():
        raise EnvironmentSetupError(
            "the Patram environment was built from other requirements: run `indic-ocr-harness setup patram --force`"
        )
    return py


def worker_env() -> dict[str, str]:
    """Environment variables for the worker: ours, with PYTHONPATH replaced by the package shim (nothing from the
    main environment's site-packages leaks in)."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP")}
    env["PYTHONPATH"] = str(package_shim())
    env["PYTHONNOUSERSITE"] = "1"
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    return env


def check(python: Path | None = None, timeout: float = 300) -> dict[str, str]:
    """Import the worker's model code in its environment and return its versions; raises if that fails."""
    py = python or worker_python()
    r = subprocess.run(
        [str(py), "-m", "indic_ocr_harness.patram.worker", "--check"],
        env=worker_env(),
        cwd=str(data_dir()),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if r.returncode != 0:
        tail = "\n".join((r.stderr or r.stdout).strip().splitlines()[-15:])
        raise EnvironmentSetupError(f"the Patram environment at {py} does not work:\n{tail}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def setup(force: bool = False, python: str | None = None, log_fn: Callable[[str], None] = print) -> Path:
    """Create (or rebuild with ``force``) the managed venv and install requirements.txt; returns its interpreter.

    Uses ``uv`` when it is on PATH (much faster), else ``venv`` and ``pip``. On Linux, torch comes from the CPU wheel
    index (the default index serves the much larger CUDA build).
    """
    venv = env_dir()
    py = _venv_python(venv)
    stamp = venv / "stamp.json"
    if not force and py.exists() and stamp.exists():
        try:
            if json.loads(stamp.read_text()).get("requirements") == requirements_hash():
                log_fn(f"Patram environment is up to date: {venv}")
                return py
        except ValueError:
            pass
    if venv.exists():
        log_fn(f"removing {venv}")
        shutil.rmtree(venv)
    venv.parent.mkdir(parents=True, exist_ok=True)
    base = python or sys.executable
    uv = shutil.which("uv")
    extra = ["--extra-index-url", TORCH_CPU_INDEX] if platform.system() == "Linux" else []

    def run(cmd: list[str]) -> None:
        log_fn("$ " + " ".join(cmd))
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise EnvironmentSetupError(f"{cmd[0]} failed:\n" + "\n".join((r.stderr or r.stdout).strip().splitlines()[-20:]))

    if uv:
        run([uv, "venv", "--quiet", "--python", base, str(venv)])
        idx = ["--index-strategy", "unsafe-best-match", *extra] if extra else []
        run([uv, "pip", "install", "--quiet", "--python", str(py), *idx, "-r", str(requirements_file())])
    else:
        run([base, "-m", "venv", str(venv)])
        run([str(py), "-m", "pip", "install", "--quiet", "--upgrade", "pip"])
        run([str(py), "-m", "pip", "install", "--quiet", *extra, "-r", str(requirements_file())])
    versions = check(py)
    stamp.write_text(json.dumps({"requirements": requirements_hash(), **versions}, indent=1))
    log_fn(f"Patram environment ready: {venv} (transformers {versions['transformers']}, torch {versions['torch']})")
    return py


def status() -> dict[str, object]:
    """What is set up, without starting anything heavy (for the app's health endpoint)."""
    try:
        py = worker_python()
        return {"ready": True, "python": str(py)}
    except EnvironmentSetupError as e:
        return {"ready": False, "reason": str(e)}
