"""Command line (no model needed)."""

import json

import pytest

from indic_ocr_harness import HarnessConfig, __version__
from indic_ocr_harness.cli import main


def test_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0 and __version__ in capsys.readouterr().out


def test_show_config(capsys):
    assert main(["show-config"]) == 0
    assert json.loads(capsys.readouterr().out) == HarnessConfig().describe()


def test_read_reports_a_missing_snapshot(tmp_path, caplog):
    img = tmp_path / "p.png"
    img.write_bytes(b"")
    assert main(["read", str(img), "--model", str(tmp_path / "nope")]) == 1
    assert "no snapshot directory" in caplog.text


def test_read_rejects_unknown_option(tmp_path):
    with pytest.raises(SystemExit) as e:
        main(["read", str(tmp_path / "p.png"), "--no-such-option"])
    assert e.value.code == 2


@pytest.fixture
def home(tmp_path, monkeypatch):
    from indic_ocr_harness.patram import env

    monkeypatch.setenv(env.HOME_ENV, str(tmp_path / "home"))
    monkeypatch.delenv(env.PYTHON_ENV, raising=False)
    return tmp_path / "home"


def test_doctor_reports_without_loading_models(home, capsys):
    assert main(["doctor"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["harness"] == __version__ and "cpu" in info["devices"]
    assert info["patram_env"]["ready"] is False and "setup patram" in info["patram_env"]["reason"]
    assert info["data_dir"] == str(home) and info["patram_int8_caches"] == []


def test_setup_is_a_no_op_when_the_env_is_current(home, capsys):
    import os
    import sys

    from indic_ocr_harness.patram import env

    py = env.env_dir() / "bin" / "python"
    py.parent.mkdir(parents=True)
    os.symlink(sys.executable, py)
    (env.env_dir() / "stamp.json").write_text(json.dumps({"requirements": env.requirements_hash()}))
    assert main(["setup", "patram"]) == 0
    assert "up to date" in capsys.readouterr().err
    assert env.worker_python() == py


@pytest.mark.parametrize(
    "argv, code, message",
    [
        (["--engine", "patram", "--dtype", "float32"], 2, "apply to Bodhan only"),
        (["--engine", "patram", "--solo-retry"], 2, "apply to Bodhan only"),
        (["--precision", "int4"], 2, "precision must be one of"),
        (["--precision", "int8", "--dtype", "float32"], 2, "disagree"),
        (["--engine", "patram", "--precision", "float32", "--no-harness", "--patram-model", "/nope"], 2, "precision"),
        (["--engine", "patram", "--no-harness", "--patram-model", "/nope"], 1, "no Patram snapshot directory"),
    ],
)
def test_read_option_errors(home, tmp_path, caplog, argv, code, message):
    img = tmp_path / "p.png"
    img.write_bytes(b"")
    assert main(["read", str(img), *argv]) == code
    assert message in caplog.text


def test_read_refuses_duplicate_page_ids(tmp_path, caplog):
    a, b = tmp_path / "x" / "p.png", tmp_path / "y" / "p.png"
    assert main(["read", str(a), str(b)]) == 2
    assert "unique" in caplog.text


def test_prepare_reports_a_missing_snapshot(home, caplog):
    assert main(["prepare", "patram", "--patram-model", "/nope"]) == 1
    assert "no Patram snapshot directory" in caplog.text
