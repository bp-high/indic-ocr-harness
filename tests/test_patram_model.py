"""The Patram model module's model-free parts: memory limits, which layers are quantised, the int8 cache file."""

import pytest
import torch

from indic_ocr_harness.patram import model as pm
from indic_ocr_harness.patram.model import _is_quantised, memory_limit_bytes, write_safetensors


def test_memory_limit_from_the_environment(monkeypatch):
    monkeypatch.setenv("INDIC_OCR_PATRAM_MEM_STOP_GB", "6.5")
    assert memory_limit_bytes() == 6_500_000_000
    monkeypatch.delenv("INDIC_OCR_PATRAM_MEM_STOP_GB")
    assert 0 < memory_limit_bytes() <= pm.total_memory_bytes()


def test_low_memory_checks_the_process_and_the_machine(monkeypatch):
    import psutil

    cpu = torch.device("cpu")
    assert pm.low_memory(cpu, limit=1) is True  # this process is over a 1-byte limit
    assert pm.low_memory(cpu, limit=10**15) is False
    vm = psutil.virtual_memory()
    monkeypatch.setattr(psutil, "virtual_memory", lambda: vm._replace(available=100_000_000))
    assert pm.low_memory(cpu, limit=10**15) is True  # the machine is nearly out


@pytest.mark.parametrize(
    "key, quantised",
    [
        ("model.language_model.layers.3.self_attn.qkv_proj.weight", True),
        ("model.language_model.layers.3.mlp.down_proj.weight", True),
        ("model.language_model.layers.3.mlp.up_gate_proj.weight", True),
        ("model.language_model.layers.3.input_layernorm.weight", False),
        ("model.language_model.embed_tokens.weight", False),
        ("lm_head.weight", False),
        ("model.vision_tower.blocks.0.mlp.down_proj.weight", False),  # vision stays bf16
        ("model.adapter.mlp.down_proj.weight", False),
    ],
)
def test_which_tensors_are_quantised(key, quantised):
    assert _is_quantised(key) is quantised


def test_streamed_safetensors_writer_reads_back(tmp_path):
    from safetensors import safe_open

    t = {
        "a.q": torch.randint(-127, 127, (5, 3), dtype=torch.int8),
        "a.s": torch.rand(5).to(torch.bfloat16),
        "b.weight": torch.randn(2, 2, 2),
        "empty": torch.empty(0, dtype=torch.bfloat16),
        "ids": torch.arange(3),
    }
    p = tmp_path / "x.safetensors"
    write_safetensors(p, t, {"scheme": "s"})
    with safe_open(p, framework="pt") as f:
        assert f.metadata() == {"scheme": "s"}
        assert set(f.keys()) == set(t)
        for k, v in t.items():
            assert torch.equal(f.get_tensor(k), v), k
