import pytest
import torch
from torch import nn

from indic_ocr_harness import quant
from indic_ocr_harness.quant import Int8Linear, quantize_linears, quantize_weight


def test_quantize_weight_is_per_channel_and_bounded():
    torch.manual_seed(0)
    w = torch.randn(300, 70) * torch.linspace(0.01, 5, 300)[:, None]  # very different row scales
    q, s = quantize_weight(w)
    assert q.dtype == torch.int8 and s.dtype == torch.bfloat16 and s.shape == (300,)
    assert int(q.abs().max()) == 127  # every row uses the full range
    err = (q.float() * s.float()[:, None] - w).abs().max(1).values / w.abs().max(1).values
    assert float(err.max()) < 0.01  # half a step of 1/127, plus bf16 rounding of the scale


def test_quantize_weight_handles_zero_rows_and_rejects_non_matrices():
    q, s = quantize_weight(torch.zeros(4, 8))
    assert int(q.abs().max()) == 0 and torch.isfinite(s.float()).all()
    with pytest.raises(ValueError):
        quantize_weight(torch.zeros(3))


@pytest.mark.parametrize("rows", [1, 3, 16, 17, 64])  # both sides of the decode/prefill split
@pytest.mark.parametrize("bias", [False, True])
def test_int8_linear_matches_the_float_layer(rows, bias):
    torch.manual_seed(rows)
    lin = nn.Linear(96, 40, bias=bias)
    q = Int8Linear.from_linear(lin)
    x = torch.randn(2, rows, 96)
    with torch.no_grad():
        ref = lin(x)
        y = q(x)
    assert y.shape == ref.shape and y.dtype == x.dtype
    assert float((y - ref).norm() / ref.norm()) < 0.02


def test_int8_linear_without_the_kernel_dequantises(monkeypatch):
    torch.manual_seed(1)
    lin = nn.Linear(64, 5000)
    q = Int8Linear.from_linear(lin)
    x = torch.randn(3, 64)
    monkeypatch.setitem(quant._kernel_ok, "cpu", False)
    a = q(x)
    monkeypatch.setitem(quant._kernel_ok, "cpu", True)
    b = q(x)
    assert float((a - b).abs().max()) < 0.05
    with torch.no_grad():
        ref = lin(x)
    assert float((a - ref).norm() / ref.norm()) < 0.02


def test_int8_linear_state_dict_roundtrip():
    lin = nn.Linear(16, 8)
    q = Int8Linear.from_linear(lin)
    sd = q.state_dict()
    assert set(sd) == {"q", "s", "bias"}
    q2 = Int8Linear(sd["q"], sd["s"], sd["bias"])
    x = torch.randn(4, 16)
    assert torch.equal(q(x), q2(x))
    with pytest.raises(ValueError):
        Int8Linear(sd["q"].float(), sd["s"])


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(50, 16)
        self.body = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 16))
        self.vision = nn.Linear(16, 16)
        self.head = nn.Linear(16, 50, bias=False)
        self.head.weight = self.embed.weight  # tied

    def forward(self, ids):
        return self.head(self.vision(self.body(self.embed(ids))))


def test_quantize_linears_selects_and_skips_tied_weights():
    torch.manual_seed(2)
    m = Tiny().eval()
    ids = torch.randint(0, 50, (2, 7))
    with torch.no_grad():
        ref = m(ids)
    info = quantize_linears(m, lambda name, _: name != "vision")
    assert info == {"layers": 2, "params": 16 * 32 + 32 * 16}
    assert isinstance(m.body[0], Int8Linear) and isinstance(m.body[2], Int8Linear)
    assert isinstance(m.vision, nn.Linear) and isinstance(m.head, nn.Linear)  # not selected / tied
    assert m.head.weight is m.embed.weight
    with torch.no_grad():
        out = m(ids)
    assert float((out - ref).norm() / ref.norm()) < 0.03
