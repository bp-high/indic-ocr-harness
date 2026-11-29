"""int8 weight-only quantisation of linear layers.

One scale per output channel, symmetric: ``s = max|w_row| / 127``, ``q = round(w / s)`` clamped to [-127, 127]. Only
the weights are int8; activations stay in the compute dtype (bf16 by default). Decoding matmuls (at most
``DECODE_ROWS`` rows) use torch's int8 weight-only kernel where the device has one. Larger matmuls (prefill), and
every matmul on a device without the kernel, dequantise the weight in chunks.

This module imports only torch, so the main process and the Patram worker (another environment) share it.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from typing import Any

import torch
from torch import nn

log = logging.getLogger(__name__)

SCHEME = "int8-absmax-per-channel-v1"
"""Changes whenever the stored format or the rounding changes; a cached int8 checkpoint with another scheme is rebuilt."""
DECODE_ROWS = 16
_ROW_CHUNK = 2048
_kernel_ok: dict[str, bool] = {}


def quantize_weight(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(int8 q [out, in], bf16 scale [out]) of a 2-D weight. Row chunks keep the float32 temporaries small."""
    if w.dim() != 2:
        raise ValueError(f"expected a 2-D weight, got shape {tuple(w.shape)}")
    q = torch.empty(w.shape, dtype=torch.int8, device=w.device)
    s = torch.empty(w.shape[0], dtype=torch.float32, device=w.device)
    for r in range(0, w.shape[0], _ROW_CHUNK):
        wf = w[r : r + _ROW_CHUNK].float()
        sr = (wf.abs().amax(1) / 127).clamp(min=1e-12)
        s[r : r + _ROW_CHUNK] = sr
        q[r : r + _ROW_CHUNK] = torch.round(wf / sr[:, None]).clamp(-127, 127).to(torch.int8)
    return q, s.to(torch.bfloat16)


def _kernel_works(device: torch.device) -> bool:
    """Whether ``torch._weight_int8pack_mm`` runs on this device type (checked once, on a tiny matmul)."""
    key = device.type
    if key not in _kernel_ok:
        try:
            x = torch.randn(2, 64, dtype=torch.bfloat16, device=device)
            q = torch.randint(-127, 127, (32, 64), dtype=torch.int8, device=device)
            s = torch.rand(32, dtype=torch.bfloat16, device=device) + 0.5
            y = torch._weight_int8pack_mm(x, q, s)
            ref = (x.float() @ (q.float() * s.float()[:, None]).T).to(torch.bfloat16)
            _kernel_ok[key] = bool(torch.allclose(y.float(), ref.float(), rtol=5e-2, atol=5e-1))
        except (RuntimeError, NotImplementedError, AttributeError) as e:
            log.info("int8 kernel unavailable on %s (%s); dequantising instead", key, type(e).__name__)
            _kernel_ok[key] = False
    return _kernel_ok[key]


class Int8Linear(nn.Module):
    """``y = x @ (q * s)^T + b`` with ``q`` int8 [out, in], ``s`` bf16 [out], optional bias.

    ``q``, ``s`` and the bias are buffers, so ``.to(device)`` moves them and ``state_dict()`` stores them (as
    ``<name>.q``, ``<name>.s``, ``<name>.bias``).
    """

    def __init__(
        self, q: torch.Tensor, s: torch.Tensor, bias: torch.Tensor | None = None, compute_dtype: torch.dtype = torch.bfloat16
    ) -> None:
        super().__init__()
        if q.dtype != torch.int8 or q.dim() != 2 or s.shape != (q.shape[0],):
            raise ValueError("q must be int8 [out, in] and s [out]")
        self.register_buffer("q", q)
        self.register_buffer("s", s.to(torch.bfloat16))
        self.register_buffer("bias", None if bias is None else bias.detach().to(compute_dtype))
        self.in_features, self.out_features = q.shape[1], q.shape[0]
        self.compute_dtype = compute_dtype

    @classmethod
    def from_linear(cls, linear: nn.Linear, compute_dtype: torch.dtype = torch.bfloat16) -> Int8Linear:
        q, s = quantize_weight(linear.weight.detach())
        return cls(q, s, linear.bias, compute_dtype)

    @classmethod
    def from_weight(
        cls, w: torch.Tensor, bias: torch.Tensor | None = None, compute_dtype: torch.dtype = torch.bfloat16
    ) -> Int8Linear:
        q, s = quantize_weight(w)
        return cls(q, s, bias, compute_dtype)

    def dequantized(self) -> torch.Tensor:
        """The bf16 weight this layer computes with (for checks; allocates the full weight)."""
        return self.q.to(torch.bfloat16) * self.s[:, None]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x2 = x.reshape(-1, shape[-1]).to(self.compute_dtype)
        if x2.shape[0] <= DECODE_ROWS and self.compute_dtype == torch.bfloat16 and _kernel_works(x2.device):
            y = torch._weight_int8pack_mm(x2.contiguous(), self.q, self.s)
        else:
            # The scale is applied after the matmul, as the benchmarked loader did, so outputs match it bit for bit.
            y = (x2 @ self.q.to(self.compute_dtype).T) * self.s.to(self.compute_dtype)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*shape[:-1], self.out_features).to(x.dtype)

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, bias={self.bias is not None}, int8 weight-only"


def set_module(model: nn.Module, name: str, value: nn.Module) -> None:
    """Replace the submodule at dotted path ``name``."""
    parent, _, leaf = name.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, leaf, value)


def linears(model: nn.Module, select: Callable[[str, nn.Linear], bool]) -> Iterator[tuple[str, nn.Linear]]:
    """(name, module) of every ``nn.Linear`` the predicate selects (materialised as a list first)."""
    return iter([(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear) and select(n, m)])


def quantize_linears(
    model: nn.Module, select: Callable[[str, nn.Linear], bool], compute_dtype: torch.dtype = torch.bfloat16
) -> dict[str, Any]:
    """Replace the selected ``nn.Linear`` layers by ``Int8Linear`` in place. Tied weights are never selected
    (quantising one side of a tie would silently untie it).

    Returns ``{"layers": n, "params": quantised parameter count}``.
    """
    tied = {id(p) for p in _tied_parameters(model)}
    n = params = 0
    for name, lin in linears(model, select):
        if id(lin.weight) in tied:
            log.debug("skip %s: weight is tied", name)
            continue
        set_module(model, name, Int8Linear.from_linear(lin, compute_dtype))
        n += 1
        params += lin.weight.numel()
    return {"layers": n, "params": params}


def _tied_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Parameters owned by more than one module (e.g. a head tied to the input embedding)."""
    owners: dict[int, tuple[nn.Parameter, int]] = {}
    for _, mod in model.named_modules(remove_duplicate=False):
        for p in mod.parameters(recurse=False):
            owners[id(p)] = (p, owners.get(id(p), (p, 0))[1] + 1)
    return [p for p, n in owners.values() if n > 1]
