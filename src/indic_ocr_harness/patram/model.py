"""Patram 1.5 7B in the worker process: loading with an int8 decoder, the local int8 cache, reads and scoring.

Runs only in the Patram worker's environment (transformers 4.57.6, the version Patram's ``trust_remote_code``
modelling was written for).

**Loading.** The decoder's 128 linear layers (qkv, o, up_gate, down: 6.5B of 7.8B parameters) are stored as
``quant.Int8Linear``. The vision tower, adapter, embeddings, norms and head stay bf16, as shipped. On the first load
each official shard is read and quantised tensor by tensor, so peak memory stays near the final ~9 GB instead of
15.6 GB. The result is written to the int8 cache directory and later loads read it directly.

**Reads** are greedy, one image per generate() call, with Patram's chat template. They record what the harness's
gates need: per-token log-prob, top-1 margin and entropy. A read stops early, and is marked as such, when:
- ``loop_stop`` is on and its output already ends in a long loop (the harness's ``loop_tail``); recorded like a loop
  that ran to the cap;
- memory runs low (``mem_stop``: the process passes its limit, or the machine nearly runs out), because the KV
  cache grows 512 KB per token; the read is kept, truncated, and marked ``hit``;
- the client cancels it (``cancel`` event): raises ``Cancelled``.

**Vision release.** The vision tower and adapter (~0.9 GB) are used only in the prefill step. They are freed right
after it, which gives the KV cache room for ~1,800 more tokens, and restored before the next read.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import nn

from ..quant import SCHEME, Int8Linear, set_module
from ..text.loops import loop_tail, looped, trim_loop
from ..text.scripts import ban_chars
from . import snapshot_identity
from .protocol import Cancelled

log = logging.getLogger(__name__)

QUANT_SUFFIXES = (".self_attn.qkv_proj", ".self_attn.o_proj", ".mlp.up_gate_proj", ".mlp.down_proj")
VISION_PREFIXES = ("model.vision_tower.", "model.adapter.")
CACHE_FILE = "model-int8.safetensors"
STAMP_FILE = "int8-stamp.json"
KV_CHUNK = 256
CHECK_EVERY = 16  # tokens between loop / memory checks


# ------------------------------------------------------------------------------------------------------------------ #
# memory
# ------------------------------------------------------------------------------------------------------------------ #
def total_memory_bytes() -> int:
    """Physical memory, or the cgroup limit when that is lower (a Docker container)."""
    import psutil

    total = psutil.virtual_memory().total
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = Path(p).read_text().strip()
        except OSError:
            continue
        if v.isdigit() and 0 < int(v) < total:
            total = int(v)
    return total


def memory_limit_bytes() -> int:
    """Where a read stops: ``INDIC_OCR_PATRAM_MEM_STOP_GB``, else 90% of ``total_memory_bytes()``."""
    gb = os.environ.get("INDIC_OCR_PATRAM_MEM_STOP_GB")
    return int(float(gb) * 1e9) if gb else int(0.9 * total_memory_bytes())


def used_bytes(device: torch.device) -> int:
    """Resident memory of this process, plus what the Apple GPU holds (unified memory) on MPS."""
    import psutil

    used = psutil.Process().memory_info().rss
    if device.type == "mps":
        used += torch.mps.current_allocated_memory()
    return used


def low_memory(device: torch.device, limit: int) -> bool:
    """True when this process passes ``limit``, or the machine has almost no memory left (other processes count
    too): less than 3% of it, or 400 MB, available."""
    import psutil

    if used_bytes(device) > limit:
        return True
    vm = psutil.virtual_memory()
    return vm.available < max(400e6, 0.03 * vm.total)


def _trim_heap() -> None:
    """Return freed heap pages to the OS (glibc keeps them otherwise: ~1.5 GB after loading)."""
    gc.collect()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass  # not glibc (macOS): nothing to do


# ------------------------------------------------------------------------------------------------------------------ #
# KV cache without a reallocation per token
# ------------------------------------------------------------------------------------------------------------------ #
def _chunked_kv_update(self: Any, key_states: torch.Tensor, value_states: torch.Tensor, cache_kwargs: Any = None) -> Any:
    """``DynamicLayer.update`` without a ``torch.cat`` per token. K/V live in a buffer grown ``KV_CHUNK`` tokens at a
    time, and ``self.keys``/``self.values`` are views of it. The values are identical. On long reads the per-token
    reallocation of every layer's K/V fragmented the heap by gigabytes."""
    if not self.is_initialized:
        self.lazy_initialization(key_states)
    t = 0 if self.keys.numel() == 0 else self.keys.shape[-2]
    n = key_states.shape[-2]
    kb = getattr(self, "_kbuf", None)
    if kb is None or t + n > kb.shape[-2] or (t and self.keys.data_ptr() != kb.data_ptr()):
        shape = (*key_states.shape[:-2], t + n + KV_CHUNK, key_states.shape[-1])
        kb, vb = key_states.new_empty(shape), value_states.new_empty(shape)
        if t:
            kb[..., :t, :] = self.keys
            vb[..., :t, :] = self.values
        self._kbuf, self._vbuf = kb, vb
    self._kbuf[..., t : t + n, :] = key_states
    self._vbuf[..., t : t + n, :] = value_states
    self.keys, self.values = self._kbuf[..., : t + n, :], self._vbuf[..., : t + n, :]
    return self.keys, self.values


def _patch_kv_cache() -> None:
    from transformers.cache_utils import DynamicLayer

    DynamicLayer.update = _chunked_kv_update


# ------------------------------------------------------------------------------------------------------------------ #
# the model
# ------------------------------------------------------------------------------------------------------------------ #
_ST_DTYPES = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32", torch.int8: "I8", torch.int64: "I64"}


def write_safetensors(path: Path, tensors: dict[str, torch.Tensor], metadata: dict[str, str] | None = None) -> None:
    """Write a .safetensors file one tensor at a time. ``safetensors.torch.save_file`` may serialise everything in
    memory first, which would double the 8.5 GB checkpoint's footprint right after loading it."""
    import struct

    header: dict[str, object] = {"__metadata__": dict(metadata or {})}
    offset = 0
    order = sorted(tensors)
    for k in order:
        t = tensors[k]
        n = t.numel() * t.element_size()
        header[k] = {"dtype": _ST_DTYPES[t.dtype], "shape": list(t.shape), "data_offsets": [offset, offset + n]}
        offset += n
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)  # the format aligns the data to 8 bytes
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for k in order:
            t = tensors[k].detach().to("cpu").contiguous()
            if t.numel():
                f.write(memoryview(t.reshape(-1).view(torch.uint8).numpy()))


def _put(model: nn.Module, name: str, tensor: torch.Tensor) -> None:
    """Set parameter ``name`` (dotted path) to ``tensor``, as a frozen Parameter."""
    parent, _, leaf = name.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, leaf, nn.Parameter(tensor, requires_grad=False))


def _is_quantised(key: str) -> bool:
    mod = key.rsplit(".", 1)[0]
    return key.endswith(".weight") and ".language_model." in key and mod.endswith(QUANT_SUFFIXES)


class PatramModel:
    """Patram with an int8 decoder, loaded from a snapshot directory, optionally through an int8 cache.

    Args:
        snapshot: the Patram snapshot directory (config, processor, modelling code, safetensors shards).
        int8_cache: directory for the int8 checkpoint (written on first load, read afterwards); None: quantise on
            every load.
        device: ``"cpu"`` (validated), ``"mps"`` or ``"cuda"`` (experimental).
        threads: torch CPU threads.
        quantize: False loads bf16 (15.6 GB; for comparisons on a machine with the memory).
        log_fn: progress messages (the worker forwards them to the client).
    """

    def __init__(
        self,
        snapshot: str | os.PathLike[str],
        int8_cache: str | os.PathLike[str] | None = None,
        device: str = "cpu",
        threads: int | None = None,
        quantize: bool = True,
        log_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.snapshot = Path(snapshot)
        self.int8_cache = Path(int8_cache) if int8_cache else None
        self.device = torch.device(device)
        self.quantize = quantize
        self.log = log_fn or (lambda m: log.info("%s", m))
        if threads:
            torch.set_num_threads(threads)
        self.model: Any = None
        self.processor: Any = None
        self.eos_ids: list[int] = []
        self.mem_limit = memory_limit_bytes()
        self._vision_released = False
        self._vocab: list[str] | None = None
        self._bans: dict[str, torch.Tensor] = {}
        self.info: dict[str, Any] = {}

    # -- loading ------------------------------------------------------------------------------------------------ #
    def load(self) -> dict[str, Any]:
        from transformers import AutoProcessor, GenerationConfig

        t = time.time()
        self.processor = AutoProcessor.from_pretrained(self.snapshot, trust_remote_code=True)
        cache_ok = self.quantize and self._cache_valid()
        model = self._empty_model()
        if cache_ok:
            self.log("loading int8 weights from the local cache")
            self._load_cache(model)
        else:
            self.log("quantising the decoder to int8 (first load; ~10 minutes)" if self.quantize else "loading bf16 weights")
            self._load_snapshot(model)
        _trim_heap()
        left = [n for n, p in model.named_parameters() if p.device.type == "meta"]
        if left:
            raise RuntimeError(f"parameters not loaded: {left[:5]}")
        if self.device.type != "cpu":
            model.to(self.device)
        model.generation_config = GenerationConfig.from_pretrained(self.snapshot)
        model.generation_config.do_sample = False
        model.generation_config.temperature = None
        eos = model.generation_config.eos_token_id
        self.eos_ids = list(eos) if isinstance(eos, (list, tuple)) else [eos]
        _patch_kv_cache()
        self.model = model
        wrote = False
        if self.quantize and not cache_ok and self.int8_cache is not None:
            wrote = self._write_cache()
        from ..quant import _kernel_works

        self.info = {
            "seconds": round(time.time() - t, 1),
            "device": str(self.device),
            "int8": self.quantize,
            "from_cache": cache_ok,
            "wrote_cache": wrote,
            "int8_kernel": _kernel_works(self.device) if self.quantize else None,
            "mem_limit_gb": round(self.mem_limit / 1e9, 1),
        }
        return self.info

    def _empty_model(self) -> Any:
        from accelerate import init_empty_weights
        from transformers import AutoConfig, AutoModelForImageTextToText

        config = AutoConfig.from_pretrained(self.snapshot, trust_remote_code=True)
        with init_empty_weights():  # parameters on meta; buffers (rotary inv_freq) are real
            model = AutoModelForImageTextToText.from_config(config, trust_remote_code=True, torch_dtype=torch.bfloat16)
        return model.eval()

    def _load_snapshot(self, model: Any) -> None:
        from safetensors import safe_open

        index = json.loads((self.snapshot / "model.safetensors.index.json").read_text())["weight_map"]
        expected = {n for n, _ in model.named_parameters()}
        for i, shard in enumerate(sorted(set(index.values()))):
            self.log(f"reading shard {i + 1} of {len(set(index.values()))}")
            with safe_open(self.snapshot / shard, framework="pt") as f:
                for key in f.keys():  # noqa: SIM118  (safe_open is not a mapping)
                    w = f.get_tensor(key)
                    if self.quantize and _is_quantised(key):
                        set_module(model, key.rsplit(".", 1)[0], Int8Linear.from_weight(w))
                    else:
                        if key not in expected:
                            raise KeyError(f"checkpoint tensor {key} has no parameter in the model")
                        _put(model, key, w.to(torch.bfloat16).clone() if w.dtype != torch.bfloat16 else w.clone())
                    del w
            _trim_heap()

    # -- the int8 cache ----------------------------------------------------------------------------------------- #
    def _stamp(self) -> dict[str, str]:
        import transformers

        return {"scheme": SCHEME, "source": snapshot_identity(self.snapshot), "transformers": transformers.__version__}

    def _cache_valid(self) -> bool:
        if self.int8_cache is None:
            return False
        try:
            stamp = json.loads((self.int8_cache / STAMP_FILE).read_text())
        except (OSError, ValueError):
            return False
        want = self._stamp()
        ok = stamp.get("scheme") == want["scheme"] and stamp.get("source") == want["source"]
        if not ok:
            self.log("int8 cache is stale (another scheme or snapshot); rebuilding it")
        return ok and (self.int8_cache / CACHE_FILE).exists()

    def _load_cache(self, model: Any) -> None:
        from safetensors import safe_open

        with safe_open(self.int8_cache / CACHE_FILE, framework="pt") as f:  # type: ignore[operator]
            keys = list(f.keys())
            int8 = {k[: -len(".q")] for k in keys if k.endswith(".q")}
            for mod in sorted(int8):
                set_module(model, mod, Int8Linear(f.get_tensor(mod + ".q"), f.get_tensor(mod + ".s")))
            for key in keys:
                if key.rsplit(".", 1)[0] not in int8:
                    _put(model, key, f.get_tensor(key))

    def _write_cache(self) -> bool:
        """Write the int8 checkpoint atomically (temporary file, then rename), streamed tensor by tensor. Skipped,
        with a message, when the disk has too little space."""
        assert self.int8_cache is not None
        tensors: dict[str, torch.Tensor] = {}
        for name, mod in self.model.named_modules():
            if isinstance(mod, Int8Linear):
                tensors[name + ".q"], tensors[name + ".s"] = mod.q, mod.s
        for name, p in self.model.named_parameters():
            tensors[name] = p.data
        need = sum(t.numel() * t.element_size() for t in tensors.values())
        self.int8_cache.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(self.int8_cache).free
        if free < need * 1.1:
            self.log(f"not writing the int8 cache: needs {need / 1e9:.1f} GB, {free / 1e9:.1f} GB free")
            return False
        self.log(f"writing the int8 cache ({need / 1e9:.1f} GB)")
        tmp = self.int8_cache / (CACHE_FILE + ".tmp")
        write_safetensors(tmp, tensors, metadata={"scheme": SCHEME})
        os.replace(tmp, self.int8_cache / CACHE_FILE)
        (self.int8_cache / STAMP_FILE).write_text(json.dumps(self._stamp(), indent=1))
        return True

    # -- vision release ----------------------------------------------------------------------------------------- #
    def release_vision(self) -> None:
        if self._vision_released or os.environ.get("INDIC_OCR_PATRAM_FREE_VISION", "1") == "0":
            return
        for name, _ in list(self.model.named_parameters()):
            if name.startswith(VISION_PREFIXES):
                _put(self.model, name, torch.empty(0, dtype=torch.bfloat16, device=self.device))
        self._vision_released = True
        _trim_heap()

    def restore_vision(self) -> None:
        if not self._vision_released:
            return
        from safetensors import safe_open

        if self.int8_cache is not None and (self.int8_cache / CACHE_FILE).exists():
            sources = {self.int8_cache / CACHE_FILE: None}
        else:
            index = json.loads((self.snapshot / "model.safetensors.index.json").read_text())["weight_map"]
            sources = {self.snapshot / s: None for s in sorted({s for k, s in index.items() if k.startswith(VISION_PREFIXES)})}
        for path in sources:
            with safe_open(path, framework="pt") as f:
                for key in f.keys():  # noqa: SIM118
                    if key.startswith(VISION_PREFIXES):
                        _put(self.model, key, f.get_tensor(key).to(torch.bfloat16).to(self.device))
        self._vision_released = False

    # -- reading ------------------------------------------------------------------------------------------------ #
    def prompt(self, text: str) -> str:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        return self.processor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def ban_ids(self, name: str) -> torch.Tensor:
        """Token ids whose decoded text contains a banned character ('+'-joined ban names). Patram's tokenizer is
        byte-level BPE: an Indic letter split over several byte tokens cannot be banned this way. LaTeX and digit
        bans work, script bans only partly."""
        if name not in self._bans:
            tok = self.processor.tokenizer
            if self._vocab is None:
                self._vocab = [tok.decode([i]) for i in range(len(tok))]
            special = set(tok.all_special_ids)
            chars = set().union(*(ban_chars(p) for p in name.split("+")))
            ids = [i for i, s in enumerate(self._vocab) if i not in special and any(c in chars for c in s)]
            self._bans[name] = torch.tensor(ids, dtype=torch.long, device=self.device)
        return self._bans[name]

    def read(
        self,
        image: Any,
        prompt: str,
        max_new: int,
        ban: str | None = None,
        loop_stop: bool = True,
        cancel: threading.Event | None = None,
        on_progress: Callable[[int], None] | None = None,
    ) -> dict[str, Any]:
        """One greedy read of a PIL image -> a read record (the ``Recognizer`` cache format)."""
        from transformers import LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList

        self.restore_vision()
        banned = self.ban_ids(ban) if ban else None
        tok = self.processor.tokenizer
        inputs = self.processor(text=self.prompt(prompt), images=[image], return_tensors="pt").to(self.device)
        plen = inputs["input_ids"].shape[1]
        steps: list[float] = []
        margins: list[float] = []
        ents: list[float] = []
        stop: dict[str, int] = {}
        model = self

        class GreedyLogProb(LogitsProcessor):
            def __call__(self, input_ids: Any, scores: Any) -> Any:
                raw = torch.log_softmax(scores.float(), -1)
                top2 = raw.topk(2, -1).values
                margins.append(float(top2[0, 0] - top2[0, 1]))
                ents.append(float(-(raw.exp() * raw).sum(-1)[0]))
                if banned is None:
                    steps.append(float(raw.max(-1).values[0]))
                    return scores
                scores[:, banned] = -float("inf")
                steps.append(float(raw.gather(-1, scores.argmax(-1, keepdim=True))[0, 0]))
                return scores

        class Stops(StoppingCriteria):
            """Frees the vision weights after the prefill; then every CHECK_EVERY tokens: cancel, loop, memory."""

            def __call__(self, input_ids: Any, scores: Any, **kw: Any) -> Any:
                model.release_vision()
                n = input_ids.shape[1] - plen
                if cancel is not None and cancel.is_set():
                    raise Cancelled
                if n % CHECK_EVERY == 0:
                    if on_progress is not None:
                        on_progress(n)
                    if loop_stop and n >= 64 and loop_tail(tok.decode(input_ids[0, -300:].tolist(), skip_special_tokens=True)):
                        stop["at"] = n
                        return torch.ones(1, dtype=torch.bool, device=input_ids.device)
                    if low_memory(model.device, model.mem_limit):
                        stop["mem"] = n
                        return torch.ones(1, dtype=torch.bool, device=input_ids.device)
                return torch.zeros(1, dtype=torch.bool, device=input_ids.device)

        t = time.time()
        try:
            with torch.inference_mode():
                seqs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=self.eos_ids,
                    logits_processor=LogitsProcessorList([GreedyLogProb()]),
                    stopping_criteria=StoppingCriteriaList([Stops()]),
                )
        finally:
            _trim_heap()
        dt = time.time() - t
        ids = seqs[0, plen:].tolist()
        ends = [k for k, x in enumerate(ids) if x in self.eos_ids]
        n = ends[0] + 1 if ends else len(ids)
        if "at" in stop:
            n = min(n, stop["at"])
        text = tok.decode(ids[:n], skip_special_tokens=True).strip()
        loop = looped(text) or "at" in stop
        lp = steps[:n]
        rec: dict[str, Any] = {
            "text": trim_loop(text) if loop else text,
            "ntok": n,
            "lp": round(sum(lp) / len(lp), 4) if lp else 0.0,
            "hit": not ends or ends[0] >= n or loop,
            "sec": round(dt, 2),
            "loop": loop,
            "ids": ids[:n],
            "tlp": [round(x, 3) for x in lp],
            "tmargin": [round(x, 3) for x in margins[:n]],
            "tent": [round(x, 3) for x in ents[:n]],
            "batch": 1,
            "prefill_tokens": plen,
        }
        if "at" in stop:
            rec["stopped_at"] = stop["at"]
        if "mem" in stop:
            rec["mem_stop"] = stop["mem"]
        if ban:
            rec["ban"] = ban
        return rec

    def score(self, image: Any, prompt: str, texts: list[str]) -> list[tuple[float, list[float]]]:
        """Teacher-forced log-probs of candidate transcriptions -> [(mean token log-prob incl. EOS, per token)]. One
        forward pass per candidate; the head is applied to the answer positions only, 64 at a time."""
        self.restore_vision()
        tok = self.processor.tokenizer
        p = self.prompt(prompt)
        eos = tok.convert_ids_to_tokens(self.eos_ids[-1])
        p_ids = self.processor(text=p, images=[image], return_tensors="pt")["input_ids"][0].tolist()
        head = self.model.get_output_embeddings()
        out: list[tuple[float, list[float]]] = []
        with torch.inference_mode():
            for text in texts:
                inputs = self.processor(text=p + text + eos, images=[image], return_tensors="pt").to(self.device)
                seq = inputs["input_ids"][0]
                if seq[: len(p_ids)].tolist() != p_ids:
                    raise RuntimeError("prompt tokens are not a prefix of prompt+text; cannot score")
                n = len(seq) - len(p_ids)
                hidden = self.model.model(**inputs).last_hidden_state[0]
                h, tgt = hidden[len(p_ids) - 1 : len(seq) - 1], seq[len(p_ids) :]
                tl = torch.cat(
                    [
                        torch.log_softmax(head(h[c : c + 64]).float(), -1).gather(-1, tgt[c : c + 64, None])[:, 0]
                        for c in range(0, n, 64)
                    ]
                )
                out.append((round(float(tl.mean()), 4), [round(float(x), 3) for x in tl]))
        _trim_heap()
        return out
