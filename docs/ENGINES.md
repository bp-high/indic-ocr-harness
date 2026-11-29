# Engines: Bodhan and Patram, with and without the harness

This document covers the design of the `engines`, `patram` and `app` packages. `ARCHITECTURE.md` covers the
harness pipeline itself.

## Goals

- One entry point that reads a page with **Bodhan** (`bodhan-ai/indic-ocr`) or **Patram**
  (`bharatgenai/Patram1.5-7B`), with or without the harness.
- **Low memory**: int8 weights so that Patram (7.8B parameters, 15.6 GB in bf16) fits in a 16 GB laptop.
- A **local web app** for trying both models on your own pages, runnable natively (macOS, Linux) or with Docker.
- No model weights are redistributed. Both repositories are gated. Users accept each license on Hugging Face and
  use their own token, and every derived file (the int8 cache) stays on their machine.

## The four ways to read a page

| Engine | `harness=False` | `harness=True` |
|---|---|---|
| Bodhan | The model card's pipeline: layout, then one read per block (`HarnessConfig.plain()`). | The full harness (`HarnessConfig()`). |
| Patram | One read of the whole page with Patram's suggested prompt (`give me ocr for this page`), 6,144-token cap. | **Whole page first** (`HarnessConfig(page_first=...)`): that same read, and only when it loops, hits the cap or is degenerate, the harness's block pipeline with Patram as the recognizer. |

For Patram, "with the harness" means the page-first mode, not the full block pipeline. On our benchmarks the full
pipeline made Patram worse on government records: shown small crops, it invents text. Whole page first was never
worse than Patram alone, and it rescued the pages where the whole-page read got stuck.

Bodhan's layout model detects the blocks in every mode except Patram without the harness, which reads the whole
page directly. **Patram with the harness therefore needs Bodhan's snapshot as well** (Bodhan's license gate).

## Process model: Patram runs in its own worker

Bodhan's recognizer needs `transformers==5.7.0`. Later 5.x releases swap its tokenizer, and 4.x has no Qwen3.5.
Patram's own modelling code (`trust_remote_code`) targets `transformers==4.57.6`. Under 5.x its processor fails to
construct, its rotary-embedding table lookups fail, and generation no longer passes the `cache_position` its forward
relies on. Patching those would silently change Patram's numerics, so it is not done.

So Patram runs in a **separate Python environment and process**:

```
 main process (transformers 5.7)                     Patram worker (transformers 4.57.6)
 ┌───────────────────────────────────┐   socket    ┌────────────────────────────────────┐
 │ Harness pipeline, Bodhan layout,  │ ──────────▶ │ Patram int8, greedy decoding,      │
 │ Bodhan recognizer,                │   read /    │ token log-probs, loop stop,        │
 │ PatramRecognizer (client) ────────┼── score ───▶│ memory stop, cancel                │
 └───────────────────────────────────┘ ◀──records─ └────────────────────────────────────┘
```

- `PatramRecognizer` subclasses `Recognizer`: the read cache, budgets, bans and `solo_retry` work unchanged. Only
  `_run` (generate) and `score` are sent to the worker.
- **Transport**: `multiprocessing.connection` on a Unix socket in a private temporary directory, with a random
  authentication key. Messages are plain dicts of builtins, and images travel as PNG bytes, so the two interpreters
  share no pickled classes.
- **Messages**: `hello`, `load`, `read`, `score`, `cancel`, `shutdown`. While generating, the worker sends
  `progress` messages (tokens so far), followed by one `result` or `error`.
- **Cancel**: a second connection carries `cancel`. The worker's stopping criterion sees it within one token.
- **Memory stop**: a read stops, and is marked truncated, when the worker's resident memory passes a limit (default
  85% of physical RAM; `INDIC_OCR_PATRAM_MEM_STOP_GB`). This keeps a long read from being killed by the kernel.
- **Failure**: if the worker dies, the client raises `EngineError` with the worker's last log lines. The next request
  starts a new worker.

The worker environment is created by `indic-ocr-harness setup patram`. It is a venv under the harness's data
directory with pinned requirements (`patram/requirements.txt`). The package is made importable there through a
symlink, so the worker always runs the same harness code as the main process. `INDIC_OCR_PATRAM_PYTHON` can point
to an interpreter you manage yourself instead.

## int8 weights, made locally

`quant.Int8Linear` stores weights as int8 with one scale per output channel (symmetric, absmax/127):

- matmuls with at most 16 rows (decoding) use torch's int8 weight-only kernel;
- larger ones (prefill) dequantise in bf16;
- on a device without the kernel, every matmul dequantises.

- **Patram**: the decoder's 128 linear layers (6.5B of 7.8B parameters) are quantised tensor by tensor while the
  official shards load, so peak memory stays near the final ~9 GB. The result is written once to the local int8
  cache (`<data dir>/int8/patram-<revision>/`) and loaded from there afterwards. That cache is about half the size
  of the original and loads without re-quantising. The vision tower, embeddings and head stay bf16. A stamp file
  records the scheme version and the source revision, and a mismatch rebuilds the cache.
- **Bodhan**: `precision="int8"` quantises the language decoder's linear layers in memory at load (a few seconds;
  0.87B parameters, so no cache is needed). The tied embedding and head and the vision tower stay bf16. Reads are
  cached under their own key (`|int8`), so they never mix with float32 reads. The default stays float32, the
  precision the harness was validated with. See the CHANGELOG for int8's measured accuracy.

## The app

`indic-ocr-harness app` (extra `[app]`: FastAPI and uvicorn) serves a single-page UI on `127.0.0.1:8000`:

- upload a page, choose the engine, the harness on or off, and the precision;
- runs are queued and executed one at a time by a single worker thread, because the models are CPU and memory bound;
- one engine is loaded at a time, so switching engines unloads the other (Patram and Bodhan together do not fit in
  16 GB);
- per-job progress (stage, tokens) through polling, cancellation, and results as text, Markdown, JSON and per-block
  traces;
- a health endpoint that reports which engines are set up, without loading them;
- the Bodhan attribution notice in the UI, as Bodhan's license requires.

It binds to localhost by default. Exposing it to other people would be "Hosting" under Bodhan's license, which
needs Bodhan AI's approval, so `--host 0.0.0.0` prints a warning.

## Docker

The image contains the code and both Python environments (the main one, and Patram's under
`/opt/patram-env`). It contains no weights. `docker compose up` mounts a named volume for the Hugging Face cache
and the int8 cache, and passes `HF_TOKEN` from your shell. The first run downloads and quantises, and later runs
start from the volume. The image runs as a non-root user and has a health check.

On a Mac, Docker runs Linux on the CPU only. The native path (`pip install "indic-ocr-harness[app]"`, then
`indic-ocr-harness setup patram`) can use the Apple GPU (`--device mps`, experimental).

## Not done here

- Batching several pages through Patram: one crop per generate call, as benchmarked.
- GPU-specific kernels: CUDA works through the same code paths, but only CPU is validated.
