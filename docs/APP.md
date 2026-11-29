# The local OCR app

A web page on your own computer for trying **Bodhan** and **Patram**, with and without the harness, on your own page
images. Nothing leaves your computer except the one-time model downloads from Hugging Face.

## Before you start (both ways)

1. **Accept both models' terms on Hugging Face**, signed in to your account. Both repositories are gated:
   - Bodhan: https://huggingface.co/bodhan-ai/indic-ocr
   - Patram: https://huggingface.co/bharatgenai/Patram1.5-7B
2. **Create a token** at https://huggingface.co/settings/tokens (type *Read*).
3. **Memory.** Bodhan needs about 4 GB. Patram needs about 12 GB, so plan on a 16 GB machine and close large apps.

The weights are not redistributed. The app downloads them with your token. The first Patram read then turns its
weights into int8 (about 10 minutes, once) and keeps the result on your computer (about 9 GB). Later starts load it
in about a minute.

## Option A: native on a Mac (recommended)

Needs Python 3.11–3.13 (`brew install python@3.12`) and about 25 GB of free disk.

```bash
python3.12 -m venv ~/ocr-venv && source ~/ocr-venv/bin/activate
pip install "indic-ocr-harness[app] @ git+https://github.com/bp-high/indic-ocr-harness@main"
hf auth login                         # paste the token from step 2
indic-ocr-harness setup patram        # Patram's own Python environment, once (~5 minutes)
indic-ocr-harness app                 # opens http://127.0.0.1:8000 in your browser
```

- `indic-ocr-harness doctor` shows what is installed and set up.
- To download and prepare a model before the first read: `indic-ocr-harness prepare bodhan` or
  `indic-ocr-harness prepare patram`.
- **Apple GPU (experimental).** The page offers CPU only. From the command line, `--device mps` runs either model on
  the Apple GPU (`indic-ocr-harness read page.jpg --engine patram --device mps`). It is untested, so compare a few
  pages with the CPU before relying on it.

## Option B: Docker

Needs Docker Desktop. On a Mac, Docker runs Linux in a virtual machine, CPU only, so it is slower than option A.
**In Docker Desktop, raise Settings → Resources → Memory to at least 14 GB for Patram** (the default 8 GB is enough
for Bodhan only).

```bash
git clone https://github.com/bp-high/indic-ocr-harness && cd indic-ocr-harness
export HF_TOKEN=hf_...                # the token from step 2
docker compose up --build             # first build ~10 minutes; then open http://127.0.0.1:8000
```

- Weights, the int8 weights and your reads live in the Docker volume `ocr-data`, so they survive restarts.
  `docker compose down -v` deletes them.
- If Docker Hub refuses the base image (`429 Too Many Requests`), build from Google's mirror:
  `docker compose build --build-arg BASE=mirror.gcr.io/library/python:3.12-slim-bookworm`.
- To use snapshots you already have, mount them and point the app at them:
  `-v /path/to/bodhan:/models/bodhan:ro -e INDIC_OCR_BODHAN_MODEL=/models/bodhan` (and `INDIC_OCR_PATRAM_MODEL`).

## Using the page

1. Drop a page image (JPEG, PNG, TIFF, WebP; up to 40 MB) on the left.
2. Choose the **model** and whether to use the **harness**:

   | | Harness off | Harness on |
   |---|---|---|
   | Bodhan | the model card's pipeline | the full harness: boxes and tables read piece by piece, unsure reads double-checked |
   | Patram | one read of the whole page | **whole page first**: the harness steps in only when that read gets stuck |

3. **Precision**: Bodhan float32 (default) or int8 (a quarter of the memory; same accuracy on our handwriting
   tests); Patram int8 (default) or bfloat16 (15.6 GB, for machines with 32 GB or more).
4. **Script**: set it for Bengali, Gurmukhi, Gujarati or Odia pages.
5. Press **Read the page**. Reads run one at a time, and the list shows their progress. You can cancel a read.
6. The result shows the text next to the page, and the blocks and the full JSON in tabs. You can copy the text or
   download it as .md, .txt or .json.

One model is kept in memory at a time. Switching from Bodhan to Patram unloads Bodhan first.

## How long a page takes

Average computer time per page on our benchmark pages, on a 4-core CPU without a GPU (an Apple-silicon Mac is usually
faster):

| | Handwritten paragraph | Filled-in notebook or ledger |
|---|---|---|
| Bodhan, harness off / on | 0.6 / 0.7 min | 3 / 7 min |
| Patram, harness off / whole page first | 2 / 2 min | 9 / 36 min (whole page first falls back to the harness on hard pages) |

## Privacy and licences

- The app listens on `127.0.0.1` only: other computers cannot reach it. Your uploads and results stay in the data
  directory (`~/.cache/indic-ocr-harness/app`, or the Docker volume) until you delete them in the page.
- Bodhan is under the Bodhan AI Open Model License. Letting other people use the app over a network counts as
  *Hosting* and needs Bodhan AI's written approval, so keep the default address. The page shows the attribution
  notice the license requires.
- Patram is under Apache-2.0.

## Troubleshooting

| Problem | Fix |
|---|---|
| "Patram is not set up yet" | Run `indic-ocr-harness setup patram`, then reload the page. |
| "cannot get bodhan-ai/indic-ocr …" | Accept the model's terms on Hugging Face, then `hf auth login` (or set `HF_TOKEN`). |
| "the Patram worker died … killed: probably out of memory" | Close other apps, or give Docker more memory. |
| A Patram read ends early, marked *memory limit* | The page needed more memory than was free. The text so far is kept. |
| Anything else | `indic-ocr-harness doctor`, and the terminal where the app runs (`-v` for more detail). |
