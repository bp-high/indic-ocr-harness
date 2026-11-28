# Changelog

## 0.2.0 (unreleased)

The default configuration changes how text in the wrong script is fixed. Pages whose reads contain no letters of
another Indic script give the same output as 0.1.0.

- **Fixed letter map** (`script_map_fixed`, default on).
  - A few code points 0x80 apart are not the same letter. They are now mapped to the letter they stand for:
    - Bengali and Oriya য়/ୟ → य (was य़);
    - ৎ → त् (was ॎ);
    - Assamese ৰ → र and ৱ/ୱ → व (were signs);
    - Gurmukhi tippi → ं and addak → a doubled consonant (were signs);
    - Gurmukhi iri/ura with a vowel sign → one independent vowel.
  - Two-part vowel signs are composed before mapping.
  - Signs with no Devanagari counterpart (currency, fractions) are kept as written.
  - New functions: `text.map_script` and `text.map_script_spans`. `to_script` keeps the 1:1 map.
- **More script re-reads kept** (`script_reread_gate`, default on).
  - Sometimes the recognizer writes a Hindi line as words of another language (Bengali words, not Hindi in Bengali
    letters). No letter map fixes that, and the re-read with the other scripts banned differs from the mapped read
    by more than half, so 0.1.0 dropped it.
  - Such a re-read is now also kept when two things hold (`text.script_reread_plausible`):
    - its length in letters is 0.5 to 2 times the first read's;
    - it adds at most 5 Latin letters, since a re-read that escapes into English is dropped.
  - The recognizer still chooses between the re-read and the letter map.
  - No extra reads: only a scoring pass for each re-read now kept.
- Set both fields to False for the 0.1.0 behaviour.
- **Whole page first** (`page_first`, off by default).
  - With `page_first=PageFirstConfig(...)` the whole page is read in one go, and the block pipeline runs only when
    that read hits the token cap, loops or is degenerate. The failed read is kept in `PageResult.page_read`.
  - For recognizers that read whole pages better than small crops. Bodhan reads crops well and does not need it.
  - `PageFirstConfig`: `max_new` (token cap, 6144), `prompt` (default: the text prompt), `clamp` (False passes the
    page at full resolution, for recognizers that resize images themselves).
  - The page text gets the same clean-up as block text; a page with tables skips the repeat cut, since two tables can
    share their headings.
- **Fixed: the danda on non-Devanagari pages.**
  - Unicode encodes ।/॥ (U+0964/0965) once, in the Devanagari block, for every Brahmic script.
  - With `script` set to `beng`, `guru`, `gujr` or `orya`, `to_script` and `map_script` moved them to the unassigned
    code points 0x80 further on (U+09E4/09E5, U+0A64/0A65, U+0AE4/0AE5, U+0B64/0B65). That corrupted every sentence
    end on those pages.
  - The dandas are now left as written (`text.scripts.NEUTRAL_MARKS`).
  - Devanagari pages are unaffected. The foreign-letter gate and the script bans already treated the dandas as shared.
- **New decoder option `solo_retry`** (off by default; `Harness(solo_retry=True)`, `--solo-retry`).
  - A read decoded in a batch of several crops that hits the token cap or loops is read again on its own, and kept
    if it ends normally.
  - Left padding and the batch's matrix shapes shift the logits slightly. On a near-tie that can flip a read into a
    loop: a filled-in ledger form looped to the cap in a batch of 8 and read cleanly alone.
  - The solo read is cached under its own key. With the option off, every read is unchanged.

## 0.1.0 (2026-10-21)

First release.

- **Config.** One typed `HarnessConfig` with every component as a field; `HarnessConfig.plain()` turns every
  component off, for comparison with the model card's pipeline.
- **Python API.** `Harness.read` returns a `PageResult` with:
  - per-block traces;
  - the uncertainty sidecar (`flags`);
  - the header and footer dates that were added.
- **CLI.** `indic-ocr-harness read | show-config | download`. Runs are resumable through a persistent read cache.
- **Bodhan model.**
  - The snapshot is resolved at the pinned revision `cd50d301`. The model's code and weights are not vendored.
  - The tokenizer is checked at load time and refused if it does not round-trip Indic text
    (transformers 5.19 and later).
