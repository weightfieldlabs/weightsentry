# Changelog

All notable changes to WeightSentry. Versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Docs

- Banner and README figures use the new Feldnacht design of the Weightfield Labs website: slate background, copper for threats, blue for the gates. The figures now live in `assets/`.
- The README shows the four attack surfaces and the defense layers as images. The ASCII architecture stays as a collapsible text version.
- Removed the launch posts in `docs/blog/`. The article lives on the Weightfield Labs website ([English](https://www.weightfieldlabs.com/en/blog/weightsentry/), [German](https://www.weightfieldlabs.com/blog/weightsentry/)), and the README links there. The attack-surface figure follows the fact-checked wording of the posts.
- Removed the Reveal.js slide walkthrough in `docs/deck/`. It used the old design and loaded Reveal.js and Anime.js from a CDN. The launch article covers the same content.

## [0.2.0] – 2026-12-09

### Security fixes (fail-open paths closed)

- **L0 `scan-remote`** follows `Link: rel="next"` pagination (same origin, max. 200 pages). No GGUF found, or a `--file-filter` that matches nothing, is now `NO_GGUF_FILES` (HIGH, exit 2) instead of `PASS`.
- **L0** computes the expected file end from the tensor table and compares it with the size from the tree API / `Content-Range`. A table that does not fit into `--max-header-bytes` is `WARN`, not a silent `PASS`.
- **`scan-remote` without a baseline** reports every extracted chat template as `REVIEW_NO_BASELINE` (exit 1), the same rule as local `scan`. With `--baseline-file` / `--baseline-family`, an identical template is `PASS_IDENTICAL` and any byte difference is `REVIEW_BASELINE_MISMATCH`.
- **`verify-ledger`**: a missing ledger is `LEDGER_NOT_FOUND` (exit 2), an empty ledger is `REVIEW` (exit 1).
- **Trust ledger** stores a streamed SHA-256 over every byte of every file by default (`.git`, `__pycache__`, `.cache` skipped). `scan --fast` hashes only the first and last 64 KiB and says so in every verify result. Entries recorded by 0.1.0 verify as `REVIEW` until re-recorded.
- **File type by content, not by extension.** `.ckpt`, `.pickle`, `.joblib`, `.dill`, `.npy`, `.npz` and renamed pickles are checked. Pickle in front of a ZIP/NPZ is `PICKLE_ZIP_POLYGLOT`; `.npy`/`.npz` without NumPy or ZIP magic is `NUMPY_NOT_NUMPY` (CRITICAL). Extension and content mismatch: `FILE_CONTENT_EXTENSION_MISMATCH` (WARN). Unknown binaries: `WARN`.
- **Chat templates**: every `*.jinja` (incl. `additional_chat_templates/`) and `processor_config.json` is read. `chat_template` as string, list of `{name, template}` or dict is read; any other form is `CHAT_TEMPLATE_UNKNOWN_FORM` (WARN) and its strings still go through L2. `verify-pin` rejects unpinned extra templates.
- **Loader file names** are matched case-insensitively (`SURFACE_NAME_CASE_VARIANT`, `CASE_COLLIDING_NAMES`).
- **`auto_map`** in every `*config.json` is checked; a reference to a foreign repo (`org/repo--module.Class`) is HIGH.
- **Hugging Face cache symlinks** from `snapshots/<rev>/` into `../../blobs` are followed and checked; symlinks elsewhere stay HIGH.
- **Unknown GGUF tensor types** are HIGH (L1 and L0).
- **Pickle resource limits**: opcodes (5 M), memo (1 M), stack (1 M); above is `PICKLE_RESOURCE_LIMIT` (HIGH). A 64 MiB memo bomb now blocks in 0.44 s / 210 MB RSS instead of passing after 9.4 s / 4 GB.
- `eval (x)` / `exec (x)` with whitespace are HIGH.
- `--json` output and stderr logs never contain `NaN` / `Infinity`; argparse errors with `--json` emit a JSON `USAGE_ERROR` (exit 2).
- `scan --lazarus-xray` that could not run is `REVIEW` (exit 1).

### New checks

- **Parser differentials.** GGUF: duplicate KV keys, duplicate tensor names, offsets off the `general.alignment` grid, overlapping tensors, gaps, non-zero padding between tensors and after the last tensor (`GGUF_NONZERO_FINAL_PADDING`, CRITICAL). safetensors: duplicate header keys, overlap, gaps, size not matching shape × dtype. Every `*.json` in the model directory is parsed strictly (`JSON_DUPLICATE_KEY`, HIGH).
- **`generation_config.json`**: steering keys (`suppress_tokens`, `bad_words_ids`, `forced_decoder_ids`, `sequence_bias`, `stop_strings`, …) and an `eos_token_id` without overlap with `config.json` are `WARN`; all strings go through the Stage-2 rules.
- **`Modelfile`**: `TEMPLATE` goes into L2; `SYSTEM` / `MESSAGE` are `WARN` plus Stage-2 rules (only a real command is CRITICAL, a mere mention is `*_SHELL_MENTION`, WARN); `ADAPTER`, `FROM` outside the directory, empty stop tokens and unknown instructions are `WARN`; `FROM` with a URL, duplicate `TEMPLATE`/`SYSTEM`/`FROM` and an unclosed `"""` are HIGH.
- **`tokenizer.json`**: normalizer rules that write control tokens are CRITICAL, rules that rewrite or delete them are HIGH; added tokens with a different ID than in the vocabulary, duplicate IDs and invisible Unicode are HIGH; BPE merges with unknown parts are `WARN`.
- **GGUF blocks with zero scale** (`Q4_0` … `Q8_K`): non-constant payload behind a `±0` scale is `WARN`; with an executable, archive or script signature it is HIGH. Blocks with a subnormal f16 scale are searched for signatures (`GGUF_SUBNORMAL_SCALE_SIGNATURE`, WARN). `IQ*`, `TQ*` and `MXFP4` are not covered yet.
- `*.json` and `Modelfile` are read bounded (limit + 1 byte).

### Docs and packaging

- README, SECURITY.md and blog posts describe what the code actually checks; unverified figures were removed. Lazarus thresholds are our own and their hit rate is not measured.
- Version lives only in `src/weightsentry/_version.py`; `pyproject.toml` reads it dynamically. `[project.urls]` added. Licensed under MIT.
- Published on PyPI (`pip install weightsentry`) and installable from tagged GitHub releases.
- `examples/gitlab-ci.yml` installs a pinned release, has no silent `rules: exists` skips and supports an optional `WEIGHTSENTRY_BASELINE_FAMILY`.
- CI workflow for Linux, macOS and Windows on Python 3.10–3.14.

### Known limits

- False-positive rates of the 0.2 checks on real quantized GGUF models are not measured yet.
- Encrypted or packed data behind a zero scale is `REVIEW`, not `BLOCKED`.
- The `Modelfile` parser is our own and not cross-checked against Ollama's.

## [0.1.0] – 2026-12-04

Initial release: L0 remote Range scan, L1 container audit (GGUF, safetensors, pickle), L2 chat-template diff, static gate, quarantine LLM and SHA-256 pinning, L3 Lazarus weight X-ray (MLX), L5 trust ledger.
