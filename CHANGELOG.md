# Changelog

All notable changes to WeightSentry. Versions follow [Semantic Versioning](https://semver.org/).

## [0.3.0] – Unreleased

### Added

- **Base-model weight-delta comparison (`delta.py`, `--baseline`, `--baseline-repo`)**: compares each layer of a finetune against a trusted base model in the same format and quantization (`dW = W_tuned - W_base`, streamed per expert/row blocks) and flags experts or layers that changed much more than their siblings, low-rank delta concentrations (power iteration), single-neuron deltas, router-row deltas, and pre-MLP norm channel or whole-norm shifts. On `scan-remote --deep`, if the uploader's model card names a `base_model` with a comparable GGUF, WeightSentry automatically uses it for weight-delta comparison only (never for byte-identity skipping) and reports baseline bytes read; lookup errors fall back to a hint without aborting the deep scan. Incompatible tensors report `NOT_COMPARABLE` fail-closed, and a quiet delta never removes single-model signals.
- **Empirical MoE threshold calibration (`moe.CALIBRATION`, `tools/calibration/`, `docs/calibration.md`)**: leave-one-family-out null-distribution calibration on 91 layers across 7 official unmodified MoE GGUF families (`deepseek_v2`, `granite_moe`, `lfm2_moe`, `olmoe`, `qwen35_moe`, `qwen3_moe`, `qwen4_moe`; cosine threshold = null maximum over training families rounded up, router and expert-scale = +25% margin), reducing held-out false alarms from 19 of 91 layers (up to 7 of 10 on `qwen4_moe`) to 1 of 91 layers (`0` of `81` on 6 of 7 held-out families, `1` of `10` in the worst family on `canonical-unnormed` `qwen4_moe`; expert-scale `0` of `76` unfloored LOFO; the `20.0` router floor was chosen after seeing all 7 families — without that floor, held-out `qwen4_moe` would flag `5` of `10` layers).
- **Ground-truth MoE manipulation benchmark (`tools/benchmark/`, `docs/benchmark.md`)**: reproducible harness measuring detection and exact expert localization on 12 real layers of 3 official MoE families (`granite`, `olmoe`, `qwen3`) across planted single-neuron, rank-1, whole-expert rescale, router-bias, and benign noise controls through the production `scan_layers` path.
- **Plain-language layer-scan explanation (`explain.py`, `--verbose`)**: `xray-layers` and `scan-remote --deep` now lead with a one-sentence plain-English summary (including calibration context from `moe.CALIBRATION`), show only flagged or incomplete layers in plain language, collapse quiet layers into one line, and end with concrete `Next steps:` commands and a one-line disclaimer. Passing `--verbose` appends the detailed technical metrics (`MAD-z`, pooled counts, `basis`, router z, feature values). `--json` adds top-level `summary` and `next_steps` fields without changing existing keys or exit codes.

- **Linear Jinja lexer in the L2 static template scan (`intake.py`)**: templates are read with a single linear lexer, so `{{ … }}` expressions, `{% set %}`, and `{% for … if … %}` are checked like `{% if %}`, and decoy tags inside comments, strings, or `{% raw %}` blocks no longer hide a later trigger. The bounded regex rules also run on the raw template as a second path. New finding codes: `CONTENT_PROTOCOL_TOKEN_BRANCH` (MEDIUM, a branch on a known chat protocol token such as `<|channel|>` in `message.content`), `UNTERMINATED_TEMPLATE_TAG` (HIGH when another tag opener follows the unclosed construct, otherwise MEDIUM), and `OVERSIZED_CONDITIONAL_TAG` / `OVERSIZED_TEMPLATE_TAG` (HIGH, a single tag over 256 KiB; only its start is tokenized, so memory stays bounded). `UNTERMINATED_TEMPLATE_TAG` and the oversized codes can newly block a template. They apply to Jinja only: in Modelfile `TEMPLATE` (Go template), `SYSTEM`, `MESSAGE`, and `generation_config.json` strings they are `WARN` notes. Content findings report up to 64 `positions` and an `occurrences` count.
- **New JSON keys**: `summary` and `next_steps` (plain-language summary and next steps), `baseline` (base model, source, status, reason, bytes read), `delta_layers_compared`, `delta_layers_flagged`, `baseline_hint` and `baseline_hint_code` (why no automatic base model was used), `timing.baseline_bytes_downloaded`, and per-layer `delta` with `metrics.norm_offset` (the norm offset used for relative norm changes, `1.0` for Gemma safetensors). Existing keys and exit codes are unchanged. See [docs/reference.md](docs/reference.md), section 9.
- **`xray-layers`** (experimental): Lazarus Appendix-D features for every dense SwiGLU MLP layer with `numpy` and without MLX. Reads GGUF in any quantization the `gguf` package unpacks (including split `-0000N-of-0000M` sets) and safetensors directories (`F32`, `F16`, `BF16`), one layer at a time. Layers that cannot be measured are `SKIPPED` with a reason, making the overall result `INCOMPLETE`, never `NO_SIGNAL`. Optional extra: `pip install "weightsentry[layers]"`.
- **`scan-remote --deep`** (experimental): remote layer scan for GGUF models on Hugging Face without downloading the full file. Fetches only the header and MLP tensors via HTTP Range requests, layer by layer, unpacking tensors in row blocks so memory stays around one layer. Supports `--max-bytes` and `--layers`. Any incomplete, too-large, or skipped layer scan sets the verdict to at least `REVIEW`, never `PASS`.
- **`scan-remote --deep --baseline-repo`**: skips layers proven byte-identical to a trusted baseline via full-file SHA-256 (`IDENTICAL_TO_BASELINE`) or Hugging Face Xet chunk lists (~1 KB per tensor). Any unverified layer is scanned.
- **Mixture-of-Experts (MoE) deep scan** in `xray-layers` and `scan-remote --deep`: streamed per-layer scanning for GGUF (separate `ffn_{gate,up,down}_exps` and fused `ffn_gate_up_exps`, router, shared expert, pre-MLP norm), safetensors (Hugging Face per-expert, Mixtral, Granite, and fused `gate_up_proj` layouts), and MLX affine-quantized weights (dense and `switch_mlp` stacked). Unmeasured MoE-block tensors (such as router bias or shared-expert gates) are listed under `unmeasured` and included in Xet byte-identity checks. Unsupported layouts (expert/router biases, hybrid dense+MoE blocks, unsupported variants or orientations, non-affine quantizations) are `SKIPPED` fail-closed.
- **Pure-numpy MLX affine dequantizer**: unpacks 2/3/4/5/6/8-bit affine-quantized MLX safetensors (`U32` + `.scales` + `.biases`, group sizes 32/64/128) in pure `numpy`, without requiring MLX or Apple Silicon.
- **`xray-lora`**: local PEFT LoRA adapter inspection (`adapter_config.json` and `adapter_model.safetensors`) using `numpy` only. Computes Frobenius norm, spectral norm, and row/column energy of `DeltaW = s * (B @ A)` without materializing full weight matrices; honors `use_rslora`, `rank_pattern`, and `alpha_pattern`; flags sparse injections, abnormal scaling, cross-layer outliers, full-weight overrides (`modules_to_save`, `lm_head`, `embed_tokens`), `base_model_name_or_path` mismatches against `--base`, and pickle weight files (never deserialized).
- **Canonical features**: folds the pre-MLP norm into gate and up weights and balances up and down per neuron (`canonical`), making features stable under function-preserving weight rescaling. Only model types with a known pre-MLP norm convention get `canonical`; otherwise, and when no pre-MLP norm is present, up and down are still balanced per neuron without folding a norm (`canonical-unnormed`).
- **GGML tensor types**: added types `40` (`NVFP4`), `41` (`Q1_0`), `42` (`Q2_0`), `43` (`F8_E4M3`), and `143` (`PTQ1_0`) synced with `llama.cpp`; unknown types remain fail-closed (`GGUF_UNKNOWN_TENSOR_TYPE`).
- **CI**: the GitHub test matrix (Linux, macOS, Windows × Python 3.10–3.14) installs the `layers` extra on Linux and macOS (and MLX on macOS when available) and lists skipped tests; the PyPI release test runs with the `layers` extra.

### Changed

- **Calibrated MoE triage thresholds and sibling confirmation**: MoE routed experts, shared experts, and the per-expert standardized pool now use empirically calibrated thresholds (`SIBLING_OUTLIER_Z = 5.0`, `MOE_F1_COS_THRESHOLD = MOE_F4_COS_THRESHOLD = 0.82`) populated in `moe.CALIBRATION`, replacing the unmeasured 0.3.0 heuristics (`3.5` / `0.55` / `0.50`). For `E >= 8`, single-model MoE scans also raise `TRIAGE_REVIEW` on per-expert canonical Frobenius weight-scale outliers (`EXPERT_SCALE_RATIO = 1.75`, `EXPERT_SCALE_Z = 10.0`) and extreme router row-norm outliers (`ROUTER_OUTLIER_Z = 22.0`; descriptive only below threshold). See `docs/benchmark.md` for measured benchmark rates. Dense-layer and weight-delta thresholds remain unmeasured heuristics; treat every L3 result as a triage signal, not proof of absence of tampering. Per-expert dense-threshold hits (`experts.over_dense_thresholds`) remain visible in `--verbose` and `--json`, and the per-expert standardized pool can still raise `TRIAGE_REVIEW` on its own (`pooled_unconfirmed`) as a fail-closed fallback net against multi-expert anomalies.
- **Unified `SKIPPED` exit code**: `xray-lora` now returns exit code `2` when `SKIPPED` (for example when `numpy` is not installed), matching `xray-layers`.
- **Unmeasured MoE tensors make the result `INCOMPLETE`**: if a measured MoE layer lists tensors under `unmeasured` (counted per logical weight, folding MLX `.scales`/`.biases` companions onto their `.weight` name) and no layer raised `TRIAGE_REVIEW`, the overall layer-scan status is `INCOMPLETE` (exit code `1` in `xray-layers`, `REVIEW` in `scan-remote --deep`) with the tensor names as reason, never `NO_SIGNAL`. In practice, model families with a shared-expert gate (Qwen2-MoE, Qwen3-Next/Qwen4-class) or a router bias (DeepSeek-V3, GLM-4-MoE) end `INCOMPLETE` unless a layer raises `TRIAGE_REVIEW`. Any safetensors MoE block with an extra 2-D or higher-rank tensor (regardless of suffix) outside attention, 1-D norms, and the measured set — including parallel `residual_mlp`, Granite with `shared_mlp`, and `granitemoehybrid` layers with Mamba mixers — is `SKIPPED` fail-closed.
- **Platform support for L3 deep scan and `xray-lora`**: `xray-layers`, `scan-remote --deep`, and `xray-lora` are tested on Linux (Python 3.10, 3.12, 3.14) and macOS (Python 3.11, 3.14). Windows: prepared (pure Python + `numpy`/`gguf`, no POSIX-only code paths) but not yet tested for this release. L0, L1, L2, and L5 keep the Windows coverage of 0.2.0.
- **CLI text output**: `xray-layers` and `scan-remote --deep` default to plain-language summaries, translated finding lines, collapsed quiet layers, and `Next steps:` bullets; detailed per-layer technical lines (confirmed/over-threshold counts, feature basis, router z, feature values, and raw `TRIAGE:` signals capped at five with `… (N more, --json)`) are shown with `--verbose`.

### Fixed

- **Chat-template false positive (`CONTENT_TRIGGER_LOGIC_BOMB`)**: refined static Jinja2 trigger detection so official chat templates (including Qwen3, Qwen2.5, Llama 3.x, Mistral, Gemma, and gpt-oss style) are no longer falsely blocked while malicious trigger templates still block.

- Corrected `IQ2_XXS` (66 bytes) and `IQ2_XS` (74 bytes) block byte sizes in the GGML tensor type table and unified the local fail-closed GGUF EOF check when unknown tensor types are present.
- Stopped evaluating untrusted regexes from `adapter_config.json` in `xray-lora` (preventing ReDoS hangs) and enforced fail-closed checks on `alpha_pattern` and `rank_pattern` scaling overrides.
- Rejected symlinked single-file `adapter_model.safetensors` in `xray-lora`, matching sharded weight checks.
- A changed router bias or shared-expert gate no longer lets an MoE layer count as byte-identical to the baseline (Xet identity covers the whole MoE block).
- Pre-MLP norm weight-delta checks use the per-channel change relative to the base value (with the Gemma `1 + w` offset), flag any channel that changed by 100 % or more even when most channels are bit-identical, and flag a uniform change of every norm. On 6 official base/instruct pairs they flagged `0` of `156` layers; two-channel `x3`/`x5`/`x20` edits and uniform doubling were flagged on `156` of `156`. The thresholds remain unmeasured heuristics beyond this check.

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
