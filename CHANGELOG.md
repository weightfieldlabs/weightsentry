# Changelog

All notable changes to WeightSentry. Versions follow [Semantic Versioning](https://semver.org/).

## [0.3.0] - 2026-12-26

### Added

- `xray-layers` computes the Lazarus Appendix-D features for every dense SwiGLU MLP layer of a local model with `numpy` and `gguf`. It does not need MLX. It reads GGUF in any quantization the `gguf` package unpacks, including split `-0000N-of-0000M` sets, and safetensors directories in `F32`, `F16` and `BF16`. It loads one layer at a time. A layer it cannot measure is `SKIPPED` with a reason, and the overall result is then `INCOMPLETE`, never `NO_SIGNAL`. Install it with `pip install "weightsentry[layers]"`. This command is experimental.
- `scan-remote --deep` runs the same layer scan on a GGUF model on Hugging Face without downloading the whole file. It fetches the header and then the MLP tensors layer by layer through HTTP Range requests. It unpacks each tensor in row blocks, so memory stays at about one layer. `--max-bytes` stops the scan before any weights are fetched if it would need more bytes. `--layers` picks layers. A layer scan that is incomplete, too large or skipped makes the verdict at least `REVIEW`. This command is experimental.
- `scan-remote --deep --baseline-repo` skips layers that are proven byte-identical to the trusted baseline repository. The proof uses the SHA-256 of the whole file, which gives `IDENTICAL_TO_BASELINE`, or the Hugging Face Xet chunk lists, which cost about 1 KB per tensor. Every layer without proof is scanned.
- The layer scan reads mixture-of-experts (MoE) layers. GGUF support covers separate `ffn_{gate,up,down}_exps` and fused `ffn_gate_up_exps` tensors, the router, the shared expert and the pre-MLP norm. Safetensors support covers the Hugging Face per-expert, Mixtral, Granite and fused `gate_up_proj` layouts. MLX affine-quantized weights work in dense and `switch_mlp` stacked form. Tensors in the MoE block that the scan does not measure, such as a router bias or a shared-expert gate, are listed under `unmeasured` and included in the Xet identity check. Unsupported layouts are `SKIPPED`. These are expert or router biases, blocks that mix dense and MoE, unsupported expert variants or orientations, and non-affine quantization.
- `--baseline` and `--baseline-repo` compare each layer of a finetune with a trusted base model in the same format and quantization. The new module `delta.py` computes `dW = W_tuned - W_base` in streamed blocks. It flags an expert or layer that changed much more than its siblings, a change concentrated in a low-rank direction, single-neuron changes, router-row changes and changes in the pre-MLP norm. If the model card of a `scan-remote --deep` target names a `base_model` with a comparable GGUF, WeightSentry uses it for this comparison. WeightSentry never uses that model to skip layers. A failed lookup gives a hint and the scan goes on. Tensors that cannot be compared give `NOT_COMPARABLE`. A quiet comparison never removes a single-model signal.
- MoE thresholds are now calibrated. `tools/calibration/` measured them on 91 layers of 7 unmodified official MoE GGUF families: `deepseek_v2`, `granite_moe`, `lfm2_moe`, `olmoe`, `qwen35_moe`, `qwen3_moe` and `qwen4_moe`. The calibration held out each family in turn. The cosine threshold is the largest value seen in the other families, rounded up. The router and expert-scale thresholds add 25% to the largest value seen. False alarms on held-out layers fell from 19 of 91 to 1 of 91. The old code flagged up to 7 of 10 layers in `qwen4_moe`. Now 6 families flag 0 of 81 layers, and `qwen4_moe` flags 1 of 10, one `canonical-unnormed` layer. On held-out layers without a floor, the expert-scale check flagged 0 of 76. We chose the router floor of `20.0` after seeing all 7 families. Without it, held-out `qwen4_moe` would flag 5 of 10 layers. `moe.CALIBRATION` holds these numbers, and `docs/calibration.md` explains the method.
- `tools/benchmark/` plants known edits in 12 real layers of 3 official MoE families, `granite`, `olmoe` and `qwen3`, and runs them through the normal `scan_layers` code. The plants are single neurons, rank-1 edits, whole-expert scaling, router changes and benign noise. It measures whether the scan finds the edit and names the right expert. `docs/benchmark.md` has the results.
- The layer scan now starts with one plain-English sentence, which includes the calibration numbers. It lists only flagged or incomplete layers, puts all quiet layers on one line and ends with concrete `Next steps:` commands and a one-line note that the result is a triage signal, not proof that the model is clean. The new module `explain.py` writes this text. `--verbose` adds the raw metrics: `MAD-z`, pooled counts, `basis`, router z-scores and feature values.
- The L2 template scan reads Jinja with a linear lexer in `intake.py`. It checks `{{ ... }}` expressions, `{% set %}` and `{% for ... if ... %}` the same way as `{% if %}`. A decoy tag inside a comment, string or `{% raw %}` block no longer hides a later trigger. The bounded regex rules still run on the raw template as a second pass.
- New template finding codes:
  - `CONTENT_PROTOCOL_TOKEN_BRANCH`, MEDIUM. A branch tests for a known chat protocol token, such as `<|channel|>` in `message.content`.
  - `UNTERMINATED_TEMPLATE_TAG`, HIGH if another tag opener follows the unclosed part, MEDIUM otherwise.
  - `OVERSIZED_CONDITIONAL_TAG` and `OVERSIZED_TEMPLATE_TAG`, HIGH. A single tag is larger than 256 KiB. The lexer reads only its start, so memory stays bounded.

  `UNTERMINATED_TEMPLATE_TAG` and the oversized codes can block templates that passed before. They apply to Jinja only. In a Modelfile `TEMPLATE`, which is a Go template, and in `SYSTEM`, `MESSAGE` and `generation_config.json` strings they are `WARN` notes. Content findings list up to 64 `positions` and an `occurrences` count.
- New keys in `--json` output: `summary`, `next_steps`, `baseline`, `delta_layers_compared`, `delta_layers_flagged`, `baseline_hint`, `baseline_hint_code`, `timing.baseline_bytes_downloaded`, and per layer `delta` with `metrics.norm_offset`, which is `1.0` for Gemma safetensors. Existing keys and exit codes are unchanged. Section 9 of [docs/reference.md](docs/reference.md) explains each key.
- MLX affine-quantized safetensors are unpacked in plain `numpy`, without MLX or Apple Silicon. This covers 2, 3, 4, 5, 6 and 8 bits and group sizes 32, 64 and 128.
- `xray-lora` checks a local PEFT LoRA adapter with `numpy` before you merge it. It computes the Frobenius norm, the spectral norm and the row and column energy of `DeltaW = s * (B @ A)` without building the full matrix. It honors `use_rslora`, `rank_pattern` and `alpha_pattern`. It flags sparse injections, unusual scaling, outliers across layers, full-weight overrides through `modules_to_save`, `lm_head` or `embed_tokens`, a `base_model_name_or_path` that differs from `--base`, and pickle weight files. It never loads a pickle file.
- Canonical features fold the pre-MLP norm into the gate and up weights and balance up and down per neuron. This keeps the features stable when someone rescales weights without changing the model's output. The scan reports `canonical` only for model types with a known norm convention. Otherwise it balances up and down without folding a norm and reports `canonical-unnormed`.
- The GGML tensor type table adds types `40` `NVFP4`, `41` `Q1_0`, `42` `Q2_0`, `43` `F8_E4M3` and `143` `PTQ1_0` from `llama.cpp`. Unknown types still give `GGUF_UNKNOWN_TENSOR_TYPE`.
- The GitHub test matrix runs Linux, macOS and Windows with Python 3.10 to 3.14. It installs the `layers` extra on Linux and macOS, adds MLX on macOS when available, and lists skipped tests. The PyPI release test also installs the `layers` extra.

### Changed

- MoE experts, shared experts and the per-expert pool use the calibrated thresholds: `SIBLING_OUTLIER_Z = 5.0` and `MOE_F1_COS_THRESHOLD = MOE_F4_COS_THRESHOLD = 0.82`. The earlier unmeasured values were `3.5`, `0.55` and `0.50`. With 8 or more experts, the single-model scan also raises `TRIAGE_REVIEW` for an expert whose canonical Frobenius norm stands out, at `EXPERT_SCALE_RATIO = 1.75` and `EXPERT_SCALE_Z = 10.0`. It does the same for an extreme router row at `ROUTER_OUTLIER_Z = 22.0`. Below that value the router z-score is only reported. Thresholds for dense layers and for the weight comparison are still our own estimates and not measured. Every L3 result is a triage signal and does not prove that a model is clean. Per-expert hits on the dense thresholds, `experts.over_dense_thresholds`, stay visible in `--verbose` and `--json`. The per-expert pool can still raise `TRIAGE_REVIEW` on its own, marked `pooled_unconfirmed`, to catch an edit spread over many experts.
- `xray-lora` returns exit code `2` when it is `SKIPPED`, for example without `numpy`. `xray-layers` already did this.
- A layer scan ends `INCOMPLETE` if a measured MoE layer has `unmeasured` tensors and no layer raised `TRIAGE_REVIEW`. That is exit code `1` in `xray-layers` and `REVIEW` in `scan-remote --deep`. The reason names the tensors. The scan counts MLX `.scales` and `.biases` as part of their `.weight`. In practice, families with a shared-expert gate, such as Qwen2-MoE, Qwen3-Next and Qwen4-class models, or with a router bias, such as DeepSeek-V3 and GLM-4-MoE, end `INCOMPLETE` unless a layer raises `TRIAGE_REVIEW`. A safetensors MoE block with any extra tensor of 2 or more dimensions outside attention, 1-D norms and the measured set is `SKIPPED`. Examples are Arctic `residual_mlp`, Granite with `shared_mlp` and `granitemoehybrid` layers with Mamba mixers.
- `xray-layers`, `scan-remote --deep` and `xray-lora` are tested on Linux with Python 3.10, 3.12 and 3.14 and on macOS with Python 3.11 and 3.14. On Windows they are prepared but not yet tested for this release. They use only Python, `numpy` and `gguf` and no POSIX-only code. L0, L1, L2 and L5 keep the Windows tests of 0.2.0.
- The default text output of the layer scan is plain language. `--verbose` shows the technical lines: confirmed and over-threshold counts, feature basis, router z-scores, feature values and up to five raw `TRIAGE:` signals, with a pointer to `--json` for the rest.

### Fixed

- Official chat templates no longer trigger `CONTENT_TRIGGER_LOGIC_BOMB`. This covers Qwen3, Qwen2.5, Llama 3.x, Mistral, Gemma and gpt-oss style templates. Malicious trigger templates still block.
- The block sizes of `IQ2_XXS` and `IQ2_XS` are now 66 and 74 bytes. The local fail-closed end-of-file check for GGUF files with unknown tensor types now lives in one place.
- `xray-lora` no longer runs regular expressions from `adapter_config.json`, which could hang the scan. It checks `alpha_pattern` and `rank_pattern` overrides and fails closed on bad values.
- `xray-lora` rejects a symlinked single-file `adapter_model.safetensors`, the same as for sharded weights.
- A changed router bias or shared-expert gate no longer lets an MoE layer count as identical to the baseline. The Xet identity check covers the whole MoE block.
- The norm checks in the weight comparison measure each channel's change relative to its base value. They use the `1 + w` offset for Gemma. They flag any channel that changed by 100% or more, whatever the other channels did, and a uniform change of every norm. On 6 official base and instruct pairs they flagged 0 of 156 layers. They flagged 156 of 156 layers when two channels were scaled by 3, 5 or 20, or when every norm was doubled. Beyond this check the thresholds are not measured.

### Docs

- The README is now short. Every command, finding code and JSON key moved to [docs/reference.md](docs/reference.md).
- The banner and figures use the design of the Weightfield Labs website: a slate background, copper for threats and blue for the gates. They live in `assets/`.
- The launch posts in `docs/blog/` are gone. The article is on the Weightfield Labs website in [English](https://www.weightfieldlabs.com/en/blog/weightsentry/) and [German](https://www.weightfieldlabs.com/blog/weightsentry/). The attack-surface figure uses the fact-checked wording of the posts.
- The Reveal.js slides in `docs/deck/` are gone. They used the old design and loaded scripts from a CDN. The launch article covers the same content.

## [0.2.0] - 2026-12-09

### Security fixes that close fail-open paths

- L0 `scan-remote` follows `Link: rel="next"` pagination on the same origin, up to 200 pages. A repository without GGUF files, or a `--file-filter` that matches nothing, now gives `NO_GGUF_FILES`, HIGH, exit 2. Before, it gave `PASS`.
- L0 computes the expected file end from the tensor table and compares it with the size from the tree API or `Content-Range`. A table that does not fit into `--max-header-bytes` gives `WARN`, not a silent `PASS`.
- `scan-remote` without a baseline reports every extracted chat template as `REVIEW_NO_BASELINE`, exit 1. Local `scan` follows the same rule. With `--baseline-file` or `--baseline-family`, an identical template gives `PASS_IDENTICAL` and any byte difference gives `REVIEW_BASELINE_MISMATCH`.
- `verify-ledger` reports a missing ledger as `LEDGER_NOT_FOUND`, exit 2, and an empty ledger as `REVIEW`, exit 1.
- The trust ledger stores a streamed SHA-256 over every byte of every file by default. It skips `.git`, `__pycache__` and `.cache`. `scan --fast` hashes only the first and last 64 KiB and says so in every verify result. Entries recorded by 0.1.0 verify as `REVIEW` until you record them again.
- WeightSentry detects the file type from the content, not from the extension. It checks `.ckpt`, `.pickle`, `.joblib`, `.dill`, `.npy`, `.npz` and renamed pickles. A pickle in front of a ZIP or NPZ archive gives `PICKLE_ZIP_POLYGLOT`. A `.npy` or `.npz` file without NumPy or ZIP magic gives `NUMPY_NOT_NUMPY`, CRITICAL. A mismatch between extension and content gives `FILE_CONTENT_EXTENSION_MISMATCH`, WARN. Unknown binary files give `WARN`.
- WeightSentry reads every `*.jinja` file, including those in `additional_chat_templates/`, and `processor_config.json`. It reads `chat_template` as a string, a list of `{name, template}` objects or a dictionary. Any other form gives `CHAT_TEMPLATE_UNKNOWN_FORM`, WARN, and its strings still go through L2. `verify-pin` rejects unpinned extra templates.
- Loader file names are matched without regard to case, with the codes `SURFACE_NAME_CASE_VARIANT` and `CASE_COLLIDING_NAMES`.
- WeightSentry checks `auto_map` in every `*config.json`. A reference to another repository, such as `org/repo--module.Class`, is HIGH.
- WeightSentry follows and checks Hugging Face cache symlinks from `snapshots/<rev>/` into `../../blobs`. Symlinks anywhere else stay HIGH.
- Unknown GGUF tensor types are HIGH in L1 and L0.
- The pickle scanner limits opcodes to 5 million, the memo to 1 million and the stack to 1 million entries. Above a limit it gives `PICKLE_RESOURCE_LIMIT`, HIGH. A 64 MiB memo bomb now blocks in 0.44 s with 210 MB of memory. Before, it passed after 9.4 s and 4 GB.
- `eval (x)` and `exec (x)` with whitespace before the parenthesis are HIGH.
- `--json` output and `stderr` logs never contain `NaN` or `Infinity`. An argument error with `--json` gives a JSON `USAGE_ERROR`, exit 2.
- A `scan --lazarus-xray` that could not run gives `REVIEW`, exit 1.

### New checks

- The GGUF checks for parser differentials cover duplicate metadata keys, duplicate tensor names, offsets off the `general.alignment` grid, overlapping tensors, gaps and non-zero padding. Non-zero padding after the last tensor gives `GGUF_NONZERO_FINAL_PADDING`, CRITICAL. In safetensors files they cover duplicate header keys, overlaps, gaps and a size that does not match shape times dtype. Every `*.json` file in the model directory is parsed strictly, and a repeated key gives `JSON_DUPLICATE_KEY`, HIGH.
- WeightSentry gives `WARN` for steering keys in `generation_config.json`, such as `suppress_tokens`, `bad_words_ids`, `forced_decoder_ids`, `sequence_bias` and `stop_strings`. It also gives `WARN` for an `eos_token_id` that shares no ID with `config.json`. All strings go through the Stage-2 rules.
- In a `Modelfile`, `TEMPLATE` goes into L2. `SYSTEM` and `MESSAGE` give `WARN` and go through the Stage-2 rules. Only a real command is CRITICAL. A bare mention gives `*_SHELL_MENTION`, WARN. `ADAPTER`, a `FROM` path outside the directory, empty stop tokens and unknown instructions give `WARN`. `FROM` with a URL, a repeated `TEMPLATE`, `SYSTEM` or `FROM`, and an unclosed `"""` are HIGH.
- In `tokenizer.json`, a normalizer rule that writes control tokens is CRITICAL. A rule that rewrites or deletes them is HIGH. An added token with a different ID than in the vocabulary, duplicate IDs and invisible Unicode are HIGH. BPE merges with unknown parts give `WARN`.
- GGUF blocks of types `Q4_0` to `Q8_K` with a zero scale are checked. Non-constant bytes behind a `+0` or `-0` scale give `WARN`. With an executable, archive or script signature they are HIGH. Blocks with a subnormal FP16 scale are searched for the same signatures and give `GGUF_SUBNORMAL_SCALE_SIGNATURE`, WARN. `IQ*`, `TQ*` and `MXFP4` are not covered yet.
- WeightSentry reads `*.json` and `Modelfile` files only up to a size limit plus one byte.

### Docs and packaging

- README, SECURITY.md and the blog posts describe what the code checks. We removed figures we could not verify. The Lazarus thresholds are our own, and we have not measured their hit rate.
- The version lives only in `src/weightsentry/_version.py`, and `pyproject.toml` reads it from there. `[project.urls]` is new. The license is MIT.
- WeightSentry is on PyPI. Install it with `pip install weightsentry` or from a tagged GitHub release.
- `examples/gitlab-ci.yml` installs a pinned release, skips no job silently through `rules: exists` and supports an optional `WEIGHTSENTRY_BASELINE_FAMILY`.
- CI runs on Linux, macOS and Windows with Python 3.10 to 3.14.

### Known limits

- We have not measured the false-positive rates of the 0.2 checks on real quantized GGUF models.
- Encrypted or packed data behind a zero scale gives `REVIEW`, not `BLOCKED`.
- The `Modelfile` parser is our own. We have not compared it with the parser in Ollama.

## [0.1.0] - 2026-12-04

First release. It has the L0 remote Range scan, the L1 container audit for GGUF, safetensors and pickle, the L2 chat-template diff, static gate, quarantine LLM and SHA-256 pinning, the L3 Lazarus weight X-ray with MLX, and the L5 trust ledger.
