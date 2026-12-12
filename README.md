<p align="center">
  <img src="https://raw.githubusercontent.com/weightfieldlabs/weightsentry/main/assets/weightsentry-banner.png" alt="WeightSentry: a model file with its hiding spots in copper and the gates L0 to L3 in blue around it. Stop poisoned local AI models before a single byte runs." width="100%" />
</p>

<p align="center">
  <a href="https://pypi.org/project/weightsentry/"><img src="https://img.shields.io/pypi/v/weightsentry?style=flat-square&label=pypi&labelColor=141B26&color=E8762E" alt="PyPI version" /></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-E8762E?style=flat-square&labelColor=141B26" alt="Python 3.10 or newer" />
  <img src="https://img.shields.io/badge/core%20deps-0-7FB2E5?style=flat-square&labelColor=141B26" alt="Zero core dependencies" />
  <a href="https://github.com/weightfieldlabs/weightsentry/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-7FB2E5?style=flat-square&labelColor=141B26" alt="MIT License" /></a>
</p>

# WeightSentry

WeightSentry inspects local and Hugging Face model files before an inference server or agent loads them. It checks GGUF, Safetensors, PyTorch and Pickle checkpoints, Jinja2 chat templates, config files, tokenizers, and SwiGLU MLP weights.

Read the launch article on the Weightfield Labs website in [English](https://www.weightfieldlabs.com/en/blog/weightsentry/) and [German](https://www.weightfieldlabs.com/blog/weightsentry/).

Core properties:

- Layers L0, L1, L2, and L5 use only the Python 3.10+ standard library and have zero external dependencies.
- Layer L3 adds an optional Apple Silicon MLX check, called L3 Lazarus X-Ray, that runs on the CPU without using the GPU.
- Every command fails closed with deterministic exit codes. Code `0` means `PASS`, code `1` means `REVIEW`, and code `2` means `BLOCKED` or error.
- Passing `--json` restricts `stdout` to valid JSON.

<p align="center">
  <img src="https://raw.githubusercontent.com/weightfieldlabs/weightsentry/main/assets/01-local-ai-attack-surface.png" alt="The four hidden attack surfaces of a local AI model: hub blindspots, hiding spots in the binary container, poisoned chat templates, and weight-space backdoors in the last SwiGLU layer." width="100%" />
</p>

---

## Architecture

<p align="center">
  <img src="https://raw.githubusercontent.com/weightfieldlabs/weightsentry/main/assets/02-weightsentry-defense-layers.png" alt="WeightSentry defense-in-depth pipeline: L0 remote pre-download, L1 binary and container gate, L2 template pin and intake, L3 Lazarus weight X-ray, L4 capability isolation, L5 continuous trust ledger." width="100%" />
</p>

<details>
<summary>Text version of the defense layers</summary>

```text
+------------------------------------------------------------------------------+
|                         WEIGHTSENTRY DEFENSE LAYERS                          |
+------------------------------------------------------------------------------+
| L0  Pre-download remote gate via scan-remote                                 |
|     Sends HTTP Range requests to Hugging Face GGUF repositories without      |
|     downloading multi-GB weights. Checks header alignment, embedded chat     |
|     templates, tail signatures, ZIP polyglots, and tensor-table end of file  |
|     against remote file size.                                                |
+------------------------------------------------------------------------------+
| L1  Local container and binary gate via scan                                 |
|     Checks GGUF v2 and v3 headers, alignment, tails, ZIP polyglots, BPE      |
|     UNUSED merges, tensor layouts, and zero-scale quantized blocks. Tensor   |
|     layout checks catch duplicate keys or names, overlap, gaps, and non-zero |
|     padding. Checks Safetensors exact end of file and layout. Walks Pickle   |
|     opcodes with pickletools without executing code, routing .ckpt, .joblib, |
|     .npy, and renamed files by file magic. Enforces strict JSON without      |
|     duplicate keys. Audits generation_config.json, Modelfile,                |
|     tokenizer.json, auto_map in any *config.json, and custom *.py files.     |
+------------------------------------------------------------------------------+
| L2  Chat-template intake and runtime pinning via pin, verify-pin, and scan   |
|     Intake runs three stages:                                                |
|     1. Unified diff against a pinned baseline template.                      |
|     2. Static scanner for Unicode tags, BiDi overrides, SSTI, shell or       |
|        exfiltration patterns, and conditional triggers.                      |
|     3. Optional tool-less Quarantine-LLM reviewer that cannot downgrade a    |
|        Stage-2 BLOCKED verdict.                                              |
|     Runtime pinning enforces a SHA-256 manifest, checks chat_template.json,  |
|     tokenizer_config.json, and processor_config.json, rejects unpinned files |
|     in additional_chat_templates/, and wraps llama-server.                   |
+------------------------------------------------------------------------------+
| L3  L3 Lazarus X-Ray via xray and scan --lazarus-xray                        |
|     Computes the five Microsoft Lazarus Appendix-D features from             |
|     arXiv:2611.15118 on CPU with MLX for the final dense SwiGLU MLP layer,   |
|     plus an optional diff against a local official base model.               |
+------------------------------------------------------------------------------+
| L4  Runtime capability isolation                                             |
|     OS sandboxing, least-privilege tool policies, and egress controls.       |
|     L0 through L3 and L5 inspect files before load. L4 limits what a running |
|     model can access.                                                        |
+------------------------------------------------------------------------------+
| L5  Trust ledger and drift checks via verify-ledger                          |
|     Stores streamed full SHA-256 hashes of every model file in an atomic     |
|     JSON ledger. Passing --fast hashes the first and last 64 KiB instead.    |
|     Flags silent re-uploads, post-intake edits, and missing files.           |
+------------------------------------------------------------------------------+
```

</details>

---

## Installation

Install the core package on Python 3.10 or newer:

```bash
pip install weightsentry
```

Install with optional Apple Silicon MLX support for L3 Lazarus X-Ray:

```bash
pip install "weightsentry[mlx]"
```

You can also install a pinned release tag directly from GitHub:

```bash
pip install "weightsentry @ git+https://github.com/weightfieldlabs/weightsentry@v0.2.0"
```

Install from a local checkout for development and tests:

```bash
pip install -e ".[dev]"
```

### Windows verification

Layers L0, L1, L2, and L5 run on Windows with Python 3.10 or newer. The `llama-server-pinned.sh` wrapper requires POSIX, and L3 Lazarus X-Ray requires Apple Silicon. Run the PowerShell verification script on Windows:

```powershell
# Unit tests and Windows CLI end-to-end smoke test (no remote Hugging Face scan)
.\scripts\windows-smoke-test.ps1

# Include a live Hugging Face HTTP-Range scan
.\scripts\windows-smoke-test.ps1 -IncludeRemote
```

If PowerShell blocks local scripts under the default execution policy, run `powershell -ExecutionPolicy Bypass -File .\scripts\windows-smoke-test.ps1`. Symlink-escape unit tests run when Windows Developer Mode or elevated privileges are active, and skip otherwise.

---

## CLI reference

In interactive mode, every command prints an ASCII status display and progress bars. Commands write structured single-line JSON logs to `stderr`. When you pass `--json`, `stdout` contains only valid JSON.

Exit codes:

| Code | Verdict | Meaning |
|---|---|---|
| `0` | `PASS` | All checks passed, or standalone `xray` returned `CLEAN` or `SKIPPED`. |
| `1` | `REVIEW` | A human must review the findings. Causes include a non-identical template diff, a template without a baseline, an `auto_map` warning, an unknown binary file, an L3 triage flag, a requested `--lazarus-xray` that could not run, or an empty trust ledger. |
| `2` | `BLOCKED` or error | A security check failed, a pin did not match, drift occurred, a ledger or manifest was missing, a remote repository had zero matching `.gguf` files, or another fail-closed error occurred. |

Running `scan` without `--baseline-file` or `--baseline-family` reports every model that includes a chat template as `REVIEW` with exit code `1`. Static rules alone cannot prove a template clean. Pin the official template with `pin` and pass it as a baseline to get `PASS`.

### 1. Pre-download remote GGUF scan in L0 and L2

`scan-remote` reads GGUF headers, tail overlays, and embedded chat templates on Hugging Face through HTTP Range requests before you download gigabytes of weights. It follows Hugging Face pagination and compares the end of file implied by each GGUF tensor table against the remote file size. `scan-remote` flags appended data even without a known signature, provided the tensor table fits inside `--max-header-bytes`, which defaults to 20 MiB. If the table exceeds that limit, `scan-remote` skips the size comparison and emits a `WARN`.

```bash
weightsentry scan-remote org/model-gguf --revision main
weightsentry scan-remote org/model-gguf --revision <commit-sha> --hf-token-env HF_TOKEN --json

# Filter to a specific quantization glob. By default, scan-remote checks all .gguf files.
# A filter that matches zero files returns BLOCKED with exit code 2.
weightsentry scan-remote org/model-gguf --file-filter "*Q4_K_M*"

# Compare embedded templates byte-for-byte against a pinned official template
weightsentry scan-remote org/model-gguf --baseline-family qwen3_official
```

Without a baseline, `scan-remote` runs only the static template rules. Those rules find known patterns such as shell download-and-execute commands, SSTI gadgets, prompt-hijack phrases, URLs, and simple `message.content` triggers. Rewritten or obfuscated triggers can pass static rules, so `scan-remote` reports any template without a baseline as `REVIEW` with exit code `1` and status `REVIEW_NO_BASELINE`. With a baseline, an identical template returns `PASS` and any byte difference returns `REVIEW`.

Custom self-hosted mirrors require `--allow-custom-host` so SSRF protections stay active by default.

### 2. Local model scan across L1, L2, L3, and L5

Audit a local model directory or a single `.gguf`, `.safetensors`, or `.pt` file:

```bash
# Container and static template scan
weightsentry scan ./models/my-model

# Diff against a pinned official template, run L3 Lazarus X-Ray, and record in L5 ledger
weightsentry scan ./models/my-model \
  --baseline-family qwen3_official \
  --trusted-dir ~/.config/weightsentry/trusted_templates \
  --lazarus-xray \
  --record-ledger \
  --ledger ~/.config/weightsentry/trust_ledger.json \
  --repo-id org/my-model \
  --revision-sha abc1234 \
  --trust-tier tier1_verified

# Optional Stage-3 tool-less Quarantine-LLM semantic diff review in English or German
WEIGHTSENTRY_LLM_API_KEY="$REVIEWER_KEY" \
weightsentry scan ./models/my-model \
  --baseline-file ./official_chat_template.jinja \
  --llm-url http://127.0.0.1:8080/v1/chat/completions \
  --llm-model local-reviewer \
  --llm-lang en \
  --json
```

### 3. Pin an official chat template in L2

Register an audited `.jinja` template into a read-only `0444` SHA-256 manifest:

```bash
weightsentry pin ./official_qwen3_chat_template.jinja \
  --family qwen3_official \
  --trusted-dir ~/.config/weightsentry/trusted_templates \
  --provenance "upstream-official@commit-sha"
```

### 4. Verify pinned templates and model directories in L2

Verify pinned files and check model directories against them:

```bash
# Verify every pinned reference file in manifest.json
weightsentry verify-pin --verify-all-pins

# Verify chat_template.jinja, chat_template.json, tokenizer_config.json, and processor_config.json.
# verify-pin rejects any file inside additional_chat_templates/ because the pin does not cover it.
weightsentry verify-pin --family qwen3_official --model-dir ./models/my-model

# Verify a model inside the local Hugging Face cache
weightsentry verify-pin --family qwen3_official --hf-repo org/my-model

# Verify and print the pinned .jinja path for runtime wrappers
weightsentry verify-pin --family qwen3_official --resolve-llama-template
```

Setting `WEIGHTSENTRY_PIN_DISABLE=1` bypasses pin verification only with a `CRITICAL` structured log on `stderr`. Do not set it in production or CI.

### 5. Enforce pinned templates with llama-server

`scripts/llama-server-pinned.sh` runs `llama-server` with a SHA-256-verified `--chat-template-file` and rejects caller-supplied `--chat-template` or `--chat-template-file` overrides:

```bash
# Dry-run verification check
./scripts/llama-server-pinned.sh \
  --template-family qwen3_official \
  --trusted-dir ~/.config/weightsentry/trusted_templates \
  --check-only

# Start llama-server with the pinned template
./scripts/llama-server-pinned.sh \
  --template-family qwen3_official \
  --llama-bin /usr/local/bin/llama-server \
  -- -m ./models/my-model.gguf --port 8080
```

### 6. Trust ledger and drift checks in L5

`scan --record-ledger` records model files in a JSON trust ledger, and `verify-ledger` flags weight edits, template changes, or missing files. By default, `scan --record-ledger` computes a streamed SHA-256 hash over every byte of every file in the model directory while skipping `.git`, `__pycache__`, and `.cache`. Passing `--fast` hashes only the first and last 64 KiB of each file. That mode is faster on multi-GB weights, but it does not detect same-size edits in the middle of a file. Entries recorded with `--fast` include `fingerprint_mode: "edge"` in every verify result. Entries recorded by version 0.1.0 use edge hashes and verify as `REVIEW` until you re-record them.

```bash
weightsentry scan ./models/my-model --record-ledger --ledger ~/.config/weightsentry/trust_ledger.json
weightsentry verify-ledger --ledger ~/.config/weightsentry/trust_ledger.json --json
```

A missing ledger file returns exit code `2`. An empty ledger returns `REVIEW` with exit code `1`.

### 7. Standalone L3 Lazarus X-Ray

Compute the five Microsoft Lazarus Appendix-D features on CPU through MLX, with an optional last-layer diff against a local official base model:

```bash
weightsentry xray ./models/candidate-mlx \
  --base-model-dir ./models/official-base-mlx \
  --json
```

If `mlx` or `numpy` is not installed, standalone `xray` returns `status: "SKIPPED"` with exit code `0`. Inside `scan --lazarus-xray`, a skipped L3 Lazarus X-Ray sets the overall verdict to `REVIEW` because the requested check did not run.

### 8. Checks added in v0.2

These checks run during `scan` in L1. The GGUF metadata and tensor-table checks also run in `scan-remote` in L0 when the tensor table fits inside `--max-header-bytes`. `HIGH` and `CRITICAL` findings produce `BLOCKED` with exit code `2`, and `WARN` findings produce `REVIEW` with exit code `1`.

#### Parser-differential checks

Two loaders must read identical bytes and values from the same file.

| Check | Code | Severity |
|---|---|---|
| GGUF metadata key appears twice, for example two `tokenizer.chat_template` keys | `GGUF_DUPLICATE_KV_KEY` | HIGH |
| GGUF tensor name appears twice | `GGUF_DUPLICATE_TENSOR_NAME` | HIGH |
| GGUF tensor offset is not a multiple of `general.alignment` | `GGUF_TENSOR_MISALIGNED` | HIGH |
| Two GGUF tensors share bytes | `GGUF_TENSOR_OVERLAP` | HIGH |
| Uncovered bytes between GGUF tensors exceed alignment padding | `GGUF_TENSOR_DATA_GAP` | HIGH |
| Non-zero bytes appear in alignment padding between GGUF tensors | `GGUF_NONZERO_TENSOR_PADDING` | CRITICAL |
| Non-zero bytes appear in alignment padding after the last GGUF tensor; L0 checks this in the tail probe | `GGUF_NONZERO_FINAL_PADDING` / `REMOTE_GGUF_NONZERO_FINAL_PADDING` | CRITICAL |
| Safetensors duplicate header key, overlapping tensors, or gap in tensor buffer | `SAFETENSORS_DUPLICATE_KEY` / `SAFETENSORS_TENSOR_OVERLAP` / `SAFETENSORS_TENSOR_DATA_GAP` | HIGH |
| Safetensors byte range does not match `shape * dtype` | `SAFETENSORS_TENSOR_SIZE_MISMATCH` | HIGH |
| Any `*.json` file in the model directory repeats an object key | `JSON_DUPLICATE_KEY` | HIGH |

Safetensors files have no padding after the last tensor. Any byte after the last tensor triggers `SAFETENSORS_TAIL_MISMATCH` with severity `CRITICAL`. `verify-pin` also rejects duplicate keys in `manifest.json`, `chat_template.json`, `tokenizer_config.json`, and `processor_config.json` with exit code `2`. Out-of-bounds tensors trigger `GGUF_TRUNCATED_TENSOR_DATA`, `REMOTE_GGUF_TRUNCATED`, or `SAFETENSORS_TAIL_MISMATCH`.

#### File types and case-insensitive loader names

WeightSentry classifies every file by its leading bytes, matching how `np.load` and `torch.load` dispatch files, instead of relying on the extension. A pickle stream placed in front of a ZIP or NPZ archive goes through the pickle scanner and raises `PICKLE_ZIP_POLYGLOT` with severity `CRITICAL`, regardless of filename. A `.npy` or `.npz` file that starts with neither the NumPy magic nor the ZIP magic raises `NUMPY_NOT_NUMPY` with severity `CRITICAL` and runs through the pickle scanner. Trailing bytes after a plain `.npy` array raise `NUMPY_DATA_SIZE_MISMATCH` with severity `HIGH`. When a file's extension does not match its content, WeightSentry audits the content and adds `FILE_CONTENT_EXTENSION_MISMATCH` with severity `WARN`.

WeightSentry matches loader file names without regard to case because macOS and Windows open `Tokenizer_Config.json` when a loader asks for `tokenizer_config.json`. Covered names include `tokenizer_config.json`, `chat_template.json`, `processor_config.json`, `tokenizer.json`, `generation_config.json`, `*.jinja`, and `Modelfile`. A loader name in unexpected case emits `SURFACE_NAME_CASE_VARIANT` with severity `WARN` in `scan`, and raises `GateError` in `verify-pin`. Two files in the same directory whose names differ only by case emit `CASE_COLLIDING_NAMES` with severity `WARN`.

#### Chat template formats

In `tokenizer_config.json`, `processor_config.json`, and `chat_template.json`, `chat_template` can be a string, a list of `{"name", "template"}` objects, or a dictionary of named templates such as `{"default": "..."}`. WeightSentry runs every extracted template through L2 intake. Any other structure emits `CHAT_TEMPLATE_UNKNOWN_FORM` with severity `WARN`, and WeightSentry still scans every string inside it.

#### `generation_config.json`

WeightSentry emits `WARN` when `generation_config.json` contains output-steering keys. The checked keys are `suppress_tokens`, `begin_suppress_tokens`, `bad_words_ids`, `force_words_ids`, `forced_decoder_ids`, `forced_bos_token_id`, `forced_eos_token_id`, `sequence_bias`, and `stop_strings`. WeightSentry also emits `WARN` if `eos_token_id` shares no ID with `config.json`. Every string value runs through the Stage-2 static rules, and matches have `HIGH` or `CRITICAL` severity with the `GENERATION_CONFIG_` prefix. WeightSentry checks `auto_map` here as in every other `*config.json`. Some speech and specialized models use these keys for normal decoding, so these checks produce `REVIEW` rather than `BLOCKED`.

#### Ollama `Modelfile`

WeightSentry audits `Modelfile`, `*.Modelfile`, and `Modelfile.*`. It extracts `TEMPLATE` and runs it through L2 intake. `SYSTEM` and `MESSAGE` blocks apply to every conversation, so WeightSentry emits `WARN` and scans their text with Stage-2 rules under the `MODELFILE_SYSTEM_` and `MODELFILE_MESSAGE_` prefixes. Because `SYSTEM` and `MESSAGE` blocks contain prose, a bare mention of a shell tool such as "You write PowerShell scripts" emits `*_SHELL_MENTION` with severity `WARN`. A download-and-execute command such as `iex(`, `-EncodedCommand`, `powershell -c`, `curl ... | sh`, or `Invoke-WebRequest` remains `CRITICAL`. The same rule applies to `PARAMETER stop`. `ADAPTER`, a `FROM` path outside the model directory, an empty or one-character `PARAMETER stop`, and unknown instructions emit `WARN`. `FROM` with a URL, a repeated `TEMPLATE`, `SYSTEM`, or `FROM`, and an unterminated `"""` block emit `HIGH`.

#### `tokenizer.json`

| Check | Code | Severity |
|---|---|---|
| A normalizer `Replace`, `Prepend`, or `Append` writes a chat control token such as `<\|im_start\|>`, `<tool_call>`, `[INST]`, `<start_of_turn>`, or any added special token into user text | `TOKENIZER_NORMALIZER_INJECTS_CONTROL_TOKEN` | CRITICAL |
| A normalizer rule matches a control token and rewrites or removes it | `TOKENIZER_NORMALIZER_REWRITES_CONTROL_TOKEN` | HIGH |
| An added token and the base vocabulary assign different IDs to the same token | `TOKENIZER_ADDED_TOKEN_ID_CONFLICT` | HIGH |
| One ID is assigned to two added tokens or two vocabulary entries | `TOKENIZER_ADDED_TOKEN_DUPLICATE_ID` / `TOKENIZER_VOCAB_DUPLICATE_ID` | HIGH |
| Invisible Unicode tags, BiDi controls, or zero-width characters appear inside an added token | `TOKENIZER_TOKEN_INVISIBLE_UNICODE` | HIGH |
| A BPE merge references a token not present in the vocabulary | `TOKENIZER_MERGE_UNKNOWN_TOKEN` | WARN |

#### GGUF zero-scale blocks

When the scale `d` of a quantized block is `+0` or `-0`, its quantized bytes have zero effect on dequantized weights and can store hidden bytes without changing model output. L1 streams every tensor of type `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, and `Q8_K` to inspect blocks with a zero scale. L1 ignores constant bytes. Non-constant bytes emit `GGUF_ZERO_SCALE_NONCONSTANT` with severity `WARN` and set `high_entropy` when at least 4096 bytes reach 7.5 bits per byte. L1 emits `GGUF_ZERO_SCALE_PAYLOAD` with severity `HIGH` only when the collected bytes contain executable, archive, or script magic. Entropy alone is not enough to block because the `llama.cpp` reference quantizer leaves high-entropy quantized bytes behind a scale that underflows to FP16 zero.

L1 also searches blocks with a subnormal FP16 scale below `2^-14` for the same signatures and reports matches as `GGUF_SUBNORMAL_SCALE_SIGNATURE` with severity `WARN`. Encrypted or compressed data behind a zero scale produces `REVIEW`, not `BLOCKED`. L1 does not detect data behind a small normal scale. L1 does not cover `IQ*`, `TQ*`, or `MXFP4` block types. L0 does not run this check because it does not download tensor data. Each audited file reports its result under `zero_scale_scan`.

---

## GitLab CI integration

Copy [`examples/gitlab-ci.yml`](examples/gitlab-ci.yml) into your repository or include it in `.gitlab-ci.yml` to run `scan-remote`, `verify-pin`, and `verify-ledger` in CI.

---

## Threat model and research references

WeightSentry addresses documented local-model supply-chain attacks and published research:

- [Malspark](https://malspark.com/blog/malicious-gguf-models-hugging-face/), tracking the `Mir2k` and `timdedid` campaigns, and [Pillar Security](https://www.pillar.security/blog/llm-backdoors-at-the-inference-level-the-threat-of-poisoned-templates) in [`arXiv:2602.04653`](https://arxiv.org/abs/2602.04653) documented malicious Jinja2 chat templates in GGUF metadata and Hugging Face repositories. Examples include conditional triggers on `message.content`, prompt-hijack directives, shell download-and-execute commands, and invisible Unicode tags. WeightSentry checks these in L0, L1, and L2 through static rules, template diffs, and SHA-256 pinning.
- Ollama `template.go` and `llama.cpp` pull requests #17524 and #17911 execute bundled chat templates and alternate template keys, including `tokenizer.chat_template.tool_use`, `chat_template.json`, `tokenizer_config.json` lists, and `additional_chat_templates/`. WeightSentry extracts all of them in L1, rejects unpinned alternates in L2, and pins runtime templates through `scripts/llama-server-pinned.sh`.
- [Splunk](https://www.splunk.com/en_us/blog/security/gguf-llm-security-inference-time-poisoning-templates.html) demonstrated HTTP Range inspection of GGUF templates at scale. L0 follows that approach.
- GGUF container abuse includes inflated `general.alignment` padding, non-zero header padding, end-of-file binary or ZIP polyglot overlays, and BPE `UNUSED` merge conflicts where `token_type == 5`. L0 and L1 check these conditions. See [`gguf-radar`](https://github.com/Root0ne/gguf-radar) and the Malspark post above for related work.
- Microsoft Research's Lazarus paper, [`arXiv:2611.15118`](https://arxiv.org/abs/2611.15118), introduced five Appendix-D weight-space features, `F1` through `F5`, to detect sparse SwiGLU sleeper-agent edits in the final MLP layer. The paper reports 98.16% area under the ROC curve, 91.43% true-positive rate, and 9.68% false-positive rate for a logistic regression over those five features. WeightSentry's `lazarus.py` computes the same five features, but it classifies with fixed heuristic thresholds instead of that logistic regression. The paper's metrics do not apply to `lazarus.py`. We have not measured its hit and false-positive rates.

### Limitations

1. L3 Lazarus X-Ray is a triage signal, not proof of safety. A `CLEAN` result does not rule out distributed multi-layer edits, LoRA or full-finetune backdoors, or non-SwiGLU architectures. Pruned or quantized models may trigger false positives, and we have not measured the false-positive rate of WeightSentry's heuristic.
2. Static analysis cannot catch every semantic prompt injection. Stage-2 rules match only known patterns. Hidden natural-language instructions or obfuscated triggers require human diff inspection, optional Stage-3 Quarantine-LLM review, and runtime pinning against an audited official baseline.
3. We tested the v0.2 checks on small synthetic files only. We have not measured their false-positive rate on real published models. Legitimate models that use `suppress_tokens`, custom tokenizer normalizers, or non-contiguous tensor layouts may produce `REVIEW` or `BLOCKED`.
4. L4 capability isolation remains your primary defense. Do not grant an untrusted or community-repacked model unrestricted shell, network, or secret access because L0 through L3 passed.

---

## Roadmap

Version `0.1.0` implemented the remote Hugging Face scan, container checks, chat-template intake and pinning, L3 Lazarus X-Ray, and trust ledger. Version `0.2.0` adds the checks in [section 8](#8-checks-added-in-v02). Planned work for future releases:

- Version `0.3` will add weight-space checks for adapters and additional layers:
  - `xray-lora` will inspect community LoRA deltas `DeltaW = (alpha/r) * B * A` for sparse injections, abnormal scaling, and `base_model_name_or_path` mismatches.
  - Multi-layer SwiGLU and Mixture-of-Experts sweeps will inspect the last 4 to 8 layers and flag router-gate anomalies.
  - The `probe` command will run zero-tool behavioral canary checks comparing FP16 and quantized variants to detect quantization-induced backdoors.
- Version `1.0` will add multimodal, MCP, and provenance checks:
  - Multimodal checks will diff vision-projector `mmproj` weights and audit `preprocessor_config.json` and audio-codec adapters.
  - `scan-mcp` will apply the L2 diff, static scanner, Quarantine-LLM, and SHA-256 pinning engine to MCP `tools/list` snapshots.
  - Optional OpenSSF `model-signing` or Sigstore verification will pair with CycloneDX ML-BOM export from the L5 trust ledger.

---

## License

WeightSentry uses the MIT License. See [`LICENSE`](LICENSE).
