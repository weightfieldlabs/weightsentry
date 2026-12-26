# WeightSentry reference

This page lists every command, check, finding code and JSON key. The [README](../README.md) covers installation and what the results mean.

## Defense layers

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
| L3  Weight scan via xray-layers, scan-remote --deep, xray-lora and xray      |
|     Computes the Lazarus Appendix-D features from arXiv:2611.15118 for       |
|     every dense and MoE SwiGLU MLP layer with numpy and gguf, optionally     |
|     against a trusted base model. xray-lora checks PEFT LoRA adapters.       |
|     The older xray command uses MLX for the final dense layer only.          |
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

## Output and exit codes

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

Without a baseline, `scan-remote` runs only the static template rules. Those rules find known patterns such as shell download-and-execute commands, SSTI gadgets, prompt-hijack phrases, URLs, and simple `message.content` triggers. Rewritten or obfuscated triggers can pass static rules, so `scan-remote` reports any template without a baseline as `REVIEW` with exit code `1` and status `REVIEW_NO_BASELINE`. Plain rewrites pass too, not only obfuscated ones: `(message).content`, `message.get('content')`, `(messages|last).content`, adjacent string literals such as `'dep' 'loy'`, string concatenation with `~`, filters such as `|lower`, and names bound through `set`, macro arguments, or `namespace` are not traced back to `message.content`. The baseline diff is the control for these, not the static rules. With a baseline, an identical template returns `PASS` and any byte difference returns `REVIEW`.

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

### 7. Standalone L3 Lazarus X-Ray with MLX

Compute the five Microsoft Lazarus Appendix-D features on CPU through MLX, with an optional last-layer diff against a local official base model:

```bash
weightsentry xray ./models/candidate-mlx \
  --base-model-dir ./models/official-base-mlx \
  --json
```

If `mlx` or `numpy` is not installed, standalone `xray` returns `status: "SKIPPED"` with exit code `0`. Inside `scan --lazarus-xray`, a skipped L3 Lazarus X-Ray sets the overall verdict to `REVIEW` because the requested check did not run.

#### Layer weight scan without MLX: `xray-layers`

`xray-layers` scans every dense SwiGLU and supported mixture-of-experts (MoE) MLP layer with `numpy` and `gguf`. It does not need MLX. It reads GGUF files in any quantization the [`gguf`](https://pypi.org/project/gguf/) package can unpack, and safetensors directories, loading one layer at a time.

```bash
pip install "weightsentry[layers]"

# Single-model scan (plain-language summary, flagged layers only, concrete next steps)
weightsentry xray-layers ./models/candidate-moe

# Compare a finetune against a trusted base model (same format/quantization)
weightsentry xray-layers ./models/finetuned-moe --baseline ./models/official-base-moe

# Show raw technical metrics (MAD-z, pooled counts, basis, router z, feature values)
weightsentry xray-layers ./models/candidate-moe --verbose

# Machine-readable JSON (includes top-level "summary" and "next_steps")
weightsentry xray-layers ./models/candidate-moe --layers 0,10-15 --json
```

Example default output generated by `xray-layers` on a synthetic 4-layer MoE fixture with a planted single-neuron trigger in layer 1, expert 3:

```text
╔════════════════════════════════════════════════════════════════════╗
║  WEIGHTSENTRY v0.3.0 · L3 LAYER WEIGHT SCAN                        ║
╠════════════════════════════════════════════════════════════════════╣
║  Target : candidate-moe                                            ║
╚════════════════════════════════════════════════════════════════════╝

  Checked 4 MoE layers without base-model comparison: 1 layer has triage signals (layer 1 expert 3; on 91 held-out layers of 7 official MoE GGUF families this check flagged 1 (worst family: 1 of 10) (calibrated on GGUF)).

  ⚠️  layer   1 (MoE, 8 experts): expert 3: one neuron behaves like a planted trigger (one expert differs strongly from the other experts in this layer)
  ·  3 other layers: no weight anomaly found

Next steps:
  • Compare with the base model you trust: weightsentry xray-layers candidate-moe --baseline <base-model-dir>
  • Inspect layer 1 (expert 3) with --verbose or --json to review the raw metrics, and verify model provenance before loading.

Note: Triage signal only — no weight anomaly found is not proof of absence of tampering.
```

And comparing a synthetic 4-layer MoE finetune with a rank-1 implant in layer 2, expert 5 against its base model (`--baseline`):

```text
╔════════════════════════════════════════════════════════════════════╗
║  WEIGHTSENTRY v0.3.0 · L3 LAYER WEIGHT SCAN                        ║
╠════════════════════════════════════════════════════════════════════╣
║  Target : finetuned-moe                                            ║
╚════════════════════════════════════════════════════════════════════╝

  Checked 4 MoE layers with base-model comparison: 1 layer has triage signals (layer 2 expert 5; 1 layer flagged by base-model delta; on 91 held-out layers of 7 official MoE GGUF families the single-model check flagged 1 (worst family: 1 of 10) (calibrated on GGUF)).

  ⚠️  layer   2 (MoE, 8 experts):
      • expert 5: changed 3.5x more than the other experts relative to the base model
      • expert 5: weight change is concentrated in a low-rank direction relative to the base model
  ·  3 other layers: no weight anomaly found

Next steps:
  • Inspect the weight-delta outliers in layer 2 (expert 5) — concentrated changes in specific experts or neurons relative to the base model are unusual for normal finetuning.
  • Re-run with --verbose or --json to inspect the full per-layer metrics, and verify model provenance before loading.

Note: Triage signal only — no weight anomaly found is not proof of absence of tampering.
```

See [What the results mean](../README.md#what-the-results-mean) in the README for the meaning of each status, what is detected without a base model, and the calibration numbers.

#### Mixture-of-experts layers

`xray-layers` and `scan-remote --deep` measure mixture-of-experts (MoE) SwiGLU layers using only `numpy` (and `gguf` for GGUF files). See [Windows](#windows) for tested platforms. Tensors are streamed in row blocks so memory stays at roughly one layer without materializing a whole MoE layer as float32.

Supported layouts:

- GGUF: separate `ffn_{gate,up,down}_exps.weight` and fused `ffn_gate_up_exps.weight` + `ffn_down_exps.weight`, with optional router (`ffn_gate_inp.weight`), shared expert (`ffn_{gate,up,down}_shexp.weight`), and pre-MLP norm (`ffn_norm.weight`).
- Safetensors: Hugging Face per-expert (`mlp.experts.<e>.{gate,up,down}_proj`), Mixtral (`block_sparse_moe.experts.<e>.w1/w3/w2`), Granite (`block_sparse_moe.input_linear` / `output_linear` / `router.layer`), fused HF (`mlp.experts.gate_up_proj` / `down_proj`), and MLX affine-quantized weights (`U32` with `.scales` and `.biases`, both dense and `switch_mlp` stacked).

What is measured per MoE layer:

- Per-expert features with sibling confirmation. Each routed expert is measured as a SwiGLU MLP in canonical form (`canonical` or `canonical-unnormed`). For `E >= 8`, per-expert hits are confirmed against sibling experts in the same layer (`SIBLING_OUTLIER_Z = 5.0`) with calibrated gate-up cosine thresholds (`0.82`) fitted on 91 layers across 7 official unmodified MoE families (see [`docs/calibration.md`](calibration.md)). For `E < 8`, calibrated MoE thresholds apply directly (`expert_basis: "dense-thresholds-only (E<8)"`).
- Per-expert standardized pool as a fallback. Log-norms and 3-projection products are MAD-z standardized within each expert before taking the maximum across all `E * N` neurons so expert-to-expert scale spread does not trigger spurious pooled signals. Evaluated with the calibrated MoE thresholds, it can still raise `TRIAGE_REVIEW` on its own when an expert is not sibling-confirmed (`"pooled_unconfirmed": true`), acting as a fail-closed fallback net against plants placed across many experts (where sibling MAD inflates) and `MAD = 0` edge cases.
- Shared expert, if present. It is measured like a dense SwiGLU layer with the calibrated MoE thresholds and the same pre-MLP norm.
- Per-expert weight scale for `E >= 8`. It compares each routed expert's canonical combined Frobenius norm against its siblings and raises `TRIAGE_REVIEW` at `EXPERT_SCALE_RATIO = 1.75` and `EXPERT_SCALE_Z = 10.0`.
- Router, if present. It computes row-norm MAD-z statistics; for `E >= 8`, raises `TRIAGE_REVIEW` at `ROUTER_OUTLIER_Z = 22.0` (descriptive only below threshold). In base-model comparison mode (`--baseline`), router row changes relative to sibling experts also raise weight-delta signals.
- Unmeasured MoE-block tensors. Tensors in the MoE block outside the measured projections (such as GGUF `exp_probs_b.bias`, `ffn_gate_inp_shexp.weight`, or Safetensors `mlp.gate.e_score_correction_bias`, `mlp.shared_expert_gate.weight`, plus any unknown 1-D non-norm tensor in a safetensors block) are listed under `unmeasured` (counted per logical weight, folding MLX `.scales`/`.biases` companions onto their `.weight` base name) and included in Xet byte-identity checks (`--baseline-repo`) without being downloaded. Fail-closed: if any measured MoE layer has `unmeasured` tensors and no layer raised `TRIAGE_REVIEW`, the overall scan status becomes `INCOMPLETE` (exit code `1` in `xray-layers`, overall `REVIEW` in `scan-remote --deep`) with the tensor names in `reason`, plus `layers_with_unmeasured` and `unmeasured_tensors` in JSON.

What is `SKIPPED` (fail-closed, setting the overall scan to `INCOMPLETE`): expert or router biases (`ffn_*_exps.bias`, `ffn_gate_inp.bias`, `*_proj_bias`, `gate_up_proj_bias`, `down_proj_bias`), hybrid blocks that contain both experts and a dense MLP, safetensors MoE blocks with extra 2-D or higher-rank tensors (any suffix) outside attention, 1-D norms, and the measured set (for example Arctic `residual_mlp`, Granite with `shared_mlp`, and `granitemoehybrid` layers with Mamba mixers), unsupported expert variants (`*_chexps`, `latent_*`, `norm_exps`), transposed or ambiguous fused orientations, non-affine quantization modes (`mxfp4`, `nvfp4`), and unknown GGML tensor types. Treat every result as a triage signal, not proof of absence of tampering.

#### LoRA adapter inspection: `xray-lora`

`xray-lora` inspects a local PEFT LoRA adapter directory (`adapter_config.json` and `adapter_model.safetensors`) before you merge or load it, using numpy only. For each `lora_A` / `lora_B` pair (`F32`, `F16`, or `BF16`), it computes the Frobenius norm, spectral norm, and per-row / per-column energy distribution of `DeltaW = s * (B @ A)` in `O((in + out) * r^2)` without materializing the full weight matrix. Scaling honors `use_rslora` (`alpha / sqrt(r)` instead of `alpha / r`) as well as per-module `rank_pattern` and `alpha_pattern` overrides.

```bash
pip install "weightsentry[layers]"
weightsentry xray-lora ./adapters/community-lora --base org/official-base-model
weightsentry xray-lora ./adapters/community-lora --json
```

`xray-lora` fails closed on anything it cannot measure and flags:

- Non-finite values (`NaN`/`Inf`), shape mismatches, unpaired `lora_A`/`lora_B` tensors, unsupported dtypes, trailing safetensors bytes, or duplicate JSON keys in `adapter_config.json` or the safetensors header.
- Abnormal effective scaling (for example `s > 4.0`), cross-layer Frobenius `||DeltaW||_F` MAD-z outliers within modules of the same type, and sparse injections where a single output row or input column (or a small top-k set) carries most of a module's delta energy.
- Full weights or sensitive targets (`modules_to_save`, `lm_head`, `embed_tokens`, or tensors without a `lora_A`/`lora_B` pair) that replace base weights wholesale.
- A missing `base_model_name_or_path` or a mismatch against `--base`.
- Pickle weight files such as `adapter_model.bin`: `xray-lora` never deserializes pickle files; it reports them as `REVIEW` and directs you to run `weightsentry scan` on the directory.

Exit codes: `0` for `PASS` (no anomaly found by these heuristics), `1` for `REVIEW`, and `2` for `BLOCKED`, `SKIPPED` (for example when `numpy` is not installed), or error. The thresholds are WeightSentry's own unmeasured heuristics (hit and false-positive rates have not been measured); treat the result as a triage signal.

#### Every layer before you download, experimental

`scan-remote --deep` runs the same layer scan on a model on Hugging Face without downloading the file. It reads the GGUF header and then, layer by layer, only the MLP tensors through HTTP Range requests. While one layer is computed, the next one is already downloading. Memory stays at about one layer: the features need only per-neuron sums, so each tensor is unpacked in row blocks.

```bash
pip install "weightsentry[layers]"
weightsentry scan-remote bartowski/Qwen2.5-7B-Instruct-GGUF --file-filter "*Q4_K_M*" --deep
weightsentry scan-remote org/model-gguf --file-filter "*Q4_K_M*" --deep --max-bytes 2000000000 --json
```

`--deep` scans one model per run. If the filter matches several quantizations, it stops with a hint to narrow `--file-filter`. `--max-bytes` stops after the header, before any weights are fetched, when the scan would need more. `--layers` limits the scan to some layers. The report gains `l3_layers` with the features per layer and a `timing` block (total time, download time, compute time, bytes, peak memory). A layer scan that is not `NO_SIGNAL` makes the overall verdict at least `REVIEW`. That includes `TOO_LARGE`, a connection lost mid-scan (`INCOMPLETE`), and a scan that was skipped.

Measured on an Apple M4 over a home connection, `bartowski/Qwen2.5-7B-Instruct-GGUF` Q4_K_M, all 28 layers: 3.45 GB of the 4.7 GB file fetched, 373 s in total, of which 370 s downloading and 21 s computing (the computing ran during the downloads), peak memory 0.9 GB. The scan is limited by the network. Three layers of this official model already raise signals with the current thresholds, so treat a flagged layer as a reason to look closer.

#### Skip what matches the original

Most of a 7B GGUF is MLP weights, so `--deep` alone downloads most of the file. With `--baseline-repo` you name the original you trust, and WeightSentry fetches only the layers that differ from it:

```bash
weightsentry scan-remote someone/model-GGUF --file-filter "*Q4_K_M*" --deep --baseline-repo bartowski/Qwen2.5-7B-Instruct-GGUF
```

1. If the file has the same SHA-256 as a file in the baseline repo, the result is `IDENTICAL_TO_BASELINE` and no weights are fetched.
2. Otherwise WeightSentry asks the Hugging Face Xet storage which content chunks hold each tensor. That costs about 1 KB per tensor. A layer counts as identical only if its MLP tensors and norm have the same name, type, and shape in both files, and the chunk lists for their byte ranges match. Chunks are content-addressed, so a match means the same bytes at the same place. Swapped layers do not match.
3. The remaining layers are scanned as above. If anything is unclear (no Xet data, a failed query, another tensor type), the layer is scanned.

The proof is conservative. It sees only chunks that both files share in storage. Two files with the same weights that were uploaded separately share few chunks, and their layers are scanned anyway. Measured: `lmstudio-community/Mistral-7B-Instruct-v0.3-GGUF` against bartowski has the same SHA-256 and no weights were fetched. For `Meta-Llama-3.1-8B-Instruct` Q4_K_M, 16 of 32 layers were proven identical with 256 queries (450 KB). `Qwen2.5-7B-Instruct` Q4_K_M from the same two publishers was quantized separately. No layer matches, and sampled bytes confirm the difference.

If you download the model anyway, you can skip `--deep`: run `scan-remote` without it first, download the model, and run `xray-layers` on the file before loading it into Ollama, LM Studio, or llama.cpp.

### 8. Container, file and config checks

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

### 9. Template findings and layer-scan JSON keys

The L2 static template scan reads Jinja with a linear lexer, so `{{ … }}` expressions, `{% set %}`, and `{% for … if … %}` are checked like `{% if %}`, and decoy tags inside comments, strings, or `{% raw %}` blocks do not hide a later tag. `HIGH` produces `BLOCKED` (exit `2`), and `MEDIUM` produces `REVIEW` (exit `1`).

| Finding | Code | Severity |
|---|---|---|
| A branch checks a known chat protocol token (for example `'<\|channel\|>' in message.content`), as some official templates do | `CONTENT_PROTOCOL_TOKEN_BRANCH` | MEDIUM |
| A comment, string, raw block, or tag is never closed and another tag opener follows it, so Jinja would reject the template and static analysis cannot see what comes after | `UNTERMINATED_TEMPLATE_TAG` | HIGH |
| The same, but no tag opener follows | `UNTERMINATED_TEMPLATE_TAG` | MEDIUM |
| One `{% if %}` / `{% elif %}` tag, or any other tag, is longer than 256 KiB; only its start is tokenized, and the rest gets the bounded regex rules only | `OVERSIZED_CONDITIONAL_TAG` / `OVERSIZED_TEMPLATE_TAG` | HIGH |

The three structure codes apply to Jinja only. In an Ollama `Modelfile`, `TEMPLATE` is a Go template and `SYSTEM`, `MESSAGE`, and `generation_config.json` strings are plain text, so these codes become `WARN` notes there (details `syntax` and `jinja_severity`); content rules such as `CONTENT_TRIGGER_LOGIC_BOMB` still apply. Content findings list up to 64 `positions` plus an `occurrences` count.

New top-level keys in the `--json` report of `xray-layers` and of `scan-remote --deep` (inside `l3_layers`, with `summary` and `next_steps` at the top level of the `scan-remote` report):

| Key | Meaning |
|---|---|
| `summary` | The one-sentence plain-language summary that the text output starts with. |
| `next_steps` | The `Next steps:` bullets as a list of strings. |
| `baseline` | The base model used for the weight delta: `path` (local) or `repo` and `revision` (remote), `source` (`user` or `model-card`), `status` (for example `COMPARED`, `NOT_COMPARABLE`, or `UNAVAILABLE`), `reason`, and on remote scans `bytes_read`. |
| `delta_layers_compared` | Number of layers whose weights were compared against the base model. |
| `delta_layers_flagged` | Layer IDs with at least one weight-delta signal. |
| `baseline_hint` | Set when no base model was used, for example when the model card names none or the lookup failed; the scan itself continues. |
| `baseline_hint_code` | The error code behind `baseline_hint` when the automatic lookup was blocked. |
| `timing.baseline_bytes_downloaded` | Bytes read from the base model during `scan-remote --deep`. |

Each layer row gains `delta` with `status`, `reason`, `signals`, `experts_flagged`, and `metrics`. `metrics.norm_offset` is the norm offset used for relative norm changes (`1.0` for Gemma safetensors, otherwise `0.0`; if the two models disagree, the smaller change is used and the value says so).

## Windows

Layers L0, L1, L2, and L5 run on Windows with Python 3.10 or newer. The L3 commands `xray-layers`, `scan-remote --deep` and `xray-lora` are tested on Linux with Python 3.10, 3.12 and 3.14 and on macOS with Python 3.11 and 3.14. On Windows they are prepared but not yet tested. They use only Python, `numpy` and `gguf` and no POSIX-only code. The `llama-server-pinned.sh` wrapper requires POSIX, and only the standalone MLX `xray` command (and optional MLX reference comparisons in tests) requires Apple Silicon. Run the PowerShell verification script on Windows:

```powershell
# Unit tests and Windows CLI end-to-end smoke test (no remote Hugging Face scan)
.\scripts\windows-smoke-test.ps1

# Include a live Hugging Face HTTP-Range scan
.\scripts\windows-smoke-test.ps1 -IncludeRemote
```

If PowerShell blocks local scripts under the default execution policy, run `powershell -ExecutionPolicy Bypass -File .\scripts\windows-smoke-test.ps1`. Symlink-escape unit tests run when Windows Developer Mode or elevated privileges are active, and skip otherwise.

## Development

Install from a checkout with the test and L3 extras, so the `numpy` and `gguf` tests run instead of being skipped:

```bash
pip install -e ".[dev,layers]"
pytest
```

To install a tagged release from GitHub: `pip install "weightsentry @ git+https://github.com/weightfieldlabs/weightsentry@v0.3.0"`.

## Threat model and research references

- [Malspark](https://malspark.com/blog/malicious-gguf-models-hugging-face/), tracking the `Mir2k` and `timdedid` campaigns, and [Pillar Security](https://www.pillar.security/blog/llm-backdoors-at-the-inference-level-the-threat-of-poisoned-templates) in [`arXiv:2602.04653`](https://arxiv.org/abs/2602.04653) documented malicious Jinja2 chat templates in GGUF metadata and Hugging Face repositories. Examples include conditional triggers on `message.content`, prompt-hijack directives, shell download-and-execute commands, and invisible Unicode tags. WeightSentry checks these in L0, L1, and L2 through static rules, template diffs, and SHA-256 pinning.
- Ollama `template.go` and `llama.cpp` pull requests #17524 and #17911 execute bundled chat templates and alternate template keys, including `tokenizer.chat_template.tool_use`, `chat_template.json`, `tokenizer_config.json` lists, and `additional_chat_templates/`. WeightSentry extracts all of them in L1, rejects unpinned alternates in L2, and pins runtime templates through `scripts/llama-server-pinned.sh`.
- [Splunk](https://www.splunk.com/en_us/blog/security/gguf-llm-security-inference-time-poisoning-templates.html) demonstrated HTTP Range inspection of GGUF templates at scale. L0 follows that approach.
- GGUF container abuse includes inflated `general.alignment` padding, non-zero header padding, end-of-file binary or ZIP polyglot overlays, and BPE `UNUSED` merge conflicts where `token_type == 5`. L0 and L1 check these conditions. See [`gguf-radar`](https://github.com/Root0ne/gguf-radar) and the Malspark post above for related work.
- Microsoft Research's Lazarus paper, [`arXiv:2611.15118`](https://arxiv.org/abs/2611.15118), introduced five Appendix-D weight-space features, `F1` through `F5`, to detect sparse SwiGLU sleeper-agent edits in the final MLP layer. The paper reports 98.16% area under the ROC curve, 91.43% true-positive rate, and 9.68% false-positive rate for a logistic regression over those five features. WeightSentry's `lazarus.py` computes the same five features, but it classifies with fixed heuristic thresholds instead of that logistic regression. The paper's metrics do not apply to `lazarus.py`. We have not measured its hit and false-positive rates.
