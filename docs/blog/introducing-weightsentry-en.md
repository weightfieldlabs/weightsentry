---
title: introducing-weightsentry-en.md
description: Launch blog post (English) introducing WeightSentry, an MIT-licensed supply-chain security gate for local GGUF, Safetensors, and MLX models.
created: 2026-12-04
updated: 2026-12-06
---

![WeightSentry — Defense-in-Depth Supply-Chain Gate for Local AI](../../assets/weightsentry-banner.png)

# Why "Just Local Weights" Isn't Safe Anymore — Introducing WeightSentry

For years, running local LLMs came with a comforting rule of thumb: **avoid `.pkl` / PyTorch pickle files, stick to `.gguf` and `.safetensors`, and you are safe.** After all, those formats only store inert numbers, right?

Between late 2025 and late 2026, that mental model broke down completely. Real-world campaigns and security research exposed four independent layers where attackers hide malware, prompt injections, and persistent backdoors inside "safe" model downloads — often invisible to Hugging Face's scanners, invisible on the web UI, and invisible in standard benchmarks.

Today we are open-sourcing **[WeightSentry](../../README.md)** (MIT): a zero-dependency Python CLI (`Python 3.10+` stdlib core, optional Apple Silicon MLX extra) that puts deterministic, fail-closed supply-chain gates in front of every local GGUF, Safetensors, and MLX model before a single byte touches your inference runtime.

---

## Why We Built It: Four Blindspots in the Local AI Supply Chain

![The 4 Hidden Attack Surfaces of a Local AI Model](assets/01-local-ai-attack-surface.png)

### 1. Platform & Hub Blindspots
Most teams assume that if a Hugging Face repo shows no malware warning and looks normal on the model card, the files inside are safe. Two documented blindspots break that assumption:

- **The 2 GB scanner ceiling:** Hugging Face's built-in malware scanning only covers files smaller than 2 GB, so typical multi-GB GGUF quants are not scanned by the hub at all.
- **The first-file UI preview blindspot ([Pillar Security](https://www.pillar.security/blog/llm-backdoors-at-the-inference-level-the-threat-of-poisoned-templates)):** The web UI previews the chat template of only the first GGUF file in a repo. An attacker can leave file `#1` clean and embed a poisoned Jinja chat template inside file `#2` (such as the popular `Q4_K_M` quant) — completely invisible unless you inspect every binary individually.

In November 2026, Malspark documented an active campaign working this window: on 22 November it created 14 repos, twelve of them empty placeholders named after expected model releases — slots that can be filled with a poisoned model later.

### 2. Binary Container Hiding Spots (GGUF, Safetensors, Pickle)
Even without pickle, model containers offer generous dead space. Research from Malspark (`Mir2k` / *ollie* RAT) and `@Root0ne/gguf-radar` demonstrated how payloads survive inside valid, loadable models:

- **EOF tail overlays & raw Deflate streams:** Appending an 11.47 MB executable or raw `DeflateStream` payload after the last GGUF tensor still loads cleanly in standard runtimes.
- **GGUF + ZIP polyglots:** A single file can be valid GGUF from the front and a valid ZIP archive from the end — loading as an LLM while simultaneously being importable in Python via `zipimport`.
- **Padding, zero-scale blocks & `UNUSED` BPE tokens:** Oversized alignment gaps, zero-scale quantization blocks, and manipulated vocabulary tokens (`[UNUSED...]`) can smuggle arbitrary bytes or hijack prompt tokenization.
- **Legacy Pickle & `auto_map`:** Older checkpoints and Hugging Face `trust_remote_code` `auto_map` hooks still turn model loading into direct remote code execution.

### 3. Inference-Time Poisoned Chat Templates
Modern local inference servers silently execute untrusted Jinja2 templates stored inside model metadata between API validation and token generation (`llama.cpp` enabled `--jinja` by default in PRs `#17524` (server) / `#17911` (CLI); Ollama's `template.go` matches model templates against its built-in templates by Levenshtein distance, with a cut-off of 100).

Chat templates are long, dense Jinja programs, so manual review is error-prone. Attackers don't even need shell commands or URLs in the template: a logic bomb can inspect `message.content` for a trigger phrase (in the `timdedid` campaign documented by Malspark, the phrase "What is" makes the template insert a `[SYSTEM DIRECTIVE]`) or inject quiet natural-language instructions that steer an agent's tool calls only in certain situations.

### 4. Weight-Space Backdoors (Microsoft *Lazarus*)
In November 2026, Microsoft Research published *Lazarus* ([`arXiv:2611.15118`](https://arxiv.org/abs/2611.15118)), showing that a stealthy agent backdoor can be implanted into **just 6–7 dormant neurons** in the final SwiGLU MLP layer using as few as 23 training samples.

- It requires **no** chat template edit and **no** binary overlay, so clean re-templating does not remove it.
- The paper reports attack success rates of 98.80% and 99.70%, and that benchmark scores such as AIME 2025 and Terminal-Bench 2.1 stay close to the original model (reported for Qwen3.6-27B). It also reports transfer experiments to other agent harnesses (see the paper for the exact setup).
- The paper's Appendix-D detector — a logistic regression over five weight features — reports **98.16% AUROC**, **91.43% TPR** and a **9.68% false-positive rate**. That makes it a triage signal, *never* proof that a model is backdoor-free. WeightSentry computes the same five features but decides with its **own fixed heuristic thresholds**; the paper's numbers do not apply to WeightSentry, and WeightSentry's own detection and false-positive rates have **not been measured**.

---

## How WeightSentry Defends the Chain (L0–L5)

Rather than relying on a single heuristic scanner, WeightSentry enforces defense-in-depth across six layers. Every gate fails closed and outputs deterministic exit codes (`0` clean, `1` review/warning, `2` blocked) plus machine-readable JSON for CI/CD.

![WeightSentry Defense-in-Depth Pipeline: L0 through L5](assets/02-weightsentry-defense-layers.png)

- **L0 — Pre-Download Remote Range Gate (`scan-remote`):** Inspired by Splunk's HTTP Range approach, WeightSentry enumerates **every** GGUF in a Hugging Face repo (following the tree API's pagination) and inspects each one over HTTPS Range requests before downloading gigabytes of weights — reading the header and chat templates, comparing the exact end of file implied by the tensor table with the remote file size (so appended overlays are caught even without a known signature), and flagging cross-file template mismatches. A repo or `--file-filter` with zero matching GGUFs is blocked, never reported as clean. Strict SSRF host allowlisting and redirect re-validation are built in.
- **L1 — Local Binary & Container Gate (`scan`):** Recursively inspects GGUF files (EOF tail overlays, alignment padding, ZIP polyglots, `UNUSED` BPE token/merge conflicts, embedded Jinja), Safetensors headers/tails, Pickle opcodes via `pickletools` (zero deserialization, zero `eval`) — detected by content, so `.ckpt`, `.joblib` or renamed pickles are not skipped — and `auto_map` code-execution hooks in any `*config.json`.
- **L2 — Fail-Closed Template Pinning & 3-Stage Intake (`pin`, `verify-pin`, `scan`):** Locks approved official chat templates (`chat_template.jinja`, `chat_template.json`, `tokenizer_config.json`, `processor_config.json`; unpinned `additional_chat_templates/` are rejected) via SHA-256 manifests and read-only (`0444`) permissions, paired with a hardened `llama-server-pinned.sh` wrapper that sets `--jinja` with the pinned `--chat-template-file` itself and rejects caller-supplied `--chat-template` / `--chat-template-file` / `--no-jinja` overrides.
- **L3 — Lazarus Weight X-Ray (`xray`, optional `[mlx]`):** Computes Microsoft's Appendix-D 5-feature SwiGLU detector on the final MLP layer of Apple Silicon MLX models using **CPU-only** execution (no GPU contention with running services).
- **L4 — Capability Isolation (Architecture Boundary):** Enforced by your agent harness — untrusted community weights never get raw shell or network tools without a deterministic tool firewall and human approval.
- **L5 — Continuous Trust Ledger (`verify-ledger`):** Records a streamed full-file SHA-256 of every file in the model directory (weights, configs, tokenizer, templates) into a verify ledger so silent re-pulls or post-intake drift break CI or cron. An optional `--fast` mode only hashes the first and last 64 KiB per file and says so in its output.

---

## Deep Dive: Auditing New Templates Without Falling for Prompt Injection

Pinning blocks any byte-level change to the pinned template surfaces of a known model family. But what happens when you legitimately need to onboard a *brand-new* model or inspect a modified template?

![3-Stage Template Intake Pipeline](assets/03-three-stage-template-intake.png)

WeightSentry separates deterministic rules from semantic review in three strict stages:

1. **Stage 1 — Exact Unified Diff:** Compares the candidate template against your pinned official baseline. If the diff is `0 bytes (+0 / -0)`, intake passes instantly — no LLM call needed.
2. **Stage 2 — Deterministic Static Scanner (Hard Gate):** Scans for invisible Unicode Tag characters, BiDi spoofing, Jinja SSTI (`__class__`, `| reverse`, `chr`), shell/PowerShell/URL/Deflate indicators, and `message.content` logic-bomb branches.
3. **Stage 3 — Optional Tool-Less Quarantine LLM:** Sends *only* the changed diff hunk wrapped in a random per-run nonce anti-injection boundary to an isolated local OpenAI-compatible model with **strictly zero tools** (the `tools` field is omitted from the request), aimed at purely natural-language backdoors that contain no URLs or shell keywords.

One invariant is non-negotiable: **Stage 3 can only escalate — it can never downgrade a Stage 2 `BLOCKED` verdict.**

---

## Try It in 60 Seconds

Core scanning requires only Python 3.10+ (zero third-party packages). Apple Silicon users can add the optional `[mlx]` extra for Lazarus Weight X-Ray:

```bash
# Core install (zero dependencies — Python 3.10+ stdlib only)
pip install "weightsentry @ git+https://github.com/weightfieldlabs/weightsentry@v0.2.0"

# Optional: enable L3 Lazarus Weight X-Ray on Apple Silicon
pip install "weightsentry[mlx] @ git+https://github.com/weightfieldlabs/weightsentry@v0.2.0"
```

Run the pipeline on a remote repo or a local model directory:

```bash
# 1. L0: Inspect ALL GGUFs in a Hugging Face repo before downloading (progressive HTTP Range)
weightsentry scan-remote org/some-model-gguf --json

# 2. L1 + L2: Scan local directory (GGUF/Safetensors/Pickle + template diff & static gate)
weightsentry scan ./models/my-model \
  --baseline-file ./official_chat_template.jinja \
  --json

# 3. L2: Pin verified templates with SHA-256 and verify before every server launch
weightsentry pin ./official_chat_template.jinja \
  --family my_official \
  --trusted-dir ./trusted_templates \
  --provenance "upstream-official@commit-sha"

weightsentry verify-pin \
  --family my_official \
  --trusted-dir ./trusted_templates \
  --model-dir ./models/my-model

# 4. L3 (Apple Silicon + [mlx]): CPU-only Lazarus SwiGLU X-Ray
weightsentry xray ./models/my-mlx-model --json

# 5. L5: Record & verify continuous integrity across all weight shards & templates
weightsentry scan ./models/my-model \
  --record-ledger --ledger ./trust-ledger.json
weightsentry verify-ledger --ledger ./trust-ledger.json --json
```

The repository also includes a hardened `scripts/llama-server-pinned.sh` launcher and a ready-to-use `examples/gitlab-ci.yml` template for automated model-intake gates.

---

## Honest Boundaries: What WeightSentry Does — and Doesn't — Solve

Security tools lose trust the moment they overpromise. Here is our clear boundary:

- **Checked deterministically:** the Hub UI and 2 GB blindspots (L0), the GGUF/Safetensors/Pickle container tricks listed above (L1), template byte changes against a pinned baseline and runtime override flags (L2), and post-download changes to recorded files (L5, full SHA-256 by default).
- **Pattern-based, not complete:** the Stage-2 static template scanner only finds the patterns it knows. Rewritten or obfuscated triggers can pass it; only a pinned baseline (exact SHA-256) closes that gap.
- **Triage signal, not mathematical proof:** the L3 X-Ray uses the paper's five features with WeightSentry's own heuristic thresholds. Its hit and false-positive rates are not measured. A `CLEAN` score does **not** prove the absence of novel or multi-layer weight backdoors.
- **Still mandatory in your runtime (L4):** Never grant raw shell, credential access, or unapproved outbound network tools to unverified community weights. Treat local model outputs like untrusted user input at every tool boundary.

---

## Credits & Primary Sources

WeightSentry builds directly on the work of the researchers who surfaced these attack vectors:

- **Malspark** (Düzgün, Nov 2026) — [*GGUF LLM Models with Hidden Malware on Hugging Face Reached 2400+ Victims*](https://malspark.com/blog/malicious-gguf-models-hugging-face/) — `Mir2k` / *ollie* RAT & `timdedid` campaign analysis across 3.27M Hugging Face repos
- **`@Root0ne` / `gguf-radar`** — [`github.com/Root0ne/gguf-radar`](https://github.com/Root0ne/gguf-radar) ([*How It Works*](https://github.com/Root0ne/gguf-radar/blob/main/docs/how-it-works.md)) — systematic mapping of GGUF container hiding spots (header, padding, EOF overlay, zero-scale blocks, polyglots)
- **Pillar Security** — [*LLM Backdoors at the Inference Level: The Threat of Poisoned Templates*](https://www.pillar.security/blog/llm-backdoors-at-the-inference-level-the-threat-of-poisoned-templates) (first-file UI blindspot) & [*Chat Template Backdoors Across 18 Models and 4 Engines*](https://www.pillar.security/blog/from-discovery-to-large-scale-validation-chat-template-backdoors-across-18-models-and-4-engines) ([`arXiv:2602.04653`](https://arxiv.org/abs/2602.04653), [`pillar-labs/chat_template_scanner`](https://github.com/pillar-labs/chat_template_scanner))
- **Splunk** (James Hodgkinson, Feb 2026) — [*Trust at Inference Time: Investigating GGUF Model Templates at Scale*](https://www.splunk.com/en_us/blog/security/gguf-llm-security-inference-time-poisoning-templates.html) — HTTP Range pre-download GGUF inspection at scale
- **Microsoft Research / Microsoft AI Red Team** (Zeng et al., Nov 2026) — [*Lazare, veni foras: Reprogramming Dormant Neurons to Backdoor AI Agents*](https://arxiv.org/abs/2611.15118) (`arXiv:2611.15118`)

WeightSentry is licensed under **MIT**. Explore the code, run the test suite (progressive Range fetches, SSRF, polyglots, pickle opcodes, symlink escapes; the MLX X-Ray is tested against a mocked `mlx`/`numpy`, not a real model), and lock down your local model pipeline before your next `hf download`.
