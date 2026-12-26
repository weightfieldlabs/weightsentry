---
title: SECURITY.md
description: Security policy, disclosure workflow, design invariants, and non-goals for weightsentry.
created: 2026-12-04
updated: 2026-12-25
---

# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `0.3.x` | Yes |
| `0.2.x` | Yes |
| `0.1.x` | Yes |

## Reporting a Vulnerability

Please **do not** disclose security vulnerabilities, parser bypasses, or SSRF/path-traversal issues in public issues or pull requests.

1. Report privately via the hosting platform's private vulnerability reporting (on GitHub: the repository's **Security** tab → **Report a vulnerability**).
2. Include a minimal reproduction case (e.g., crafted GGUF header bytes, template snippet, or manifest scenario), expected vs. actual verdict, and affected `weightsentry` version.
3. We aim to acknowledge reports within 72 hours and provide a coordinated fix + regression test before public disclosure.

---

## Security Design Invariants

`weightsentry` is designed around strict fail-closed invariants:

1. **Fail-Closed Gate Semantics**
   - Missing manifests, a missing trust ledger (`verify-ledger`), corrupted JSON, unparseable container headers, SHA-256 mismatches, shadowed or unpinned extra template variants, or invalid inputs raise `GateError` and exit with code `2` (`BLOCKED` / Error).
   - "Nothing was checked" is never reported as clean: a remote repo or `--file-filter` without any `.gguf` match is `BLOCKED`; an empty trust ledger and a requested but skipped L3 X-Ray are `REVIEW` (exit `1`).
   - `--json` output is strict RFC 8259 JSON (non-finite floats are emitted as strings), including usage errors.
   - Parser differentials are `BLOCKED`: duplicate GGUF metadata keys or tensor names, duplicate keys in any JSON file, and misaligned, overlapping or gapped tensor layouts (GGUF and safetensors), and non-zero bytes in GGUF alignment padding (in the header, between tensors and after the last tensor). Safetensors files must end exactly after the last tensor. Loader file names are matched without regard to case; case variants and names that differ only in case are at least `REVIEW`. Two loaders must never see different values or bytes.
   - `WEIGHTSENTRY_PIN_DISABLE=1` is never enabled by default and always emits a `CRITICAL` structured log record to `stderr`.
2. **Deterministic Rules Beat LLMs (Zero Tools in Quarantine-LLM)**
   - Stage-2 deterministic static findings (`CRITICAL` / `HIGH`) can **never** be downgraded or overridden by Stage-3 LLM output.
   - Stage-3 Quarantine-LLM requests pass **zero tools** (`tools` omitted), wrap untrusted template diffs inside a freshly generated random cryptographic nonce boundary (`secrets.token_hex`), and treat non-JSON or unreachable responses conservatively as `REVIEW`.
3. **SSRF & Network Egress Protections**
   - L0 `scan-remote` enforces an HTTPS allowlist restricted to official Hugging Face hosts by default. Non-default hosts require an explicit `--allow-custom-host` opt-in.
   - HTTP tokens are read from environment variables (`--hf-token-env`, `WEIGHTSENTRY_LLM_API_KEY`) and are never logged or accepted as raw CLI flags.
   - L2 Quarantine-LLM URLs validate scheme (`http`/`https`) and host before dispatch.
4. **Path Containment & Symlink Rejection**
   - L2 template pinning rejects path traversal (`..`, `/`, `\`) in manifest filenames and enforces strict parent-directory containment after path resolution to block symlink escapes.
   - L3 Lazarus X-Ray validates that every shard referenced by `model.safetensors.index.json` resolves strictly inside the target model directory.
   - L5 Trust Ledger refuses symlink ledger files and performs atomic writes via unique sibling `.tmp` files + `fsync` + `os.replace`.
5. **Zero Untrusted Code Execution**
   - Pickle streams are inspected purely via `pickletools.genops` against a strict `GLOBAL` / `STACK_GLOBAL` allowlist—`pickle.loads` is never called. Files are routed by their first bytes, like `np.load` and `torch.load`, not by extension: a pickle in front of a ZIP/NPZ, a renamed pickle, a `.npy` without the NumPy magic and NumPy object arrays all go through the pickle scanner. A file whose extension and content disagree is at least `REVIEW`. The walker enforces opcode, memo, and stack limits.
   - Custom Python files (`*.py`) and `auto_map` declarations in any `*config.json` are flagged statically and never imported or executed; `auto_map` references into another repository are `HIGH`.
   - GGUF and Safetensors headers enforce strict upper bounds on declared header/string/array sizes to prevent memory exhaustion on hostile inputs.

---

## Explicit Non-Goals

- **Not a formal proof of backdoor absence:** L3 X-Ray computes the five weight features from Lazarus (`arXiv:2611.15118`, Appendix D) but decides with its own heuristic thresholds. The paper's detector metrics (AUROC 98.16%, FPR 9.68%, from a logistic regression over the same features) do **not** describe WeightSentry; WeightSentry's own rates are not measured. It is a triage signal, not a guarantee against weight-space trojans.
- **Not a complete template-injection detector:** the Stage-2 static scanner only matches known patterns. Only an exact SHA-256 match against a pinned baseline proves a template unchanged.
- **Not a substitute for runtime sandboxing (L4):** `weightsentry` does not sandbox model inference processes, containers, or downstream agent tool calls. Always pair supply-chain checks with least-privilege runtime isolation.
- **Not a malware antivirus for arbitrary executables:** Binary signature scanning focuses on container polyglots and overlays in model files, not general-purpose endpoint EDR.
