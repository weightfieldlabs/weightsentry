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

WeightSentry checks a local or Hugging Face model before you load it. It reads GGUF, Safetensors, PyTorch and Pickle files, chat templates, config files, tokenizers and MLP weights. It never runs the model or unpickles a file.

The launch article is on the Weightfield Labs website in [English](https://www.weightfieldlabs.com/en/blog/weightsentry/) and [German](https://www.weightfieldlabs.com/blog/weightsentry/).

<p align="center">
  <img src="https://raw.githubusercontent.com/weightfieldlabs/weightsentry/main/assets/02-weightsentry-defense-layers.png" alt="WeightSentry defense layers: L0 remote pre-download, L1 binary and container gate, L2 template pin and intake, L3 Lazarus weight X-ray, L4 capability isolation, L5 trust ledger." width="100%" />
</p>

| Layer | Command | What it checks |
|---|---|---|
| L0 | `scan-remote` | GGUF header, embedded chat template and file tail on Hugging Face, through HTTP Range requests, before you download. |
| L1 | `scan` | File layout of GGUF, Safetensors, Pickle and NumPy files, plus config files, tokenizers and custom code. |
| L2 | `scan`, `pin`, `verify-pin` | Chat templates against a pinned official copy and against static rules for known attacks. |
| L3 | `xray-layers`, `scan-remote --deep`, `xray-lora`, `xray` | MLP weights and LoRA adapters for signs of a planted backdoor. |
| L4 | none | Sandboxing of the running model. That part is your job. |
| L5 | `scan --record-ledger`, `verify-ledger` | SHA-256 of every model file, to catch later changes. |

L0, L1, L2 and L5 use only the Python standard library. L3 needs `numpy` and `gguf`. The older `xray` command needs MLX on Apple Silicon.

## Install

```bash
pip install weightsentry              # L0, L1, L2, L5
pip install "weightsentry[layers]"    # adds the L3 weight scan
pip install "weightsentry[mlx]"       # adds the MLX xray command, Apple Silicon only
```

Python 3.10 or newer. The L3 commands are tested on Linux with Python 3.10, 3.12 and 3.14 and on macOS with Python 3.11 and 3.14. Windows is prepared but not yet tested for this release.

## Quick start

```bash
# Before you download: check a GGUF repo on Hugging Face
weightsentry scan-remote org/model-gguf --file-filter "*Q4_K_M*"

# Also scan every MLP layer, fetching only the weights it needs
weightsentry scan-remote org/model-gguf --file-filter "*Q4_K_M*" --deep

# After you download: check a local model directory or file
weightsentry scan ./models/my-model

# Scan the weights of a local model, and compare a finetune with its base model
weightsentry xray-layers ./models/finetune
weightsentry xray-layers ./models/finetune --baseline ./models/base

# Check a LoRA adapter before you merge it
weightsentry xray-lora ./adapters/some-lora --base org/base-model
```

Pin an official chat template once, then every scan compares against it:

```bash
weightsentry pin ./official_chat_template.jinja --family qwen3_official
weightsentry scan ./models/my-model --baseline-family qwen3_official
```

Add `--json` to any command for machine-readable output on `stdout`. Add `--verbose` to `xray-layers` for the raw metrics.

Every command returns one of three exit codes. A check that cannot run never returns `PASS`. The one exception is the MLX command `xray`, which returns exit 0 when MLX is missing.

| Exit code | Verdict | Meaning |
|---|---|---|
| `0` | `PASS` | Nothing found. |
| `1` | `REVIEW` | A person should look at the findings. |
| `2` | `BLOCKED` | A check failed, or the scan hit an error. |

A chat template without a pinned baseline never gets `PASS`. Static rules alone cannot prove a template clean.

## What the results mean

The L3 weight scan returns one of four statuses:

- `NO_SIGNAL`, exit 0. The checks found nothing. This does not prove the model is clean.
- `TRIAGE_REVIEW`, exit 1. At least one layer crossed a threshold. Look closer and check where the model came from.
- `INCOMPLETE`, exit 1. Some tensors were skipped or not measured.
- `SKIPPED`, exit 2. The model could not be read, or `numpy` and `gguf` are missing.

Without a base model, WeightSentry checks each mixture-of-experts layer for three patterns. It looks for a single neuron that acts like a trigger, an expert scaled up by 1.75x or more, and an extreme router row. It does not check for experts scaled down. We set these thresholds on 91 layers from 7 unmodified official model families. Each family was held out in turn. The scan flagged 1 of 91 layers in total and 1 of 10 in the worst family, `qwen4_moe`. One router threshold was set after we had seen all 7 families. Without it, that family would flag 5 of 10 layers. [docs/calibration.md](https://github.com/weightfieldlabs/weightsentry/blob/main/docs/calibration.md) has the method and data.

We planted synthetic edits that mimic backdoors in real weights from 3 model families. These families are also in the calibration data. Single-model mode found a single-neuron trigger at 3x strength in 89% of trials. It found an expert scaled by 2x in every trial. It found a router row scaled by 4x in 69% of trials, and by 2x in 6%. It missed weakly aligned triggers, low-rank edits, expert or router changes of 1.5x, and norm edits. It raised no false alarm on 12 unmodified layers or on simulated benign finetunes. [docs/benchmark.md](https://github.com/weightfieldlabs/weightsentry/blob/main/docs/benchmark.md) has every plant and strength.

With `--baseline` or `--baseline-repo`, WeightSentry also subtracts the base model weights and checks where the change sits. Both models need the same format and quantization. In the benchmark this found every plant and named the right expert for every expert plant, with no false alarms. Each plant sat on otherwise unchanged weights. We have not yet tested a plant hidden inside a real finetune where every expert moved. A quiet comparison never removes a single-model signal.

If the model card names a `base_model` with a comparable GGUF, `scan-remote --deep` uses it for the comparison. The uploader writes the model card, so name your own trusted base with `--baseline-repo`.

So for any finetune or community upload, compare against a base model you trust.

Thresholds for dense layers, weight deltas, LoRA adapters and the `xray` command are our own estimates and not yet measured. On the official Qwen2.5-7B-Instruct, 3 of 28 dense layers already raise a signal. The norm checks in the weight comparison raised 0 false alarms on 156 layers from 6 official base and instruct pairs.

## Limitations

- L3 inspects SwiGLU MLP layers only. It does not check attention weights, other architectures, or backdoors spread thinly across a full finetune.
- Static template rules match known patterns. A rewritten or obfuscated trigger can pass them. The diff against a pinned official template catches these.
- The container checks were tested on small synthetic files. Real models that use unusual tokenizer or layout features can get `REVIEW` or `BLOCKED`.
- A passing scan is no reason to give a model shell, network or secret access. Sandboxing at runtime stays your main defense.

## More

- [docs/reference.md](https://github.com/weightfieldlabs/weightsentry/blob/main/docs/reference.md) lists every command, flag, finding code and JSON key.
- [docs/calibration.md](https://github.com/weightfieldlabs/weightsentry/blob/main/docs/calibration.md) and [docs/benchmark.md](https://github.com/weightfieldlabs/weightsentry/blob/main/docs/benchmark.md) hold the numbers behind the L3 thresholds.
- [examples/gitlab-ci.yml](https://github.com/weightfieldlabs/weightsentry/blob/main/examples/gitlab-ci.yml) runs `scan-remote`, `verify-pin` and `verify-ledger` in CI.
- [CHANGELOG.md](https://github.com/weightfieldlabs/weightsentry/blob/main/CHANGELOG.md) lists what changed in each release.

Each check targets a published attack. Malspark, Pillar Security ([arXiv:2602.04653](https://arxiv.org/abs/2602.04653)) and Splunk documented malicious chat templates in GGUF files. [gguf-radar](https://github.com/Root0ne/gguf-radar) covers GGUF container abuse. The L3 features come from Microsoft Research's Lazarus paper ([arXiv:2611.15118](https://arxiv.org/abs/2611.15118)). The paper's detection rates do not apply to WeightSentry, which uses its own thresholds.

## License

MIT. See [LICENSE](https://github.com/weightfieldlabs/weightsentry/blob/main/LICENSE).
