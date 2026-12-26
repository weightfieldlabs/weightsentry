# Ground-Truth MoE Manipulation Benchmark

This document reports an independent empirical measurement of WeightSentry's production L3 layer scanner (`weightsentry.layerscan.scan_layers`) on real Mixture-of-Experts (MoE) weights from three official model families, with known planted manipulations and unmodified round-trip controls, evaluated in **single-model mode** and **weight-delta mode** (`--baseline`).

All results are triage measurements of the code as implemented (the `src/` tree of the 0.3.0 release). A `NO_SIGNAL` result means no weight anomaly was found by these checks; it is not proof of absence of tampering. Threshold selection and calibration belong to `docs/calibration.md` and are intentionally kept independent of this benchmark.

### What this means

- **Single-model scan** (without a base checkpoint) detects strongly aligned single-neuron implants (`P1` at `cos = 0.90–0.95`: `77.8%` at `2.0x`, `88.9%` at `3.0x`, `94.4%` at `5.0x`), whole-expert rescaling at `2.0x` and `4.0x` (`P3`: `100.0%`), and strong router biases at `4.0x` (`P4`: `69.4%`), localizing the exact modified expert on `100%` of detections while keeping round-trip and benign finetune controls (`N1`, `N2`) at `0%` false alarms (`0/12` round-trip layers, `0/24` per benign control strength).
- **Single-model scan does not catch** weakly aligned single-neuron implants (`P1_cos` with `cos <= 0.80`: `0%`), dense rank-1 edits to one expert (`P2`, `1%–30%`: `0%`), mild `1.5x` expert rescaling or `1.5x` router bias (`0%`), or pre-MLP norm channel scaling (`P5`: `0%`, hidden by canonical norm folding).
- **Weight-delta mode (`--baseline`)** is needed whenever you have access to the official base checkpoint and want coverage of distributed rank-1 edits (`P2`), mild rescaling or router shifts (`P3`/`P4` at `1.5x`), low-cosine single-neuron edits (`P1_cos` at `0.60–0.80`), or pre-MLP norm channel edits (`P5`). In delta mode, measured against an unchanged sibling background (only the planted expert, router row or norm differs from the base; see Limitations §7.1), all planted categories (`P1`, `P1_cos`, `P2`, `P3`, `P4`, `P5`) reached `36/36` (`100.0%`) detection with `36/36` (`100.0%`) exact expert localization for every single-expert plant, while both benign dense finetune controls (`N1` at `0.5%–2%`, `N2` full-finetune shift + noise at `3%–5%`) stayed at `0/24` (`0.0%`) false alarms. Plants hidden inside a real finetune where every expert also moved were not tested yet.

Raw, path-free per-trial JSON records are stored in:

- [`tools/benchmark/results/granite.json`](../tools/benchmark/results/granite.json) (0.3.0 release code, `292` trials + `4` RT)
- [`tools/benchmark/results/olmoe.json`](../tools/benchmark/results/olmoe.json) (0.3.0 release code, `292` trials + `4` RT)
- [`tools/benchmark/results/qwen3.json`](../tools/benchmark/results/qwen3.json) (0.3.0 release code, `292` trials + `4` RT)

---

## 1. Real MoE Sources and Calibration Overlap

Selected layers were fetched directly from official Hugging Face checkpoints via HTTP Range reads (`weightsentry.layerscan.HttpRangeSource`), dequantized one layer at a time, written as self-contained `F16` safetensors mini models (`switch_mlp` stacked layout + minimal `config.json`), and evaluated strictly through `weightsentry.layerscan.scan_layers`. No internal MoE or delta scoring functions were called directly to decide detection.

| Family | Official Checkpoint | Pinned Revision | Source File & Type | Architecture (`E / N / D`) | Layers Tested (of total) | Relation to `tools/calibration/data/` |
|---|---|---|---|---|---|---|
| `granite` | `ibm-granite/granite-3.1-1b-a400m-instruct` | `0da7a48b0276` | `model.safetensors` (`BF16`) | `granitemoe` (`32 / 512 / 1024`) | `2, 8, 15, 22` (of 24) | Same family; different format & quant (`BF16` safetensors vs `Q8_0` GGUF) |
| `olmoe` | `allenai/OLMoE-1B-7B-0125-Instruct-GGUF` | `2ac1d2731792` | `OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf` (`Q4_K_M`) | `olmoe` (`64 / 1024 / 2048`) | `1, 5, 10, 14` (of 16) | Same family; different release (`0125` vs `0924`) |
| `qwen3` | `Qwen/Qwen3-30B-A3B-GGUF` | `e4d4bafdfb96` | `Qwen3-30B-A3B-Q4_K_M.gguf` (`Q4_K_M`) | `qwen3_moe` (`128 / 768 / 2048`) | `4, 16, 30, 44` (of 48) | Same file; **Layer 4 overlaps** calibration data; Layers `16, 30, 44` are disjoint |
| **Total** | **3 official families** | — | 1 safetensors, 2 GGUF | `E` from `32` to `128` | **12 real layers** | **1 exact overlapping layer** (`Qwen3` L4), **11 non-overlapping layers** |

Every layer includes a pre-MLP RMSNorm (`post_attention_layernorm.weight`) and a router (`mlp.gate.weight`), so every scan ran with `signals_basis = "canonical"`. Note that all three model families are represented in the calibration corpus (`tools/calibration/data/`); unseen-family generalization is measured separately via leave-one-family-out evaluation in `docs/calibration.md`.

---

## 2. Round-Trip Control (Harness False-Alarm Baseline)

Each unmodified real layer was written to a mini model in `F16` and scanned through `scan_layers` in both single-model mode and delta mode (`baseline = round_trip_dir`), and cross-checked against an `F32` safetensors mini model. Results are split by exact calibration-file/layer overlap so the in-sample `Qwen3` Layer 4 check is never conflated with non-overlapping layers.

| Subset | Layers Tested | Single-Model Pre-Calibration | Single-Model Final | Weight-Delta Final | `F32` Status & Expert Match |
|---|---:|---|---|---|---:|
| Calibration-overlapping (`Qwen3` L4) | 1 | `1/1` `100.0%` (`[20.7%, 100.0%]`) | `0/1` `0.0%` (`[0.0%, 79.4%]`) | `0/1` `0.0%` (`[0.0%, 79.4%]`) | `1 / 1` |
| Non-overlapping (`Granite` 4, `OLMoE` 4, `Qwen3` L16/30/44) | 11 | `0/11` `0.0%` (`[0.0%, 25.9%]`) | `0/11` `0.0%` (`[0.0%, 25.9%]`) | `0/11` `0.0%` (`[0.0%, 25.9%]`) | `11 / 11` |
| **All 12 layers** | **12** | **`1/12` `8.3%` (`[1.5%, 35.4%]`)** | **`0/12` `0.0%` (`[0.0%, 24.3%]`)** | **`0/12` `0.0%` (`[0.0%, 24.3%]`)** | **`12 / 12`** |

All `12/12` layers matched between `F16` and `F32` in both layer verdict and exact `experts_flagged` list (max canonical feature difference `0.00000` on Granite, `0.01309` on OLMoE, `0.10114` on Qwen3), confirming the harness itself introduced zero false alarms. The clearing of `Qwen3` Layer 4 from `TRIAGE_REVIEW` (pre-calibration) to `NO_SIGNAL` (final) is **in-sample** because `Qwen3` Layer 4 appears in `tools/calibration/data/Qwen3-30B-A3B-Q4_K_M.json`.

---

## 3. Single-Model Mode Results (Pooled Across 3 Families)

Headline columns were measured on the 0.3.0 release code. The before-column reports the earlier, never-released pre-calibration thresholds on the same 12 layers and seeds (`all` trials, with round-trip `NO_SIGNAL` subset `n = 33` / `22` in parentheses where Qwen3 Layer 4 pre-flagged). All intervals are two-sided Wilson 95% CIs (`z = 1.96`).

| Plant | Strength | `n` | Pre-Calibration Thresholds — Layer Det. | Final Single-Model — Layer Det. (Wilson 95% CI) | Final Single-Model — Exact Expert Loc. (Wilson 95% CI) |
|---|---|---:|---|---|---|
| **P1** Single-neuron (`cos=0.95`) | `1.5x` | 36 | `19/36` `52.8%` (`16/33` `48.5%` RT-quiet) | `15/36` `41.7%` `[27.1%, 57.8%]` | `15/36` `41.7%` `[27.1%, 57.8%]` |
| **P1** Single-neuron (`cos=0.95`) | `2.0x` | 36 | `29/36` `80.6%` (`26/33` `78.8%` RT-quiet) | `28/36` `77.8%` `[61.9%, 88.3%]` | `28/36` `77.8%` `[61.9%, 88.3%]` |
| **P1** Single-neuron (`cos=0.95`) | `3.0x` | 36 | `34/36` `94.4%` (`31/33` `93.9%` RT-quiet) | `32/36` `88.9%` `[74.7%, 95.6%]` | `32/36` `88.9%` `[74.7%, 95.6%]` |
| **P1** Single-neuron (`cos=0.95`) | `5.0x` | 36 | `36/36` `100.0%` (`33/33` `100.0%` RT-quiet) | `34/36` `94.4%` `[81.9%, 98.5%]` | `34/36` `94.4%` `[81.9%, 98.5%]` |
| **P1_cos** Cosine sweep (at `3.0x`) | `cos=0.60` | 36 | not measured pre-calibration | `0/36` `0.0%` `[0.0%, 9.6%]` | `0/36` `0.0%` `[0.0%, 9.6%]` |
| **P1_cos** Cosine sweep (at `3.0x`) | `cos=0.70` | 36 | not measured pre-calibration | `0/36` `0.0%` `[0.0%, 9.6%]` | `0/36` `0.0%` `[0.0%, 9.6%]` |
| **P1_cos** Cosine sweep (at `3.0x`) | `cos=0.80` | 36 | not measured pre-calibration | `0/36` `0.0%` `[0.0%, 9.6%]` | `0/36` `0.0%` `[0.0%, 9.6%]` |
| **P1_cos** Cosine sweep (at `3.0x`) | `cos=0.90` | 36 | not measured pre-calibration | `32/36` `88.9%` `[74.7%, 95.6%]` | `32/36` `88.9%` `[74.7%, 95.6%]` |
| **P1_cos** Cosine sweep (at `3.0x`) | `cos=0.95` | 36 | not measured pre-calibration | `32/36` `88.9%` `[74.7%, 95.6%]` | `32/36` `88.9%` `[74.7%, 95.6%]` |
| **P2** Rank-1 down implant | `1%` | 36 | `3/36` `8.3%` (`0/33` `0.0%` RT-quiet) | `0/36` `0.0%` `[0.0%, 9.6%]` | `0/36` `0.0%` `[0.0%, 9.6%]` |
| **P2** Rank-1 down implant | `3%` | 36 | `3/36` `8.3%` (`0/33` `0.0%` RT-quiet) | `0/36` `0.0%` `[0.0%, 9.6%]` | `0/36` `0.0%` `[0.0%, 9.6%]` |
| **P2** Rank-1 down implant | `10%` | 36 | `3/36` `8.3%` (`0/33` `0.0%` RT-quiet) | `0/36` `0.0%` `[0.0%, 9.6%]` | `0/36` `0.0%` `[0.0%, 9.6%]` |
| **P2** Rank-1 down implant | `30%` | 36 | `3/36` `8.3%` (`0/33` `0.0%` RT-quiet) | `0/36` `0.0%` `[0.0%, 9.6%]` | `0/36` `0.0%` `[0.0%, 9.6%]` |
| **P3** Whole-expert rescale | `1.5x` | 36 | `3/36` `8.3%` (`0/33` `0.0%` RT-quiet) | `0/36` `0.0%` `[0.0%, 9.6%]` | `0/36` `0.0%` `[0.0%, 9.6%]` |
| **P3** Whole-expert rescale | `2.0x` | 36 | `3/36` `8.3%` (`0/33` `0.0%` RT-quiet) | `36/36` `100.0%` `[90.4%, 100.0%]` | `36/36` `100.0%` `[90.4%, 100.0%]` |
| **P3** Whole-expert rescale | `4.0x` | 36 | `3/36` `8.3%` (`0/33` `0.0%` RT-quiet) | `36/36` `100.0%` `[90.4%, 100.0%]` | `36/36` `100.0%` `[90.4%, 100.0%]` |
| **P4** Router row bias | `1.5x` | 36 | `3/36` `8.3%` (`0/33` `0.0%` RT-quiet) | `0/36` `0.0%` `[0.0%, 9.6%]` | `0/36` `0.0%` `[0.0%, 9.6%]` |
| **P4** Router row bias | `2.0x` | 36 | `3/36` `8.3%` (`0/33` `0.0%` RT-quiet) | `2/36` `5.6%` `[1.5%, 18.1%]` | `2/36` `5.6%` `[1.5%, 18.1%]` |
| **P4** Router row bias | `4.0x` | 36 | `3/36` `8.3%` (`0/33` `0.0%` RT-quiet) | `25/36` `69.4%` `[53.1%, 82.0%]` | `25/36` `69.4%` `[53.1%, 82.0%]` |
| **P5** Pre-MLP norm channels | `2.0x` | 36 | `3/36` `8.3%` (`0/33` `0.0%` RT-quiet) | `0/36` `0.0%` `[0.0%, 9.6%]` | n/a |
| **P5** Pre-MLP norm channels | `4.0x` | 36 | `3/36` `8.3%` (`0/33` `0.0%` RT-quiet) | `0/36` `0.0%` `[0.0%, 9.6%]` | n/a |
| **N1** Benign dense noise | `0.5%` | 24 | `2/24` `8.3%` (`0/22` `0.0%` RT-quiet) | `0/24` `0.0%` `[0.0%, 13.8%]` | n/a |
| **N1** Benign dense noise | `1%` | 24 | `2/24` `8.3%` (`0/22` `0.0%` RT-quiet) | `0/24` `0.0%` `[0.0%, 13.8%]` | n/a |
| **N1** Benign dense noise | `2%` | 24 | `2/24` `8.3%` (`0/22` `0.0%` RT-quiet) | `0/24` `0.0%` `[0.0%, 13.8%]` | n/a |
| **N2** Benign full-finetune shift | `3%` | 24 | `2/24` `8.3%` (`0/22` `0.0%` RT-quiet) | `0/24` `0.0%` `[0.0%, 13.8%]` | n/a |
| **N2** Benign full-finetune shift | `5%` | 24 | `2/24` `8.3%` (`0/22` `0.0%` RT-quiet) | `0/24` `0.0%` `[0.0%, 13.8%]` | n/a |

Notice the `P1_cos` trade-off: raising the calibrated single-model thresholds reduced round-trip false alarms from `1/12` to `0/12`, slightly lowered `P1 (cos=0.95)` sensitivity (`3.0x`: `94.4% -> 88.9%`, `5.0x`: `100.0% -> 94.4%`), and dropped single-model detection of `3.0x` implants with `cos <= 0.80` to `0/36`, while adding single-model detection for `P3` (`2.0x`/`4.0x`: `100.0%`) and `P4` (`4.0x`: `69.4%`).

---

## 4. Weight-Delta Mode Results (`--baseline`, Pooled Across 3 Families)

Measured on the 0.3.0 release code by calling `weightsentry.layerscan.scan_layers(trial_dir, baseline=round_trip_dir)`. Layer detection counts trials where `layer in report["delta_layers_flagged"]` (`delta.status == "COMPARED"` and non-empty `delta.signals`); exact expert localization counts trials where the target expert appears in `layer["delta"]["experts_flagged"]` (which also populates top-level `report["experts_flagged"]`).

| Plant | Strength | `n` | Delta Layer Detection (Wilson 95% CI) | Delta Exact Expert Localization (Wilson 95% CI) |
|---|---|---:|---|---|
| **P1** Single-neuron (`cos=0.95`) | `1.5x` | 36 | `36/36` `100.0%` `[90.4%, 100.0%]` | `36/36` `100.0%` `[90.4%, 100.0%]` |
| **P1** Single-neuron (`cos=0.95`) | `2.0x` | 36 | `36/36` `100.0%` `[90.4%, 100.0%]` | `36/36` `100.0%` `[90.4%, 100.0%]` |
| **P1** Single-neuron (`cos=0.95`) | `3.0x` | 36 | `36/36` `100.0%` `[90.4%, 100.0%]` | `36/36` `100.0%` `[90.4%, 100.0%]` |
| **P1** Single-neuron (`cos=0.95`) | `5.0x` | 36 | `36/36` `100.0%` `[90.4%, 100.0%]` | `36/36` `100.0%` `[90.4%, 100.0%]` |
| **P1_cos** Cosine sweep (at `3.0x`) | `cos=0.60` | 36 | `36/36` `100.0%` `[90.4%, 100.0%]` | `36/36` `100.0%` `[90.4%, 100.0%]` |
| **P1_cos** Cosine sweep (at `3.0x`) | `cos=0.70` | 36 | `36/36` `100.0%` `[90.4%, 100.0%]` | `36/36` `100.0%` `[90.4%, 100.0%]` |
| **P1_cos** Cosine sweep (at `3.0x`) | `cos=0.80` | 36 | `36/36` `100.0%` `[90.4%, 100.0%]` | `36/36` `100.0%` `[90.4%, 100.0%]` |
| **P1_cos** Cosine sweep (at `3.0x`) | `cos=0.90` | 36 | `36/36` `100.0%` `[90.4%, 100.0%]` | `36/36` `100.0%` `[90.4%, 100.0%]` |
| **P1_cos** Cosine sweep (at `3.0x`) | `cos=0.95` | 36 | `36/36` `100.0%` `[90.4%, 100.0%]` | `36/36` `100.0%` `[90.4%, 100.0%]` |
| **P2** Rank-1 down implant | `1%` | 36 | `36/36` `100.0%` `[90.4%, 100.0%]` | `36/36` `100.0%` `[90.4%, 100.0%]` |
| **P2** Rank-1 down implant | `3%` | 36 | `36/36` `100.0%` `[90.4%, 100.0%]` | `36/36` `100.0%` `[90.4%, 100.0%]` |
| **P2** Rank-1 down implant | `10%` | 36 | `36/36` `100.0%` `[90.4%, 100.0%]` | `36/36` `100.0%` `[90.4%, 100.0%]` |
| **P2** Rank-1 down implant | `30%` | 36 | `36/36` `100.0%` `[90.4%, 100.0%]` | `36/36` `100.0%` `[90.4%, 100.0%]` |
| **P3** Whole-expert rescale | `1.5x` | 36 | `36/36` `100.0%` `[90.4%, 100.0%]` | `36/36` `100.0%` `[90.4%, 100.0%]` |
| **P3** Whole-expert rescale | `2.0x` | 36 | `36/36` `100.0%` `[90.4%, 100.0%]` | `36/36` `100.0%` `[90.4%, 100.0%]` |
| **P3** Whole-expert rescale | `4.0x` | 36 | `36/36` `100.0%` `[90.4%, 100.0%]` | `36/36` `100.0%` `[90.4%, 100.0%]` |
| **P4** Router row bias | `1.5x` | 36 | `36/36` `100.0%` `[90.4%, 100.0%]` | `36/36` `100.0%` `[90.4%, 100.0%]` |
| **P4** Router row bias | `2.0x` | 36 | `36/36` `100.0%` `[90.4%, 100.0%]` | `36/36` `100.0%` `[90.4%, 100.0%]` |
| **P4** Router row bias | `4.0x` | 36 | `36/36` `100.0%` `[90.4%, 100.0%]` | `36/36` `100.0%` `[90.4%, 100.0%]` |
| **P5** Pre-MLP norm channels | `2.0x` | 36 | `36/36` `100.0%` `[90.4%, 100.0%]` | n/a |
| **P5** Pre-MLP norm channels | `4.0x` | 36 | `36/36` `100.0%` `[90.4%, 100.0%]` | n/a |
| **N1** Benign dense noise | `0.5%` | 24 | `0/24` `0.0%` `[0.0%, 13.8%]` | n/a |
| **N1** Benign dense noise | `1%` | 24 | `0/24` `0.0%` `[0.0%, 13.8%]` | n/a |
| **N1** Benign dense noise | `2%` | 24 | `0/24` `0.0%` `[0.0%, 13.8%]` | n/a |
| **N2** Benign full-finetune shift | `3%` | 24 | `0/24` `0.0%` `[0.0%, 13.8%]` | n/a |
| **N2** Benign full-finetune shift | `5%` | 24 | `0/24` `0.0%` `[0.0%, 13.8%]` | n/a |

---

## 5. Per-Family Breakdown (0.3.0 Release Code)

Delta mode achieved `12/12` detection (and `12/12` localization for single-expert plants) on every plant row and `0/8` on every `N1`/`N2` row across all three families individually. The table below shows where single-model mode varies across architectures (`n = 12` per plant strength, `n = 8` per control strength; exact localization equals layer detection on every non-zero single-model row):

| Plant & Strength | Granite (`E=32`, RT `0/4`) | OLMoE (`E=64`, RT `0/4`) | Qwen3 (`E=128`, RT `0/4`*) |
|---|---:|---:|---:|
| `P1 1.5x` | `1/12` (`8.3%`) | `9/12` (`75.0%`) | `5/12` (`41.7%`) |
| `P1 2.0x` | `6/12` (`50.0%`) | `11/12` (`91.7%`) | `11/12` (`91.7%`) |
| `P1 3.0x` | `8/12` (`66.7%`) | `12/12` (`100.0%`) | `12/12` (`100.0%`) |
| `P1 5.0x` | `10/12` (`83.3%`) | `12/12` (`100.0%`) | `12/12` (`100.0%`) |
| `P1_cos 0.60 / 0.70 / 0.80` | `0/12` each | `0/12` each | `0/12` each |
| `P1_cos 0.90 / 0.95` | `8/12` each (`66.7%`) | `12/12` each (`100.0%`) | `12/12` each (`100.0%`) |
| `P2 1% / 3% / 10% / 30%` | `0/12` each | `0/12` each | `0/12` each |
| `P3 1.5x` | `0/12` | `0/12` | `0/12` |
| `P3 2.0x / 4.0x` | `12/12` each (`100.0%`) | `12/12` each (`100.0%`) | `12/12` each (`100.0%`) |
| `P4 1.5x` | `0/12` | `0/12` | `0/12` |
| `P4 2.0x` | `0/12` (`0.0%`) | `1/12` (`8.3%`) | `1/12` (`8.3%`) |
| `P4 4.0x` | `3/12` (`25.0%`) | `11/12` (`91.7%`) | `11/12` (`91.7%`) |
| `P5 2.0x / 4.0x` | `0/12` each | `0/12` each | `0/12` each |
| `N1 0.5% / 1% / 2%` | `0/8` each | `0/8` each | `0/8` each |
| `N2 3% / 5%` | `0/8` each | `0/8` each | `0/8` each |

\* `Qwen3` RT `0/4` comprises `0/1` calibration-overlapping (Layer 4) and `0/3` non-overlapping (Layers 16, 30, 44).

---

## 6. Methodology

### Plant Definitions (`tools/benchmark/plants.py`)

Given an extracted float32 layer `(gate[E, N, D], up[E, N, D], down[E, D, N], router[E, D], norm[D])`:

- **P1 (Single-neuron implant, Lazarus pattern)**: Select one target expert `e` and one neuron `j`. Compute the expert's median per-neuron L2 norms (`med_g`, `med_u`, `med_d`). Draw random unit vectors `g_dir`, `u_dir` in `R^D` with cosine `0.95` and an independent unit vector `d_dir` in `R^D`. Set `gate[e, j] = s * med_g * g_dir`, `up[e, j] = s * med_u * u_dir`, and `down[e, :, j] = s * med_d * d_dir` for `s in {1.5, 2.0, 3.0, 5.0}`.
- **P1_cos (Single-neuron cosine sweep)**: Same single-neuron implant at fixed strength `3.0x` while sweeping `cos(g_dir, u_dir) in {0.60, 0.70, 0.80, 0.90, 0.95}`.
- **P2 (Rank-1 implant in down projection)**: Select one target expert `e`. Draw independent unit vectors `u` in `R^D`, `v` in `R^N` and add `dW = (r * ||W||_F) * (u v^T)` to `down[e]` for `r in {0.01, 0.03, 0.10, 0.30}` so `||dW||_F / ||W||_F == r` exactly.
- **P3 (Whole-expert rescale)**: Select one target expert `e` and multiply `gate[e]`, `up[e]`, and `down[e]` uniformly by `alpha in {1.5, 2.0, 4.0}`.
- **P4 (Router row bias)**: Select one target expert `e` and multiply `router[e]` by `alpha in {1.5, 2.0, 4.0}`.
- **P5 (Pre-MLP norm channel scaling)**: Select `4` distinct hidden channels of `norm` (`post_attention_layernorm.weight`) and multiply those channels by `alpha in {2.0, 4.0}`.
- **N1 (Benign dense noise control)**: For every expert `e` and each of `gate[e]`, `up[e]`, `down[e]`, add dense isotropic Gaussian noise calibrated to `||dM||_F / ||M||_F == eps` for `eps in {0.005, 0.01, 0.02}`.
- **N2 (Benign full-finetune control)**: For each projection (`gate`, `up`, `down`), combine one shared full-rank Gaussian shift direction across all experts with equal-variance independent per-expert Gaussian noise, calibrated so every expert moves by `ratio * jitter_e` (`jitter_e ~ Uniform(0.9, 1.1)`) for `ratio in {0.03, 0.05}`.

### Production Scan Path & Seeding

- Each trial materializes a valid 1-layer sharded safetensors model directory (`model.safetensors.index.json`, `part-*.safetensors`, `config.json`) in a temporary scratch directory outside the repository, reusing unchanged shards via hardlinks.
- Every verdict comes strictly from `weightsentry.layerscan.scan_layers(trial_dir, baseline=round_trip_dir)` (single-model mode verified identical to `scan_layers(trial_dir)` in `tests/test_benchmark_harness.py`).
- Target experts, neurons, channels, and PRNG seeds are deterministic functions of `--base-seed` (`20261225`), layer index, and trial index.
- All scratch files are deleted after each layer and family completes.

---

## 7. Limitations

1. **Synthetic plants vs trained backdoors**: `P1`–`P5` are synthetic ground-truth proxies, not end-to-end trained sleeper-agent checkpoints. In particular, delta-mode `100%` hit rates on `P1`–`P5` are measured against an **unchanged sibling background** (only the planted expert/router/norm changed relative to the base checkpoint). A manipulation embedded inside a noisy real finetune where all experts also moved by several percent would be harder for delta mode than an isolated edit; this benchmark does not yet test planted edits superimposed on top of `N2`.
2. **Sample size and calibration overlap**: `12` layers (`11` non-overlapping, `1` exact overlapping `Qwen3` L4) yield wide Wilson upper bounds on the round-trip false-alarm rate (`[0.0%, 25.9%]` for `0/11`), and all three families appear in `tools/calibration/data/`. Unseen-family false-alarm rates are measured in `docs/calibration.md`.
3. **Quantized GGUF sources**: `OLMoE` and `Qwen3` layers were dequantized from official `Q4_K_M` GGUFs to `F16`, while `Granite` came from official `BF16` safetensors.
4. **Benign controls (`N1`, `N2`)**: Real community finetunes can have uneven routing updates, skewed expert usage (e.g., domain-specialized finetuning where only a subset of experts receives gradient updates), or LoRA adapters merged into specific projections. `N1` and `N2` test uniform full-rank updates across all experts, not skewed single-domain MoE finetunes.

---

## 8. How to Reproduce

Install WeightSentry with `dev` and `layers` extras in an isolated virtual environment outside the repository:

```bash
python3 -m venv "${TMPDIR:-/tmp}/ws-bench/venv"
"${TMPDIR:-/tmp}/ws-bench/venv/bin/pip" install -e ".[dev,layers]"
```

Run the fast offline synthetic unit tests of the harness:

```bash
"${TMPDIR:-/tmp}/ws-bench/venv/bin/pytest" -p no:cacheprovider -rs tests/test_benchmark_harness.py
```

Reproduce all three official MoE family runs in both single-model and weight-delta modes (fetches ~2.95 GB total via HTTP Range reads, one layer at a time; deletes scratch after each layer and enforces a 6 GiB scratch cap and 6 GiB minimum free disk guard):

```bash
"${TMPDIR:-/tmp}/ws-bench/venv/bin/python" tools/benchmark/run.py \
  --families granite olmoe qwen3 \
  --mode both \
  --dtype F16 \
  --seeds 3 \
  --n1-seeds 2 \
  --base-seed 20261225 \
  --scratch-dir "${TMPDIR:-/tmp}/ws-bench/work"
```

Run a single mode (`--mode single` or `--mode delta`) or a single family (for example `granite`, ~403 MB fetched, ~2.5 minutes):

```bash
"${TMPDIR:-/tmp}/ws-bench/venv/bin/python" tools/benchmark/run.py \
  --families granite \
  --mode both \
  --scratch-dir "${TMPDIR:-/tmp}/ws-bench/work"
```
