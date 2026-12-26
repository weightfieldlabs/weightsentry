# MoE Triage Threshold Calibration

This document describes the empirical null-distribution calibration of Mixture-of-Experts (MoE) triage thresholds in `src/weightsentry/moe.py`, replacing the unmeasured 0.3.0 heuristics. Dense-layer thresholds in `src/weightsentry/layerscan.py` (`triage_signals`) are unchanged.

All results are **triage signals** only. A `NO_SIGNAL` result means no weight anomaly was found by these features and thresholds; it is not proof of absence of weight tampering. Fail-closed behavior for skipped layers and unmeasured MoE block tensors (`INCOMPLETE`) is unchanged.

## 1. Motivation

In 0.3.0, MoE layers evaluated the dense-layer Lazarus Appendix-D thresholds (`F1 > 0.55` & `F3 > 4.0`, or `F4 > 7.0` & `F4_cos > 0.50`) across every routed expert (`E = 32..256`), confirmed per-expert hits against sibling experts using an unmeasured `SIBLING_OUTLIER_Z = 3.5` heuristic, applied the dense thresholds directly to the shared expert, and evaluated the dense thresholds on the per-expert standardized pool.

On unmodified official MoE checkpoints this produced a **20.9% pooled layer false-alarm rate (19/91 layers)** and up to **70.0% on a single family** (`qwen4_moe`, `canonical-unnormed` basis without pre-MLP norm folding):

- **Sibling multiple-comparison tail**: for `E = 64..256` experts, natural right-skewed extreme-value distributions routinely exceed `sibling_z = 3.5` (measured 95th percentile of single-expert sibling MAD-z is `2.5..4.4` across official families), driving false alarms in OLMoE (`4/16`), Qwen3-MoE (`3` interior layers), and DeepSeek-V2 (`L4`).
- **Moderate natural gate-up alignment**: sink/outlier neurons in boundary layers (`granite_moe` L0, `qwen3_moe` L47), dead/quantized experts (`qwen35_moe` L0), shared experts (`deepseek_v2` L1, `qwen4_moe` L15), and unnormed layers (`qwen4_moe` L0/L1/L5/L10/L30/L35) reach moderate positive gate-up cosines (`0.52..0.81`).
- **Unconfirmed pooled fallback at dense thresholds**: evaluating the uncalibrated dense `0.55 / 0.50` cosine thresholds on the pooled maximum expert caused unconfirmed pooled false alarms (`olmoe` L13 and heavy-tail synthetic nulls) even when sibling confirmation rejected every expert.

## 2. Official MoE Null Dataset

Per-layer and per-expert statistics were streamed directly from Hugging Face via HTTP Range requests using `tools/calibration/collect.py` (zero model files stored on disk or committed). Path-free JSON summaries are stored under `tools/calibration/data/`.

| Family | Model (GGUF) | Arch | Basis | Experts (`E`) | Neurons (`N`) | Hidden (`D`) | Shared | Sampled Layers |
|---|---|---|---:|---:|---:|---:|---|---:|
| `deepseek_v2` | `bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF` (`Q4_K_M`) | `deepseek2` | `canonical` | 64 | 1408 | 2048 | Yes | 10 (`1,4,7,10,13,16,19,22,24,26`) |
| `granite_moe` | `bartowski/granite-3.1-1b-a400m-instruct-GGUF` (`Q8_0`) | `granitemoe` | `canonical` | 32 | 512 | 1024 | No | 24 (`0..23`, all layers) |
| `lfm2_moe` | `LiquidAI/LFM2-8B-A1B-GGUF` (`Q4_K_M`) | `lfm2moe` | `canonical` | 32 | 1792 | 2048 | No | 12 (`2,4,6,8,10,12,14,16,18,20,22,23`) |
| `olmoe` | `allenai/OLMoE-1B-7B-0924-Instruct-GGUF` (`Q4_K_M`) | `olmoe` | `canonical` | 64 | 1024 | 2048 | No | 16 (`0..15`, all layers) |
| `qwen35_moe` | `unsloth/Qwen3.5-35B-A3B-GGUF` (`Q4_K_M`) | `qwen35moe` | `canonical-unnormed` | 256 | 512 | 2048 | Yes | 8 (`0,1,6,12,18,24,30,39`) |
| `qwen3_moe` | `Qwen/Qwen3-30B-A3B-GGUF` (`Q4_K_M`) | `qwen3moe` | `canonical` | 128 | 768 | 2048 | No | 11 (`0,4,9,14,19,24,29,34,39,43,47`) |
| `qwen4_moe` | `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_M`) | `qwen4exp` | `canonical-unnormed` | 256 | 512 | 2048 | Yes | 10 (`0,1,5,10,15,20,25,30,35,40`) |

**Totals**: **7 official MoE families**, **91 MoE layers**, **8,832 routed experts**, **28 shared experts**, spanning `E` from `32` to `256`, both `canonical` (5 families, 73 layers) and `canonical-unnormed` (2 families, 18 layers), and both `Q4_K_M` and `Q8_0` quantizations. Offline replay of 0.3.0 rules matches collected `moe.moe_layer_result` statuses with `0/91` mismatches.

## 3. Calibration Method

Thresholds are chosen **strictly from the null distribution of official, unmodified models**. No planted manipulations or benchmark hit rates were used to choose any threshold.

Inside every leave-one-family-out (LOFO) fold, `tools/calibration/calibrate.py` fits two parameters strictly on the 6 training families and evaluates the resulting thresholds on the held-out 7th family:

1. **Cross-expert sibling confirmation (`SIBLING_OUTLIER_Z`)**: computed as the empirical 95th percentile of per-layer maximum sibling MAD-z among experts exceeding dense thresholds across `canonical` training layers, rounded up to the nearest `0.5` (floor `3.5`).
2. **MoE gate-up cosine threshold (`MOE_F1_COS_THRESHOLD = MOE_F4_COS_THRESHOLD`)**: given the fitted `SIBLING_OUTLIER_Z`, each training layer is summarized by a single scalar score — the maximum gate-up cosine across all candidate triggers in that layer (routed experts with `F3 > 4.0` and `sibling_z >= SIBLING_OUTLIER_Z`, or `F4 > 7.0` and `sibling_z >= SIBLING_OUTLIER_Z`; shared expert with `F3 > 4.0` or `F4 > 7.0`; per-expert standardized pool with `F3 > 4.0` or `F4 > 7.0`). The threshold is set to the **maximum of the null over training families**, rounded up to the nearest `0.01` (floor `0.55`; implemented as `k = min(n_train, ceil(0.99 * (n_train + 1)))`, which equals the training sample maximum for `n_train < 99`).

Write-magnitude (`MOE_F3_Z_THRESHOLD = 4.0`) and 3-projection (`MOE_F4_Z_THRESHOLD = 7.0`) z-score thresholds, as well as `SIBLING_MIN_EXPERTS = 8`, remain at their baseline values. The per-expert standardized pool still acts as a fail-closed safety net against multi-expert anomalies (where sibling MAD inflates) and `MAD = 0` edge cases, now evaluated with the calibrated MoE cosine threshold (`0.82`) instead of the uncalibrated dense `0.55 / 0.50` thresholds.

### Old vs. Calibrated Knobs (`src/weightsentry/moe.py`)

| Knob | 0.3.0 (uncalibrated) | Calibrated | Notes |
|---|---:|---:|---|
| `SIBLING_OUTLIER_Z` | `3.5` | `5.0` | Empirical 95th percentile of canonical layer-max over-dense sibling MAD-z |
| `SIBLING_MIN_EXPERTS` | `8` | `8` | Unchanged |
| `MOE_F1_COS_THRESHOLD` | `0.55` (dense) | `0.82` | Null maximum over 91 official MoE layers, rounded up (routed, shared, pooled) |
| `MOE_F4_COS_THRESHOLD` | `0.50` (dense) | `0.82` | Same calibrated gate-up cosine threshold |
| `MOE_F3_Z_THRESHOLD` | `4.0` (dense) | `4.0` | Unchanged |
| `MOE_F4_Z_THRESHOLD` | `7.0` (dense) | `7.0` | Unchanged |
| `ROUTER_OUTLIER_Z` | descriptive only | `22.0` | Router row-norm MAD-z (`E >= 8`); 25%+ margin above 91-layer null max `17.12` (descriptive below threshold) |
| `EXPERT_SCALE_RATIO` | not checked | `1.75` | Per-expert combined Frobenius norm / sibling median (`E >= 8`); 25%+ margin above 76-layer null max `1.386` |
| `EXPERT_SCALE_Z` | not checked | `10.0` | Linear sibling MAD-z required alongside `EXPERT_SCALE_RATIO >= 1.75` (`0/76` LOFO false alarms) |
| `pooled_unconfirmed` | Raises `TRIAGE_REVIEW` at dense `0.55/0.50` | Raises `TRIAGE_REVIEW` at calibrated `0.82` | Eliminates official and moderate heavy-tail pooled false alarms while keeping multi-expert (`E/2`) safety net |
| `experts.over_dense_thresholds` | Raw dense `layerscan.triage_signals` hits | Unchanged | Keeps diagnostic `k/E over dense thresholds` counter truthful |

## 4. Leave-One-Family-Out False-Alarm Results

Every row below reports the exact per-layer false-alarm rate before calibration (0.3.0) and when that family is **held out completely** during threshold fitting (LOFO):

| Held-Out Family | Basis | `E` | Layers | 0.3.0 Before | LOFO Fit (on other 6 families) | Held-Out After (LOFO) | 95% Wilson CI | All-Families Fit (`sib>=5.0, cos>0.82`) |
|---|---|---:|---:|---:|---|---:|---:|---:|
| `deepseek_v2` | `canonical` | 64 | 10 | `2/10` (20.0%) | `sib>=5.0, cos>0.82` | `0/10` (**0.0%**) | `[0.0%, 27.8%]` | `0/10` (0.0%) |
| `granite_moe` | `canonical` | 32 | 24 | `1/24` (4.2%) | `sib>=5.0, cos>0.82` | `0/24` (**0.0%**) | `[0.0%, 13.8%]` | `0/24` (0.0%) |
| `lfm2_moe` | `canonical` | 32 | 12 | `0/12` (0.0%) | `sib>=5.0, cos>0.82` | `0/12` (**0.0%**) | `[0.0%, 24.2%]` | `0/12` (0.0%) |
| `olmoe` | `canonical` | 64 | 16 | `4/16` (25.0%) | `sib>=5.0, cos>0.82` | `0/16` (**0.0%**) | `[0.0%, 19.4%]` | `0/16` (0.0%) |
| `qwen35_moe` | `canonical-unnormed` | 256 | 8 | `1/8` (12.5%) | `sib>=5.0, cos>0.82` | `0/8` (**0.0%**) | `[0.0%, 32.4%]` | `0/8` (0.0%) |
| `qwen3_moe` | `canonical` | 128 | 11 | `4/11` (36.4%) | `sib>=4.5, cos>0.82` | `0/11` (**0.0%**) | `[0.0%, 25.9%]` | `0/11` (0.0%) |
| `qwen4_moe` | `canonical-unnormed` | 256 | 10 | `7/10` (70.0%) | `sib>=5.0, cos>0.79` | `1/10` (**10.0%**) | `[1.8%, 40.4%]` | `0/10` (0.0%) |
| **Pooled (all 7)** | — | — | **91** | **`19/91` (20.9%)** | — | **`1/91` (1.1%)** | `[0.2%, 6.0%]` | **`0/91` (0.0%)** |

**Honest assessment against the `<= 5%` per-held-out-family target**:

- **6 of 7 held-out families** achieve **0.0%** per-layer false-alarm rate (0/81 held-out layers), meeting the `<= 5%` target.
- **1 held-out family (`qwen4_moe`, `canonical-unnormed`, `E = 256`)** records **1/10 (10.0%)** when held out (down from `7/10 = 70.0%` in 0.3.0). Specifically, without `qwen4_moe` in training the training-set null maximum rounded up selects `cos > 0.79`, and a single layer (`L35`, expert `103`, `F4 = 18.24`, `F4_cos = 0.8128`) exceeds `0.79`; with `qwen4_moe` included in the final all-families fit (`cos > 0.82`), `qwen4_moe` drops to `0/10`, including layer `1` (which dropped from 9 confirmed experts to 0).
- In `moe.CALIBRATION`, `layer_false_alarm_rate` is recorded conservatively as **`0.1`** (the worst held-out family rate), rather than the `0.011` pooled LOFO rate or `0.0` in-sample rate.

## 5. Router Row-Norm and Per-Expert Weight-Scale Signals

To detect whole-expert rescaling and extreme router row-norm bias in single-model mode without relying on a base model, two additional MoE sibling signals (`E >= SIBLING_MIN_EXPERTS = 8`) were calibrated strictly from the official null distributions below. Both signals add `TRIAGE_REVIEW` and add the offending expert to `experts.flagged` (and thus `experts_flagged`); they never silence any other signal.

### 5.1 Router Row-Norm Null Distribution & Calibration (91 layers across 7 families)

Measured via `tools/calibration/collect_router_norms.py` (`tools/calibration/data/_router_norms.json`) across all 91 calibration layers (`ffn_gate_inp.weight`):

| Family | Layers | `E` | `max_z` Med / p95 / Max | `max/median` Ratio Med / p95 / Max | `min_z` Min | LOFO Fit (`max(20, ceil(1.25*max_tr))`) | Held-Out After | 95% Wilson CI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `deepseek_v2` | 10 | 64 | 2.35 / 3.96 / 4.03 | 1.227 / 1.298 / 1.302 | -3.52 | `z >= 22.0` | `0/10` (0.0%) | `[0.0%, 27.8%]` |
| `granite_moe` | 24 | 32 | 2.61 / 5.98 / 6.18 | 1.496 / 2.213 / 2.390 | -6.13 | `z >= 22.0` | `0/24` (0.0%) | `[0.0%, 13.8%]` |
| `lfm2_moe` | 12 | 32 | 3.08 / 6.93 / 7.06 | 1.236 / 1.445 / 1.455 | -2.89 | `z >= 22.0` | `0/12` (0.0%) | `[0.0%, 24.2%]` |
| `olmoe` | 16 | 64 | 2.85 / 3.97 / 4.24 | 1.287 / 1.376 / 1.526 | -5.98 | `z >= 22.0` | `0/16` (0.0%) | `[0.0%, 19.4%]` |
| `qwen35_moe` | 8 | 256 | 2.72 / 4.32 / 4.38 | 1.394 / 1.443 / 1.459 | -2.54 | `z >= 22.0` | `0/8` (0.0%) | `[0.0%, 32.4%]` |
| `qwen3_moe` | 11 | 128 | 3.74 / 5.05 / 5.42 | 1.448 / 1.538 / 1.566 | -2.03 | `z >= 22.0` | `0/11` (0.0%) | `[0.0%, 25.9%]` |
| `qwen4_moe` | 10 | 256 | 9.58 / 16.85 / 17.12 | 1.973 / 3.171 / 3.177 | -2.90 | `z >= 20.0` | `0/10` (0.0%) | `[0.0%, 27.8%]` |
| **All 7 families** | **91** | — | **3.00 / 9.58 / 17.12** | **1.326 / 2.299 / 3.177** | **-6.13** | **`ROUTER_OUTLIER_Z = 22.0`** | **`0/91` (0.0%)** | **`[0.0%, 4.1%]`** |

Exceedance rates across all 91 official layers: `>= 5.0`: `16/91` (17.6%), `>= 8.0`: `6/91` (6.6%), `>= 10.0`: `5/91` (5.5%, all `qwen4_moe`), `>= 15.0`: `2/91` (2.2%, all `qwen4_moe`), `>= 20.0`: **`0/91` (0.0%)**.

**Honest LOFO note on `qwen4_moe`**: 6 of 7 families never exceed `row_norm_max_z = 7.06`, whereas `qwen4_moe` (`E = 256`) reaches `17.12` (ratio `3.177`). The `20.0` floor was chosen **after seeing all 7 families** (including `qwen4_moe`'s `17.12` maximum), so the floored `0/10` row for `qwen4_moe` is **not** a blind held-out result: without that floor, the unfloored `ceil(1.25 * max_train_z)` rule fitted on the other 6 families gives `9.0` and flags **`5/10` layers** on held-out `qwen4_moe` (`0/81` on the other 6 folds). With the chosen margin threshold **`ROUTER_OUTLIER_Z = 22.0`** (`ceil(1.25 * 17.12)`, +25% margin above the all-family maximum), all 91 observed layers stay below threshold while router reporting remains descriptive below `22.0`. Signal format: `"router row of expert <e> is <r>x longer than its siblings (router z <z>)"`.

### 5.2 Per-Expert Frobenius Weight-Scale Null Distribution & Calibration (76 layers across 7 families)

Measured via `tools/calibration/collect_expert_norms.py` (`tools/calibration/data/_expert_weight_norms.json`) across **76 layers** (6,720 routed experts) spanning all 7 official MoE families. For each routed expert `e`, combined Frobenius norm `total_frob[e] = sqrt(||W_gate[e]||_F^2 + ||W_up[e]||_F^2 + ||W_down[e]||_F^2)` is compared against the layer's sibling median via `ratio = total_frob[e] / median(total_frob)` and linear sibling MAD-z (`z_lin`):

| Family | Layers Sampled | `E` | `z_lin` Med / p95 / Max | `z_log` Max | `max/median` Ratio p95 / Max | LOFO Fit (`ceil20(1.25*max_tr_r)`, `z>=10`) | Held-Out After | 95% Wilson CI |
|---|---|---:|---:|---:|---:|---|---:|---:|
| `deepseek_v2` | 7 (`1,4,10,13,19,24,26`) | 64 | 3.91 / 5.33 / 5.74 | 5.36 | 1.159 / 1.161 | `ratio >= 1.75 & z >= 10.0` | `0/7` (0.0%) | `[0.0%, 35.4%]` |
| `granite_moe` | 24 (`0..23`, all) | 32 | 1.97 / 3.33 / 4.48 | 4.09 | 1.178 / 1.208 | `ratio >= 1.75 & z >= 10.0` | `0/24` (0.0%) | `[0.0%, 13.8%]` |
| `lfm2_moe` | 12 (`2..23`, all collected) | 32 | 2.19 / 5.70 / 6.46 | 6.22 | 1.089 / 1.100 | `ratio >= 1.75 & z >= 10.0` | `0/12` (0.0%) | `[0.0%, 24.2%]` |
| `olmoe` | 12 (`0..15` sampled) | 64 | 2.85 / 5.61 / 7.93 | 7.48 | 1.111 / 1.124 | `ratio >= 1.75 & z >= 10.0` | `0/12` (0.0%) | `[0.0%, 24.2%]` |
| `qwen35_moe` | 7 (`0,1,6,12,18,30,39`) | 256 | 5.18 / 13.51 / 16.56 | 14.77 | 1.345 / 1.386 | `ratio >= 1.75 & z >= 10.0` | `0/7` (0.0%) | `[0.0%, 35.4%]` |
| `qwen3_moe` | 7 (`0,9,19,24,34,43,47`) | 128 | 2.99 / 4.17 / 4.54 | 4.32 | 1.162 / 1.186 | `ratio >= 1.75 & z >= 10.0` | `0/7` (0.0%) | `[0.0%, 35.4%]` |
| `qwen4_moe` | 7 (`0,1,10,20,30,35,40`) | 256 | 8.15 / 12.50 / 12.63 | 11.01 | 1.353 / 1.368 | `ratio >= 1.75 & z >= 10.0` | `0/7` (0.0%) | `[0.0%, 35.4%]` |
| **All 7 families** | **76** | — | **2.85 / 8.30 / 16.56** | **14.77** | **1.263 / 1.386** | **`EXPERT_SCALE_RATIO = 1.75`, `EXPERT_SCALE_Z = 10.0`** | **`0/76` (0.0%)** | **`[0.0%, 4.8%]`** |

Why both conditions are required: in `E = 256` models (`qwen35_moe` L6, `qwen4_moe` L30/L35), sibling MAD is ~1–2% of the median, so a natural 25–32% variation (`ratio = 1.25..1.32`) already reaches `z_lin = 12.2..16.6`. Pairing **`EXPERT_SCALE_RATIO = 1.75`** (`ceil20(1.25 * max_train_ratio) = 1.75` on every unfloored LOFO fold, > 26% above the 76-layer null max `1.386`) with **`EXPERT_SCALE_Z = 10.0`** achieves **`0/76` (0.0%)** unfloored LOFO false alarms across all 7 families while catching whole-expert upward rescaling (`x2`, `x4`) without extra memory or streaming passes. In production (`src/weightsentry/moe.py`), the combined expert Frobenius norm is computed from the canonical per-neuron norms (`ngc, nuc, ndc`) so it stays invariant under function-preserving pre-MLP norm and per-neuron `up/down` rescalings while still scaling linearly by `k` under a whole-expert rescale by `k`. Signal format: `"expert <e> weights are <r>x larger than its siblings (scale z <z>)"`.

### 5.3 Combined Leave-One-Family-Out Rate (All MoE Signals Together)

Evaluating Lazarus per-expert/shared/pooled, router row-norm (`ROUTER_OUTLIER_Z`), and per-expert Frobenius weight-scale (`EXPERT_SCALE_RATIO` & `EXPERT_SCALE_Z`) together gives:
- `deepseek_v2`, `granite_moe`, `lfm2_moe`, `olmoe`, `qwen35_moe`, `qwen3_moe`: **`0.0%`** held-out (`0/81` layers).
- `qwen4_moe`: **`1/10` (10.0%)** held-out with the post-hoc `20.0` router floor (`0` expert-scale hits, `1` canonical-unnormed Lazarus hit on L35); without the post-hoc router floor, held-out `qwen4_moe` router LOFO would flag **`5/10` layers**.
- Combined worst held-out family rate recorded in `moe.CALIBRATION["layer_false_alarm_rate"]`: **`0.1`** (`1/91 = 1.1%` pooled).

## 6. Limitations

1. **Finite per-family sample size**: Several large families (`qwen4_moe`, `deepseek_v2`, `qwen3_moe`, `qwen35_moe`) were sampled at `8..11` evenly spaced layers rather than all layers; Wilson 95% upper confidence bounds on `0/10` are `27.8%`, and a single flagged layer in `n = 10` equals `10.0%`.
2. **`canonical-unnormed` tail**: Models without allow-listed pre-MLP norm folding (such as `qwen4_moe` with hyper-connection norms) exhibit systematically wider natural gate-up cosine and sibling-z tails than `canonical` models, which drove the `1/10 (10.0%)` held-out rate on `qwen4_moe`. Adding allow-listed norm folding for future architectures where the exact norm convention is verified reduces this spread at the source.
3. **Scope of single-model features**: Together, the calibrated Lazarus, router row-norm, and per-expert Frobenius weight-scale checks cover single-neuron implants, large upward whole-expert rescaling (`>= 1.75x`, `z >= 10`), and extreme router row-norm bias (`z >= 22`). They do not detect subtle rank-1 expert edits, sub-threshold (`< 1.75x`) or downward rescaling, distributed finetune backdoors, or non-SwiGLU blocks — use `--baseline` weight-delta mode when an official base checkpoint is available. Raising `MOE_F1_COS_THRESHOLD` / `MOE_F4_COS_THRESHOLD` to `0.82` trades sensitivity to weakly aligned (`0.55 < cos <= 0.82`) single-neuron edits for a sharp drop in false alarms.
4. **Formats and quantizations**: Data was collected on GGUF `Q4_K_M` / `UD-Q4_K_M` / `Q8_0` checkpoints. Unseen MoE architectures, FP16/BF16 safetensors, or aggressive 2-bit/3-bit quantizations may exhibit different tail behavior.

## 7. Reproducing the Calibration

Offline verification (uses committed JSON data in `tools/calibration/data/`, zero network access):

```bash
pip install -e ".[dev,layers]"
python tools/calibration/calibrate.py --verify
pytest -p no:cacheprovider -rs tests/test_calibration.py
```

Re-collecting the official null data from Hugging Face via HTTP Range (zero model files stored on disk):

```bash
python tools/calibration/collect.py --io-workers 3
python tools/calibration/collect_router_norms.py
python tools/calibration/collect_expert_norms.py
python tools/calibration/calibrate.py --verify
```
