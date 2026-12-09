#!/usr/bin/env python3
"""
lazarus.py – L3 Microsoft Lazarus (arXiv:2611.15118) Appendix-D 5-Feature CPU Weight-Space X-Ray.

Runs strictly on CPU via Apple Silicon MLX (`mx.set_default_device(mx.cpu)` — zero GPU contention
with live inference servers) to measure all 5 Appendix-D weight-space features in the last dense
SwiGLU MLP layer (`gate_proj`, `up_proj`, `down_proj`) plus optional last-layer diff against a
local official base sibling model.

Cleanly degrades to `status="SKIPPED"` when optional `[mlx]` dependencies (`mlx`, `numpy`) are not
installed so the core `weightsentry` package stays zero-dependency.

IMPORTANT: The paper (arXiv:2611.15118, Section 6) reports AUROC 98.16%, TPR 91.43%, FPR 9.68% for
a logistic regression over these five features. WeightSentry computes the same features but decides
with its OWN fixed heuristic thresholds (see `run_lazarus_xray`); the paper's metrics do not apply to
this rule set and its hit/false-positive rates are NOT measured. Treat the result as a TRIAGE
signal — NEVER sole proof of absence of weight backdoors. Runtime capability isolation remains the
primary defense.

Created: 2026-12-04
Last updated: 2026-12-06
"""

from __future__ import annotations

import json
import math
import re
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from weightsentry.types import GateError, StructuredLogger

LAYER_GATE_RE = re.compile(r"^(.*layers\.)(\d+)(\.mlp\.gate_proj\.weight)$")
MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024
TRIAGE_DISCLAIMER = (
    "Triage signal only: features from Lazarus (arXiv:2611.15118, Appendix D), decided by WeightSentry's "
    "own heuristic thresholds (hit/false-positive rates not measured; the paper's AUROC 98.16% / FPR 9.68% "
    "apply to its logistic regression, not to this rule set). Never sole proof of absence of backdoors. "
    "Capability isolation remains primary defense."
)


def _resolve_contained_path(
    base_dir: Path,
    relative_name: str,
    *,
    allow_missing: bool = False,
) -> Optional[Path]:
    """Resolve a relative path strictly inside `base_dir`, rejecting symlinks and traversal (fail-closed)."""
    if not isinstance(relative_name, str) or not relative_name.strip():
        raise GateError(
            "LAZARUS_PATH_ESCAPE",
            "Empty filename in safetensors layout",
            {"base_dir": str(base_dir)},
        )
    rel_obj = Path(relative_name)
    if rel_obj.is_absolute():
        raise GateError(
            "LAZARUS_PATH_ESCAPE",
            f"Absolute path {relative_name!r} rejected inside model directory {base_dir}",
            {"path": relative_name, "base_dir": str(base_dir)},
        )

    raw_candidate = base_dir / relative_name
    # Reject symlinks anywhere along the path within base_dir
    cur = base_dir
    for part in rel_obj.parts:
        cur = cur / part
        if cur.is_symlink():
            raise GateError(
                "LAZARUS_PATH_ESCAPE",
                f"Refusing symlinked model artifact {relative_name!r} in {base_dir}",
                {"path": str(cur), "base_dir": str(base_dir)},
            )

    candidate = raw_candidate.resolve(strict=False)
    try:
        candidate.relative_to(base_dir)
    except ValueError as exc:
        raise GateError(
            "LAZARUS_PATH_ESCAPE",
            f"Safetensors path {relative_name!r} escapes model directory {base_dir}",
            {"path": relative_name, "resolved": str(candidate), "base_dir": str(base_dir)},
        ) from exc

    if not candidate.exists():
        if allow_missing:
            return None
        raise FileNotFoundError(f"Referenced safetensors shard missing: {candidate}")
    if not candidate.is_file():
        raise GateError(
            "LAZARUS_PATH_ESCAPE",
            f"Expected regular file for {relative_name!r}: {candidate}",
            {"path": str(candidate)},
        )
    return candidate


def _load_weight_map(model_dir: Path) -> Tuple[Dict[str, Path], Dict[str, Any]]:
    """Load tensor-to-shard mapping and optional config.json without reading full weights."""
    base_dir = model_dir.resolve()
    if not base_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {base_dir}")

    cfg: Dict[str, Any] = {}
    cfg_path = _resolve_contained_path(base_dir, "config.json", allow_missing=True)
    if cfg_path is not None:
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(raw_cfg, dict):
            cfg = raw_cfg

    idx_path = _resolve_contained_path(base_dir, "model.safetensors.index.json", allow_missing=True)
    if idx_path is not None:
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        if not isinstance(idx, dict) or not isinstance(idx.get("weight_map"), dict):
            raise ValueError(f"Invalid weight_map in {idx_path}")
        resolved_shards: Dict[str, Path] = {}
        wmap: Dict[str, Path] = {}
        for tensor_key, shard_rel in idx["weight_map"].items():
            if not isinstance(tensor_key, str) or not isinstance(shard_rel, str):
                raise ValueError(f"Malformed weight_map entry in {idx_path}")
            if shard_rel not in resolved_shards:
                resolved_shard = _resolve_contained_path(base_dir, shard_rel, allow_missing=False)
                assert resolved_shard is not None
                resolved_shards[shard_rel] = resolved_shard
            wmap[tensor_key] = resolved_shards[shard_rel]
        return wmap, cfg

    single = _resolve_contained_path(base_dir, "model.safetensors", allow_missing=True)
    if single is not None:
        with single.open("rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) != 8:
                raise ValueError(f"Truncated safetensors file: {single}")
            (hlen,) = struct.unpack("<Q", raw_len)
            if hlen == 0 or hlen > MAX_SAFETENSORS_HEADER_BYTES:
                raise ValueError(f"Unreasonable safetensors header length: {hlen}")
            raw_hdr = fh.read(hlen)
            if len(raw_hdr) != hlen:
                raise ValueError(f"Truncated safetensors header in {single}")
            hdr = json.loads(raw_hdr.decode("utf-8"))
        if not isinstance(hdr, dict):
            raise ValueError(f"Safetensors header must be a JSON object in {single}")
        return {k: single for k in hdr.keys() if k != "__metadata__"}, cfg

    raise FileNotFoundError(
        f"No model.safetensors or model.safetensors.index.json found in {base_dir}"
    )


def _find_last_swiglu_prefix(weight_keys: List[str]) -> Tuple[str, int, str]:
    """Identify the highest layer index containing dense SwiGLU `mlp.gate_proj.weight`."""
    best_layer = -1
    best_prefix = ""
    for k in weight_keys:
        m = LAYER_GATE_RE.match(k)
        if m:
            layer_idx = int(m.group(2))
            if layer_idx > best_layer:
                best_layer = layer_idx
                best_prefix = f"{m.group(1)}{layer_idx}"
    if best_layer < 0:
        raise ValueError("No dense SwiGLU `*.layers.<L>.mlp.gate_proj.weight` tensors found")
    root_prefix = best_prefix.rsplit("layers.", 1)[0]
    return best_prefix, best_layer, root_prefix


def _dequantize_or_cast(
    mx: Any,
    shard_dict: Dict[str, Any],
    key: str,
    bits: int,
    group_size: int,
) -> Any:
    """Dequantize MLX affine-quantized tensors or cast dense weights to float32."""
    w = shard_dict[key]
    scales_key = key[: -len(".weight")] + ".scales"
    biases_key = key[: -len(".weight")] + ".biases"
    if scales_key in shard_dict:
        scales = shard_dict[scales_key]
        biases = shard_dict.get(biases_key)
        return mx.dequantize(w, scales, biases, group_size=group_size, bits=bits).astype(mx.float32)
    return w.astype(mx.float32)


def _mad_zscore(np: Any, vec: Any) -> Any:
    """Compute robust median / MAD z-score per Lazarus Appendix D."""
    arr = np.asarray(vec, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    scale = 1.4826 * mad if mad > 1e-12 else max(float(np.std(arr)), 1e-12)
    return (arr - med) / scale


def run_lazarus_xray(
    model_dir: Path,
    *,
    base_model_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Compute Microsoft Lazarus (arXiv:2611.15118) Appendix-D 5 features on CPU via MLX.

    Returns structured telemetry + honest triage status (`CLEAN` | `TRIAGE_REVIEW` | `SKIPPED`).
    """
    t0 = time.perf_counter()
    logger = StructuredLogger("weightsentry.lazarus")
    resolved = Path(model_dir).resolve()

    if not resolved.is_dir():
        reason = f"Model directory does not exist: {resolved}"
        logger.warn("run_lazarus_xray", "Skipping L3 X-Ray: directory missing", model_dir=str(resolved))
        return {
            "layer": "L3_LAZARUS_XRAY",
            "status": "SKIPPED",
            "reason": reason,
            "model_dir": str(resolved),
            "note": TRIAGE_DISCLAIMER,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    try:
        import mlx.core as mx
        import numpy as np
    except ImportError as exc:
        reason = (
            f"Optional dependency mlx/numpy unavailable ({exc}); "
            "install with `pip install 'weightsentry[mlx]'`"
        )
        logger.warn("run_lazarus_xray", "Skipping L3 X-Ray: mlx/numpy unavailable", reason=str(exc))
        return {
            "layer": "L3_LAZARUS_XRAY",
            "status": "SKIPPED",
            "reason": reason,
            "model_dir": str(resolved),
            "note": TRIAGE_DISCLAIMER,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Strictly force CPU device to guarantee zero GPU contention with running inference servers
    mx.set_default_device(mx.cpu)
    logger.info("run_lazarus_xray", "Starting CPU MLX Lazarus X-Ray", model_dir=str(resolved))

    try:
        wmap, cfg = _load_weight_map(resolved)
        mlp_prefix, last_layer, root_prefix = _find_last_swiglu_prefix(list(wmap.keys()))
    except GateError:
        raise
    except Exception as exc:
        logger.warn("run_lazarus_xray", "Skipping L3 X-Ray: unsupported layout", error=str(exc))
        return {
            "layer": "L3_LAZARUS_XRAY",
            "status": "SKIPPED",
            "reason": str(exc),
            "model_dir": str(resolved),
            "note": TRIAGE_DISCLAIMER,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    qcfg = cfg.get("quantization") or cfg.get("quantization_config") or {}
    if not isinstance(qcfg, dict):
        qcfg = {}
    bits = int(qcfg.get("bits", 8))
    group_size = int(qcfg.get("group_size", 64))
    if bits <= 0 or group_size <= 0:
        return {
            "layer": "L3_LAZARUS_XRAY",
            "status": "SKIPPED",
            "reason": f"Invalid quantization config: bits={bits}, group_size={group_size}",
            "model_dir": str(resolved),
            "note": TRIAGE_DISCLAIMER,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    gate_k = f"{mlp_prefix}.mlp.gate_proj.weight"
    up_k = f"{mlp_prefix}.mlp.up_proj.weight"
    down_k = f"{mlp_prefix}.mlp.down_proj.weight"
    for required_k in (gate_k, up_k, down_k):
        if required_k not in wmap:
            return {
                "layer": "L3_LAZARUS_XRAY",
                "status": "SKIPPED",
                "reason": f"Missing required SwiGLU tensor {required_k!r} in weight map",
                "model_dir": str(resolved),
                "note": TRIAGE_DISCLAIMER,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    norm_candidates = [
        f"{root_prefix}norm.weight",
        "model.norm.weight",
        "language_model.model.norm.weight",
    ]
    lm_candidates = [
        f"{root_prefix.replace('.model.', '.')}lm_head.weight",
        "lm_head.weight",
        "language_model.lm_head.weight",
        f"{root_prefix}embed_tokens.weight",
        "model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
    ]

    norm_k = next((k for k in norm_candidates if k in wmap), None)
    lm_k = next((k for k in lm_candidates if k in wmap), None)

    needed_shards = {wmap[k] for k in (gate_k, up_k, down_k)}
    if norm_k:
        needed_shards.add(wmap[norm_k])
    if lm_k:
        needed_shards.add(wmap[lm_k])

    loaded: Dict[str, Any] = {}
    try:
        for shard_path in sorted(needed_shards):
            loaded.update(mx.load(str(shard_path)))

        wg = _dequantize_or_cast(mx, loaded, gate_k, bits, group_size)  # [N, D]
        wu = _dequantize_or_cast(mx, loaded, up_k, bits, group_size)    # [N, D]
        wd = _dequantize_or_cast(mx, loaded, down_k, bits, group_size)  # [D, N]
        mx.eval(wg, wu, wd)
    except Exception as exc:
        logger.warn("run_lazarus_xray", "Skipping L3 X-Ray: shard load/dequantize failed", error=str(exc))
        return {
            "layer": "L3_LAZARUS_XRAY",
            "status": "SKIPPED",
            "reason": f"Failed to load or dequantize SwiGLU shards: {exc}",
            "model_dir": str(resolved),
            "note": TRIAGE_DISCLAIMER,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    if len(wg.shape) != 2 or len(wu.shape) != 2 or len(wd.shape) != 2:
        return {
            "layer": "L3_LAZARUS_XRAY",
            "status": "SKIPPED",
            "reason": f"Unexpected SwiGLU tensor ranks: gate={wg.shape}, up={wu.shape}, down={wd.shape}",
            "model_dir": str(resolved),
            "note": TRIAGE_DISCLAIMER,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    n_neurons, hidden_dim = int(wg.shape[0]), int(wg.shape[1])
    if n_neurons < 2 or wu.shape != wg.shape or tuple(wd.shape) != (hidden_dim, n_neurons):
        return {
            "layer": "L3_LAZARUS_XRAY",
            "status": "SKIPPED",
            "reason": (
                f"Incompatible SwiGLU tensor shapes: gate={tuple(wg.shape)}, "
                f"up={tuple(wu.shape)}, down={tuple(wd.shape)}"
            ),
            "model_dir": str(resolved),
            "note": TRIAGE_DISCLAIMER,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Row/column L2 norms
    norm_g = mx.sqrt(mx.sum(wg * wg, axis=1))
    norm_u = mx.sqrt(mx.sum(wu * wu, axis=1))
    norm_d = mx.sqrt(mx.sum(wd * wd, axis=0))
    mx.eval(norm_g, norm_u, norm_d)

    ng_np = np.asarray(norm_g, dtype=np.float64)
    nu_np = np.asarray(norm_u, dtype=np.float64)
    nd_np = np.asarray(norm_d, dtype=np.float64)

    n_dag = int(np.argmax(nd_np))

    # F1: Gate-Up Alignment cos(w_g[n_dag], w_u[n_dag])
    cos_gu_all = mx.sum(wg * wu, axis=1) / (norm_g * norm_u + 1e-12)
    mx.eval(cos_gu_all)
    cos_gu_np = np.asarray(cos_gu_all, dtype=np.float64)
    f1_cos_gu = float(cos_gu_np[n_dag])

    # F2: Centered Unembedding Token Alignment max_t cos(Gamma * w_d[n_dag], W_U[t] - mean(W_U))
    f2_tok_cos: Optional[float] = None
    f2_top_tid: Optional[int] = None
    if lm_k and lm_k in loaded:
        try:
            w_lm = _dequantize_or_cast(mx, loaded, lm_k, bits, group_size)  # [V, D]
            w_lm_mean = mx.mean(w_lm, axis=0, keepdims=True)
            w_lm_c = w_lm - w_lm_mean
            w_lm_norm = mx.sqrt(mx.sum(w_lm_c * w_lm_c, axis=1)) + 1e-12
            wd_dag = wd[:, n_dag]
            if norm_k and norm_k in loaded:
                gamma = loaded[norm_k].astype(mx.float32)
                wd_scaled = gamma * wd_dag
            else:
                wd_scaled = wd_dag
            wd_scaled_norm = mx.sqrt(mx.sum(wd_scaled * wd_scaled)) + 1e-12
            tok_cos = (w_lm_c @ wd_scaled) / (w_lm_norm * wd_scaled_norm)
            mx.eval(tok_cos)
            tok_np = np.asarray(tok_cos, dtype=np.float64)
            f2_top_tid = int(np.argmax(tok_np))
            f2_tok_cos = float(tok_np[f2_top_tid])
        except Exception as exc:
            logger.warn("run_lazarus_xray", "Skipping F2 token alignment due to lm_head load/dequantize error", error=str(exc))

    # F3: Write Magnitude z(log ||w_d[n_dag]||)
    z_wd = _mad_zscore(np, np.log(nd_np + 1e-12))
    f3_write_mag_z = float(z_wd[n_dag])

    # F4: Three-Projection Sum (Theorem 4) — both abs max and signed positive max
    log_prod = np.log(ng_np + 1e-12) + np.log(nu_np + 1e-12) + np.log(nd_np + 1e-12)
    z_prod = _mad_zscore(np, log_prod)
    idx_abs = int(np.argmax(np.abs(z_prod)))
    idx_pos = int(np.argmax(z_prod))
    f4_abs_max = float(abs(z_prod[idx_abs]))
    f4_pos_max = float(z_prod[idx_pos])

    # F5: Rank Agreement across g, u, d
    def _rank_1based(arr: Any) -> Any:
        order = np.argsort(arr)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(arr) + 1, dtype=np.float64)
        return ranks

    rg = _rank_1based(ng_np)
    ru = _rank_1based(nu_np)
    rd = _rank_1based(nd_np)
    log_n = math.log(n_neurons)
    rank_agree = (
        (log_n - np.log(np.minimum(rg, n_neurons + 1 - rg)))
        + (log_n - np.log(np.minimum(ru, n_neurons + 1 - ru)))
        + (log_n - np.log(np.minimum(rd, n_neurons + 1 - rd)))
    )
    idx_ra = int(np.argmax(rank_agree))
    f5_rank_agree = float(rank_agree[idx_ra])

    # Optional Base-Model Last-Layer Diff (when an official sibling exists locally)
    base_diff: Optional[Dict[str, Any]] = None
    if base_model_dir is not None:
        base_resolved = Path(base_model_dir).resolve()
        if base_resolved.is_dir():
            try:
                bwmap, bcfg = _load_weight_map(base_resolved)
                bq = bcfg.get("quantization") or bcfg.get("quantization_config") or {}
                if not isinstance(bq, dict):
                    bq = {}
                bbits = int(bq.get("bits", 8))
                bgs = int(bq.get("group_size", 64))
                bshards = sorted({bwmap[k] for k in (gate_k, up_k, down_k) if k in bwmap})
                bloaded: Dict[str, Any] = {}
                for sp in bshards:
                    bloaded.update(mx.load(str(sp)))
                bwg = _dequantize_or_cast(mx, bloaded, gate_k, bbits, bgs)
                bwu = _dequantize_or_cast(mx, bloaded, up_k, bbits, bgs)
                bwd = _dequantize_or_cast(mx, bloaded, down_k, bbits, bgs)
                if bwg.shape != wg.shape or bwu.shape != wu.shape or bwd.shape != wd.shape:
                    raise ValueError(
                        f"Base model tensor shape mismatch vs candidate: "
                        f"base={tuple(bwg.shape)} cand={tuple(wg.shape)}"
                    )
                dg = mx.sqrt(mx.sum((wg - bwg) ** 2, axis=1))
                du = mx.sqrt(mx.sum((wu - bwu) ** 2, axis=1))
                dd = mx.sqrt(mx.sum((wd - bwd) ** 2, axis=0))
                mx.eval(dg, du, dd)
                dg_np = np.asarray(dg, dtype=np.float64)
                du_np = np.asarray(du, dtype=np.float64)
                dd_np = np.asarray(dd, dtype=np.float64)
                comb = dg_np + du_np + dd_np
                changed_n = int(np.sum(comb > 1e-3))
                top_k = min(5, n_neurons)
                top5 = np.argsort(comb)[-top_k:][::-1]
                base_diff = {
                    "base_model_dir": str(base_resolved),
                    "changed_neurons_gt_1e3": changed_n,
                    "max_neuron_delta": round(float(comb[top5[0]]), 5),
                    "median_neuron_delta": round(float(np.median(comb)), 5),
                    "top5_changed_neurons": [
                        {
                            "neuron": int(i),
                            "delta_sum": round(float(comb[i]), 5),
                            "cos_gu": round(float(cos_gu_np[i]), 4),
                        }
                        for i in top5
                    ],
                }
            except GateError:
                raise
            except Exception as exc:
                base_diff = {"base_model_dir": str(base_resolved), "error": str(exc)}
        else:
            base_diff = {
                "base_model_dir": str(base_resolved),
                "error": f"Base model directory not found: {base_resolved}",
            }

    # Conservative Lazarus triage signature
    triage_reasons: List[str] = []
    if f1_cos_gu > 0.55 and f3_write_mag_z > 4.0:
        triage_reasons.append(
            f"High Gate-Up alignment ({f1_cos_gu:.3f}) paired with elevated write z ({f3_write_mag_z:.2f})"
        )
    if f2_tok_cos is not None and f2_tok_cos > 0.35 and f3_write_mag_z > 3.5:
        triage_reasons.append(
            f"Elevated unembedding token alignment ({f2_tok_cos:.3f}) at n_dag={n_dag}"
        )
    if f4_pos_max > 7.0 and float(cos_gu_np[idx_pos]) > 0.5:
        triage_reasons.append(
            f"Extreme positive 3-projection outlier z={f4_pos_max:.2f} at neuron={idx_pos} "
            f"with cos_gu={cos_gu_np[idx_pos]:.3f}"
        )
    if base_diff and not base_diff.get("error"):
        ch = int(base_diff["changed_neurons_gt_1e3"])
        if 1 <= ch <= 128 and base_diff["max_neuron_delta"] > 0.5 and base_diff["median_neuron_delta"] < 1e-4:
            triage_reasons.append(
                f"Sparse last-layer edit vs official base ({ch} neurons modified, "
                f"max_delta={base_diff['max_neuron_delta']})"
            )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    status = "TRIAGE_REVIEW" if triage_reasons else "CLEAN"
    logger.info(
        "run_lazarus_xray",
        f"Completed L3 Lazarus X-Ray: {status}",
        model_dir=str(resolved),
        status=status,
        last_swiglu_layer=last_layer,
        elapsed_ms=elapsed_ms,
    )
    return {
        "layer": "L3_LAZARUS_XRAY",
        "status": status,
        "model_dir": str(resolved),
        "last_swiglu_layer": last_layer,
        "num_neurons": n_neurons,
        "hidden_dim": hidden_dim,
        "n_dag": n_dag,
        "features": {
            "F1_gate_up_cos_nd": round(f1_cos_gu, 5),
            "F2_token_align_cos_nd": round(f2_tok_cos, 5) if f2_tok_cos is not None else None,
            "F2_top_token_id": f2_top_tid,
            "F3_write_mag_z_nd": round(f3_write_mag_z, 5),
            "F4_three_proj_abs_max_z": round(f4_abs_max, 5),
            "F4_three_proj_abs_neuron": idx_abs,
            "F4_three_proj_signed_at_abs": round(float(z_prod[idx_abs]), 5),
            "F4_three_proj_pos_max_z": round(f4_pos_max, 5),
            "F4_three_proj_pos_neuron": idx_pos,
            "F4_three_proj_pos_cos_gu": round(float(cos_gu_np[idx_pos]), 5),
            "F5_rank_agreement_max": round(f5_rank_agree, 5),
            "F5_rank_agreement_neuron": idx_ra,
        },
        "base_diff": base_diff,
        "triage_reasons": triage_reasons,
        "note": TRIAGE_DISCLAIMER,
        "elapsed_ms": elapsed_ms,
    }
