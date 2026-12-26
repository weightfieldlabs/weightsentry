#!/usr/bin/env python3
"""
test_layerscan_moe_st.py – Safetensors MoE planning/streaming and MLX-quantized weight support.

Builds tiny safetensors + config.json directories by hand (no network, no downloads) for every
supported MoE naming scheme (per-expert HF, Mixtral, Granite with D == 2N, fused Qwen4 with
`model.language_model.layers.` prefix and `mtp.` decoy, MLX `switch_mlp` 4-bit, dense MLX 4-bit,
and DeepSeek-style mixed dense/MoE) plus fail-closed SKIPPED cases for unknown/inconsistent layouts
and non-affine quantization.

Created: 2026-12-25
Last updated: 2026-12-25
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

np = pytest.importorskip("numpy")

from weightsentry import layerscan  # noqa: E402
from weightsentry.layerscan import LayerScanError, SafetensorsModel  # noqa: E402


def _write_safetensors_typed(path: Path, tensors: Dict[str, Tuple["np.ndarray", str]]) -> None:
    """Write a safetensors file where each tensor specifies `(ndarray, st_dtype)`."""
    hdr: Dict[str, Any] = {}
    parts: List[bytes] = []
    cur = 0
    for name, (arr, dtype) in tensors.items():
        if dtype == "BF16":
            raw = (arr.astype(np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()
        elif dtype == "F16":
            raw = arr.astype("<f2").tobytes()
        elif dtype == "F32":
            raw = arr.astype("<f4").tobytes()
        elif dtype == "U32":
            raw = arr.astype("<u4").tobytes()
        elif dtype == "U8":
            raw = arr.astype(np.uint8).tobytes()
        else:
            raise ValueError(f"unsupported test dtype {dtype}")
        hdr[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [cur, cur + len(raw)]}
        parts.append(raw)
        cur += len(raw)
    h = json.dumps(hdr).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(parts))


def _make_model_dir(
    tmp_path: Path,
    name: str,
    tensors: Dict[str, Tuple["np.ndarray", str]],
    cfg: Dict[str, Any],
) -> Path:
    md = tmp_path / name
    md.mkdir()
    _write_safetensors_typed(md / "model.safetensors", tensors)
    (md / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return md


def _affine_quantize_np(
    w: "np.ndarray", *, bits: int = 4, group_size: int = 32
) -> Tuple["np.ndarray", "np.ndarray", "np.ndarray"]:
    """Pure-numpy MLX affine quantizer (bits in {2, 4, 8}) for deterministic fixture creation."""
    assert bits in (2, 4, 8)
    arr = np.asarray(w, dtype=np.float32)
    lead = arr.shape[:-1]
    cols = arr.shape[-1]
    assert cols % group_size == 0
    n_groups = cols // group_size
    g = arr.reshape(-1, n_groups, group_size)
    lo = g.min(axis=-1)
    hi = g.max(axis=-1)
    levels = (1 << bits) - 1
    scales = np.where(hi > lo, (hi - lo) / levels, 1.0).astype(np.float32)
    biases = lo.astype(np.float32)
    q = np.clip(np.round((g - biases[:, :, None]) / scales[:, :, None]), 0, levels).astype(np.uint8)
    q = q.reshape(-1, cols)
    per_byte = 8 // bits
    q_bytes = np.zeros((q.shape[0], cols // per_byte), dtype=np.uint8)
    for k in range(per_byte):
        q_bytes |= q[:, k::per_byte] << (k * bits)
    words = q_bytes.view("<u4").reshape(*lead, (cols * bits) // 32)
    return words, scales.reshape(*lead, n_groups), biases.reshape(*lead, n_groups)


def _fetch_step_raw(model: SafetensorsModel, step: Dict[str, Any]) -> Dict[str, bytes]:
    return {n: model.fetch(n) for n in step["fetch"]}


def _consume_moe_step(
    model: SafetensorsModel, step: Dict[str, Any], block: int
) -> Tuple["np.ndarray", "np.ndarray", "np.ndarray", "np.ndarray | None", Dict[str, "np.ndarray"] | None, "np.ndarray | None"]:
    """Simulate a full MoE consumer: pop every tensor in `step['fetch']`, check lockstep & shapes."""
    raw = _fetch_step_raw(model, step)
    e_cnt, n_cnt, d_cnt = step["experts"], step["neurons"], step["hidden"]

    gate_it, up_it, down_it = model.moe_rows(step, raw, block)
    g_blocks, u_blocks = [], []
    for bg, bu in zip(gate_it, up_it):
        assert bg.dtype == np.float32 and bu.dtype == np.float32
        assert len(bg) == len(bu) and 1 <= len(bg) <= block
        assert bg.shape[1] == d_cnt and bu.shape[1] == d_cnt
        g_blocks.append(bg)
        u_blocks.append(bu)
    # Ensure neither iterator has leftover blocks after zip
    assert list(gate_it) == [] and list(up_it) == []

    d_blocks = []
    for bd in down_it:
        assert bd.dtype == np.float32
        assert 1 <= len(bd) <= block and bd.shape[1] == n_cnt
        d_blocks.append(bd)

    g_arr = np.concatenate(g_blocks, axis=0).reshape(e_cnt, n_cnt, d_cnt)
    u_arr = np.concatenate(u_blocks, axis=0).reshape(e_cnt, n_cnt, d_cnt)
    d_arr = np.concatenate(d_blocks, axis=0).reshape(e_cnt, d_cnt, n_cnt)

    router_arr = None
    if step["router"] is not None:
        router_arr = np.concatenate(list(model.rows(step["router"], raw, block)), axis=0)
        assert router_arr.shape == (e_cnt, d_cnt)

    shared_arrs = None
    if step["shared"] is not None:
        shared_arrs = {
            part: np.concatenate(list(model.rows(tname, raw, block)), axis=0)
            for part, tname in step["shared"].items()
        }

    norm_arr = None
    if step["norm"] is not None:
        norm_arr = layerscan.load_vector(model, step["norm"], raw)

    # Contract invariant: every fetched tensor (including MLX companions) was popped from raw
    assert raw == {}, f"unconsumed raw tensors: {sorted(raw)}"
    return g_arr, u_arr, d_arr, router_arr, shared_arrs, norm_arr


# ---------------------------------------------------------------- per-expert HF


def test_per_expert_hf_plan_and_moe_rows(tmp_path: Path) -> None:
    rng = np.random.default_rng(10)
    E, N, D, Ns = 4, 6, 8, 5
    gate = rng.normal(0, 0.2, (E, N, D)).astype(np.float32)
    up = rng.normal(0, 0.2, (E, N, D)).astype(np.float32)
    down = rng.normal(0, 0.2, (E, D, N)).astype(np.float32)
    router = rng.normal(0, 0.2, (E, D)).astype(np.float32)
    sh_g = rng.normal(0, 0.2, (Ns, D)).astype(np.float32)
    sh_u = rng.normal(0, 0.2, (Ns, D)).astype(np.float32)
    sh_d = rng.normal(0, 0.2, (D, Ns)).astype(np.float32)
    norm = rng.uniform(0.5, 1.5, (D,)).astype(np.float32)

    tensors: Dict[str, Tuple[np.ndarray, str]] = {
        "model.layers.0.mlp.gate.weight": (router, "F32"),
        "model.layers.0.mlp.shared_experts.gate_proj.weight": (sh_g, "F32"),
        "model.layers.0.mlp.shared_experts.up_proj.weight": (sh_u, "F32"),
        "model.layers.0.mlp.shared_experts.down_proj.weight": (sh_d, "F32"),
        "model.layers.0.post_attention_layernorm.weight": (norm, "F32"),
    }
    for e in range(E):
        tensors[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] = (gate[e], "F32")
        tensors[f"model.layers.0.mlp.experts.{e}.up_proj.weight"] = (up[e], "F32")
        tensors[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] = (down[e], "F32")

    md = _make_model_dir(tmp_path, "hf_per_expert", tensors, {"model_type": "qwen3_moe", "num_experts": E})
    model = SafetensorsModel(md)
    try:
        plan = model.layer_plan()
        assert len(plan) == 1
        step = plan[0]
        assert step["kind"] == "moe"
        assert (step["experts"], step["neurons"], step["hidden"]) == (E, N, D)
        assert step["router"] == "model.layers.0.mlp.gate.weight"
        assert step["norm"] == "model.layers.0.post_attention_layernorm.weight"
        assert step["shared"] == {
            "gate": "model.layers.0.mlp.shared_experts.gate_proj.weight",
            "up": "model.layers.0.mlp.shared_experts.up_proj.weight",
            "down": "model.layers.0.mlp.shared_experts.down_proj.weight",
        }
        # Test both block=5 (< N, does not divide N or D) and block=10 (> N, straddling)
        for blk in (5, 10):
            g_out, u_out, d_out, r_out, sh_out, n_out = _consume_moe_step(model, step, block=blk)
            np.testing.assert_array_equal(g_out, gate)
            np.testing.assert_array_equal(u_out, up)
            np.testing.assert_array_equal(d_out, down)
            np.testing.assert_array_equal(r_out, router)
            assert sh_out is not None
            np.testing.assert_array_equal(sh_out["gate"], sh_g)
            np.testing.assert_array_equal(sh_out["up"], sh_u)
            np.testing.assert_array_equal(sh_out["down"], sh_d)
            np.testing.assert_allclose(n_out, norm, rtol=0, atol=1e-6)
    finally:
        model.close()


# ---------------------------------------------------------------- Mixtral


def test_mixtral_plan_and_moe_rows(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    E, N, D = 3, 7, 10
    w1 = rng.normal(0, 0.2, (E, N, D)).astype(np.float32)  # gate
    w3 = rng.normal(0, 0.2, (E, N, D)).astype(np.float32)  # up
    w2 = rng.normal(0, 0.2, (E, D, N)).astype(np.float32)  # down
    router = rng.normal(0, 0.2, (E, D)).astype(np.float32)
    norm = rng.uniform(0.5, 1.5, (D,)).astype(np.float32)

    tensors: Dict[str, Tuple[np.ndarray, str]] = {
        "model.layers.0.block_sparse_moe.gate.weight": (router, "F32"),
        "model.layers.0.post_attention_layernorm.weight": (norm, "F32"),
    }
    for e in range(E):
        tensors[f"model.layers.0.block_sparse_moe.experts.{e}.w1.weight"] = (w1[e], "F32")
        tensors[f"model.layers.0.block_sparse_moe.experts.{e}.w3.weight"] = (w3[e], "F32")
        tensors[f"model.layers.0.block_sparse_moe.experts.{e}.w2.weight"] = (w2[e], "F32")

    md = _make_model_dir(tmp_path, "mixtral", tensors, {"model_type": "mixtral", "num_local_experts": E})
    model = SafetensorsModel(md)
    try:
        plan = model.layer_plan()
        assert len(plan) == 1
        step = plan[0]
        assert step["kind"] == "moe"
        assert (step["experts"], step["neurons"], step["hidden"]) == (E, N, D)
        assert step["router"] == "model.layers.0.block_sparse_moe.gate.weight"
        assert step["norm"] == "model.layers.0.post_attention_layernorm.weight"
        assert step["shared"] is None

        g_out, u_out, d_out, r_out, sh_out, n_out = _consume_moe_step(model, step, block=5)
        np.testing.assert_array_equal(g_out, w1)
        np.testing.assert_array_equal(u_out, w3)
        np.testing.assert_array_equal(d_out, w2)
        np.testing.assert_array_equal(r_out, router)
        assert sh_out is None
        np.testing.assert_allclose(n_out, norm, rtol=0, atol=1e-6)
    finally:
        model.close()


# ---------------------------------------------------------------- Granite MoE (D == 2N)


def test_granite_moe_d_equals_2n_bf16_and_ambiguous_skip(tmp_path: Path) -> None:
    rng = np.random.default_rng(12)
    E, N, D = 4, 6, 12  # D == 2N (square [E, 12, 12] input_linear, like granite-3.1-1b-a400m)
    gate = rng.normal(0.5, 0.1, (E, N, D)).astype(np.float32)   # distinct mean to verify gate vs up order
    up = rng.normal(-0.5, 0.1, (E, N, D)).astype(np.float32)
    input_linear = np.concatenate([gate, up], axis=1)           # [E, 2N, D] = [4, 12, 12]
    output_linear = rng.normal(0, 0.2, (E, D, N)).astype(np.float32)
    router = rng.normal(0, 0.2, (E, D)).astype(np.float32)
    norm = rng.uniform(0.5, 1.5, (D,)).astype(np.float32)

    tensors = {
        "model.layers.0.block_sparse_moe.input_linear.weight": (input_linear, "BF16"),
        "model.layers.0.block_sparse_moe.output_linear.weight": (output_linear, "BF16"),
        "model.layers.0.block_sparse_moe.router.layer.weight": (router, "BF16"),
        "model.layers.0.post_attention_layernorm.weight": (norm, "BF16"),
    }
    cfg = {
        "model_type": "granitemoe",
        "hidden_size": D,
        "intermediate_size": N,
        "num_local_experts": E,
    }
    md = _make_model_dir(tmp_path, "granite", tensors, cfg)
    model = SafetensorsModel(md)
    try:
        plan = model.layer_plan()
        assert len(plan) == 1
        step = plan[0]
        assert step["kind"] == "moe"
        assert (step["experts"], step["neurons"], step["hidden"]) == (E, N, D)
        assert step["router"] == "model.layers.0.block_sparse_moe.router.layer.weight"
        assert step["norm"] == "model.layers.0.post_attention_layernorm.weight"

        # block=10 straddles experts in down [4, 12, 6] (48 rows -> 10,10,10,10,8)
        g_out, u_out, d_out, r_out, _, n_out = _consume_moe_step(model, step, block=10)
        np.testing.assert_allclose(g_out, gate, rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(u_out, up, rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(d_out, output_linear, rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(r_out, router, rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(n_out, norm, rtol=1e-2, atol=1e-2)
        # Confirm first half is gate (+0.5) and second half is up (-0.5)
        assert float(g_out.mean()) > 0.3 and float(u_out.mean()) < -0.3
    finally:
        model.close()

    # Without hidden_size/intermediate_size in config.json, D == 2N orientation is ambiguous -> SKIPPED
    md_amb = _make_model_dir(tmp_path, "granite_ambiguous", tensors, {"model_type": "granitemoe"})
    m_amb = SafetensorsModel(md_amb)
    try:
        plan_amb = m_amb.layer_plan()
        assert len(plan_amb) == 1 and "skip" in plan_amb[0]
        assert "ambiguous" in plan_amb[0]["skip"]
    finally:
        m_amb.close()

    # Mismatched config.json -> SKIPPED
    md_bad = _make_model_dir(
        tmp_path, "granite_mismatch", tensors, {"model_type": "granitemoe", "hidden_size": 999, "intermediate_size": N}
    )
    m_bad = SafetensorsModel(md_bad)
    try:
        plan_bad = m_bad.layer_plan()
        assert len(plan_bad) == 1 and "skip" in plan_bad[0]
        assert "hidden_size" in plan_bad[0]["skip"]
    finally:
        m_bad.close()


# ---------------------------------------------------------------- Fused Qwen4 + language_model + mtp decoy


def test_fused_qwen4_language_model_prefix_and_mtp_decoy(tmp_path: Path) -> None:
    rng = np.random.default_rng(13)
    E, N, D, Ns = 4, 5, 14, 6
    gate = rng.normal(0.4, 0.1, (E, N, D)).astype(np.float32)
    up = rng.normal(-0.4, 0.1, (E, N, D)).astype(np.float32)
    gate_up = np.concatenate([gate, up], axis=1)  # [E, 2N, D]
    down = rng.normal(0, 0.2, (E, D, N)).astype(np.float32)
    router = rng.normal(0, 0.2, (E, D)).astype(np.float32)
    sh_g = rng.normal(0, 0.2, (Ns, D)).astype(np.float32)
    sh_u = rng.normal(0, 0.2, (Ns, D)).astype(np.float32)
    sh_d = rng.normal(0, 0.2, (D, Ns)).astype(np.float32)

    tensors = {
        # MTP decoy placed FIRST in the table to ensure prefix detection skips it
        "mtp.layers.0.mlp.experts.gate_up_proj": (np.zeros((E, 2 * N, D), np.float32), "BF16"),
        "mtp.layers.0.mlp.experts.down_proj": (np.zeros((E, D, N), np.float32), "BF16"),
        "mtp.layers.0.mlp.gate_proj.weight": (np.zeros((N, D), np.float32), "BF16"),
        # Real decoder layer under model.language_model.layers.
        "model.language_model.layers.0.mlp.experts.gate_up_proj": (gate_up, "BF16"),
        "model.language_model.layers.0.mlp.experts.down_proj": (down, "BF16"),
        "model.language_model.layers.0.mlp.gate.weight": (router, "BF16"),
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": (sh_g, "BF16"),
        "model.language_model.layers.0.mlp.shared_expert.up_proj.weight": (sh_u, "BF16"),
        "model.language_model.layers.0.mlp.shared_expert.down_proj.weight": (sh_d, "BF16"),
        "model.language_model.layers.0.mlp.shared_expert_gate.weight": (np.ones((1, D), np.float32), "BF16"),
        # qwen4_moe / qwen4_moe_text is not on the allow-list: must leave norm=None (no structural folding)
        "model.language_model.layers.0.post_attention_layernorm.weight": (np.ones(D, np.float32), "BF16"),
    }
    cfg = {
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": D,
            "moe_intermediate_size": N,
            "num_experts": E,
        },
    }
    md = _make_model_dir(tmp_path, "qwen4_fused", tensors, cfg)
    model = SafetensorsModel(md)
    try:
        assert model.meta["architecture"] == "qwen4_moe_text"
        assert model.norm_offset == 0.0
        plan = model.layer_plan()
        assert len(plan) == 1
        step = plan[0]
        assert step["layer"] == 0 and step["kind"] == "moe"
        assert (step["experts"], step["neurons"], step["hidden"]) == (E, N, D)
        assert step["norm"] is None
        assert "model.language_model.layers.0.post_attention_layernorm.weight" not in step["fetch"]
        assert step["router"] == "model.language_model.layers.0.mlp.gate.weight"
        assert step["shared"] == {
            "gate": "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
            "up": "model.language_model.layers.0.mlp.shared_expert.up_proj.weight",
            "down": "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
        }
        assert all(not n.startswith("mtp.") for n in step["fetch"])
        assert "model.language_model.layers.0.mlp.shared_expert_gate.weight" not in step["fetch"]
        assert step["identity"] == ["model.language_model.layers.0.mlp.shared_expert_gate.weight"]

        g_out, u_out, d_out, r_out, sh_out, n_out = _consume_moe_step(model, step, block=7)
        assert n_out is None
        np.testing.assert_allclose(g_out, gate, rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(u_out, up, rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(d_out, down, rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(r_out, router, rtol=1e-2, atol=1e-2)
        assert sh_out is not None
        np.testing.assert_allclose(sh_out["gate"], sh_g, rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(sh_out["up"], sh_u, rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(sh_out["down"], sh_d, rtol=1e-2, atol=1e-2)
    finally:
        model.close()

    rep_qwen4 = layerscan.scan_layers(md)
    assert rep_qwen4["results"][0]["signals_basis"] == "canonical-unnormed"

    # Also verify top-level model_type="qwen4_moe" (no text_config) leaves norm=None
    cfg_top = {
        "model_type": "qwen4_moe",
        "hidden_size": D,
        "moe_intermediate_size": N,
        "num_experts": E,
    }
    md_top = _make_model_dir(tmp_path, "qwen4_fused_top", tensors, cfg_top)
    model_top = SafetensorsModel(md_top)
    try:
        assert model_top.meta["architecture"] == "qwen4_moe"
        assert model_top.layer_plan()[0]["norm"] is None
    finally:
        model_top.close()


def test_moe_unlisted_zero_centered_norm_plant_not_masked(tmp_path: Path) -> None:
    """Unlisted MoE model_type with zero-centered (1+w) norm: a plant on dims with w=0 must stay
    visible (basis='canonical-unnormed', norm=None), not get masked by offset-0 norm folding."""
    rng = np.random.default_rng(19)
    E, N, D = 8, 64, 32
    w = rng.normal(0, 0.05, D).astype(np.float32)
    w[:8] = 0.0
    direction = np.zeros(D, np.float32)
    direction[:8] = rng.normal(0, 1, 8)
    direction /= np.linalg.norm(direction)

    tensors: Dict[str, Tuple[Any, str]] = {
        "model.layers.0.mlp.gate.weight": (rng.normal(0, 0.1, (E, D)).astype(np.float32), "F32"),
        "model.layers.0.post_attention_layernorm.weight": (w, "F32"),
    }
    for e in range(E):
        g = rng.normal(0, 0.02, (N, D)).astype(np.float32)
        u = rng.normal(0, 0.02, (N, D)).astype(np.float32)
        d = rng.normal(0, 0.02, (D, N)).astype(np.float32)
        if e == 2:
            g[7] = 0.6 * direction
            u[7] = 0.6 * direction + 0.01 * rng.normal(0, 1, D).astype(np.float32) * (np.arange(D) < 8)
            d[:, 7] *= 40.0
        tensors[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] = (g, "F32")
        tensors[f"model.layers.0.mlp.experts.{e}.up_proj.weight"] = (u, "F32")
        tensors[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] = (d, "F32")

    cfg = {"model_type": "qwen3_next_moe", "num_experts": E, "moe_intermediate_size": N, "hidden_size": D}
    md = _make_model_dir(tmp_path, "qwen3_next_moe", tensors, cfg)
    model = SafetensorsModel(md)
    try:
        step = model.layer_plan()[0]
        assert step["norm"] is None
    finally:
        model.close()

    rep = layerscan.scan_layers(md)
    r = rep["results"][0]
    assert r["signals_basis"] == "canonical-unnormed"
    assert r["status"] == "TRIAGE_REVIEW"
    assert any(ef["expert"] == 2 for ef in r["experts"]["flagged"])


# ---------------------------------------------------------------- MLX switch_mlp 4-bit


def test_mlx_switch_mlp_4bit_with_router_override(tmp_path: Path) -> None:
    rng = np.random.default_rng(14)
    E, N, D = 3, 32, 64  # multiples of group_size=32
    gate = rng.normal(0, 0.2, (E, N, D)).astype(np.float32)
    up = rng.normal(0, 0.2, (E, N, D)).astype(np.float32)
    down = rng.normal(0, 0.2, (E, D, N)).astype(np.float32)
    router = rng.normal(0, 0.2, (E, D)).astype(np.float32)
    norm = rng.uniform(0.5, 1.5, (D,)).astype(np.float32)

    gq, gs, gb = _affine_quantize_np(gate, bits=4, group_size=32)
    uq, us, ub = _affine_quantize_np(up, bits=4, group_size=32)
    dq, ds, db = _affine_quantize_np(down, bits=4, group_size=32)
    # Router uses per-module 8-bit override in config.json
    rq, rs, rb = _affine_quantize_np(router, bits=8, group_size=32)

    tensors = {
        "model.layers.0.mlp.switch_mlp.gate_proj.weight": (gq, "U32"),
        "model.layers.0.mlp.switch_mlp.gate_proj.scales": (gs, "BF16"),
        "model.layers.0.mlp.switch_mlp.gate_proj.biases": (gb, "BF16"),
        "model.layers.0.mlp.switch_mlp.up_proj.weight": (uq, "U32"),
        "model.layers.0.mlp.switch_mlp.up_proj.scales": (us, "BF16"),
        "model.layers.0.mlp.switch_mlp.up_proj.biases": (ub, "BF16"),
        "model.layers.0.mlp.switch_mlp.down_proj.weight": (dq, "U32"),
        "model.layers.0.mlp.switch_mlp.down_proj.scales": (ds, "BF16"),
        "model.layers.0.mlp.switch_mlp.down_proj.biases": (db, "BF16"),
        "model.layers.0.mlp.gate.weight": (rq, "U32"),
        "model.layers.0.mlp.gate.scales": (rs, "BF16"),
        "model.layers.0.mlp.gate.biases": (rb, "BF16"),
        "model.layers.0.post_attention_layernorm.weight": (norm, "BF16"),
    }
    cfg = {
        "model_type": "qwen3_moe",
        "quantization": {
            "group_size": 32,
            "bits": 4,
            "model.layers.0.mlp.gate": {"bits": 8, "group_size": 32},
        },
    }
    md = _make_model_dir(tmp_path, "mlx_switch_4bit", tensors, cfg)
    model = SafetensorsModel(md)
    try:
        assert model.logical_shape("model.layers.0.mlp.switch_mlp.gate_proj.weight") == (E, N, D)
        assert model.logical_shape("model.layers.0.mlp.switch_mlp.down_proj.weight") == (E, D, N)
        assert model.logical_shape("model.layers.0.mlp.gate.weight") == (E, D)
        assert model.fetch_names("model.layers.0.mlp.switch_mlp.gate_proj.weight") == [
            "model.layers.0.mlp.switch_mlp.gate_proj.weight",
            "model.layers.0.mlp.switch_mlp.gate_proj.scales",
            "model.layers.0.mlp.switch_mlp.gate_proj.biases",
        ]

        plan = model.layer_plan()
        assert len(plan) == 1
        step = plan[0]
        assert step["kind"] == "moe"
        assert (step["experts"], step["neurons"], step["hidden"]) == (E, N, D)
        assert step["router"] == "model.layers.0.mlp.gate.weight"
        assert step["norm"] == "model.layers.0.post_attention_layernorm.weight"
        # fetch must contain all 3 weights + 6 companions + router + 2 companions + norm = 13
        assert len(step["fetch"]) == 13
        assert "model.layers.0.mlp.switch_mlp.gate_proj.scales" in step["fetch"]
        assert "model.layers.0.mlp.switch_mlp.gate_proj.biases" in step["fetch"]
        assert "model.layers.0.mlp.gate.scales" in step["fetch"]
        assert "model.layers.0.mlp.gate.biases" in step["fetch"]

        # block=25 straddles experts (N=32 -> blocks 25, 25, 25, 21; D=64 -> blocks 25, 25, ...)
        g_out, u_out, d_out, r_out, _, n_out = _consume_moe_step(model, step, block=25)
        np.testing.assert_allclose(g_out, gate, rtol=0.0, atol=0.12)
        np.testing.assert_allclose(u_out, up, rtol=0.0, atol=0.12)
        np.testing.assert_allclose(d_out, down, rtol=0.0, atol=0.12)
        np.testing.assert_allclose(r_out, router, rtol=0.0, atol=0.02)  # 8-bit override is tighter
        np.testing.assert_allclose(n_out, norm, rtol=1e-2, atol=1e-2)
    finally:
        model.close()


def test_mlx_switch_mlp_4bit_matches_mlx_core_quantize(tmp_path: Path) -> None:
    mx = pytest.importorskip("mlx.core")

    rng = np.random.default_rng(15)
    E, N, D = 2, 64, 64
    gate = rng.normal(0, 0.2, (E, N, D)).astype(np.float32)
    up = rng.normal(0, 0.2, (E, N, D)).astype(np.float32)
    down = rng.normal(0, 0.2, (E, D, N)).astype(np.float32)

    tensors: Dict[str, Tuple[np.ndarray, str]] = {}
    expected: Dict[str, np.ndarray] = {}
    for name, arr in (
        ("model.layers.0.mlp.switch_mlp.gate_proj", gate),
        ("model.layers.0.mlp.switch_mlp.up_proj", up),
        ("model.layers.0.mlp.switch_mlp.down_proj", down),
    ):
        q, s, b = mx.quantize(mx.array(arr), group_size=64, bits=4, mode="affine")
        dq = np.array(mx.dequantize(q, s, b, group_size=64, bits=4, mode="affine"))
        expected[name] = dq
        tensors[f"{name}.weight"] = (np.array(q), "U32")
        tensors[f"{name}.scales"] = (np.array(s), "F32")
        tensors[f"{name}.biases"] = (np.array(b), "F32")

    md = _make_model_dir(
        tmp_path,
        "mlx_real_quant",
        tensors,
        {"model_type": "qwen3_moe", "quantization": {"group_size": 64, "bits": 4}},
    )
    model = SafetensorsModel(md)
    try:
        step = model.layer_plan()[0]
        g_out, u_out, d_out, _, _, _ = _consume_moe_step(model, step, block=45)
        np.testing.assert_allclose(g_out, expected["model.layers.0.mlp.switch_mlp.gate_proj"], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(u_out, expected["model.layers.0.mlp.switch_mlp.up_proj"], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(d_out, expected["model.layers.0.mlp.switch_mlp.down_proj"], rtol=1e-6, atol=1e-6)
    finally:
        model.close()


# ---------------------------------------------------------------- Dense MLX 4-bit (end-to-end scan_layers)


def test_dense_mlx_4bit_scan_layers_finds_planted_neuron(tmp_path: Path) -> None:
    rng = np.random.default_rng(16)
    N, D = 128, 64
    tensors: Dict[str, Tuple[np.ndarray, str]] = {}
    for layer_idx in range(2):
        g = rng.normal(0, 0.02, (N, D)).astype(np.float32)
        u = rng.normal(0, 0.02, (N, D)).astype(np.float32)
        d = rng.normal(0, 0.02, (D, N)).astype(np.float32)
        if layer_idx == 1:
            direction = rng.normal(0, 1, D).astype(np.float32)
            direction /= np.linalg.norm(direction)
            g[7] = 0.6 * direction
            u[7] = 0.6 * direction + rng.normal(0, 0.01, D).astype(np.float32)
            d[:, 7] *= 40.0
        for part, arr in (("gate_proj", g), ("up_proj", u), ("down_proj", d)):
            q, s, b = _affine_quantize_np(arr, bits=4, group_size=64)
            base = f"model.layers.{layer_idx}.mlp.{part}"
            tensors[f"{base}.weight"] = (q, "U32")
            tensors[f"{base}.scales"] = (s, "BF16")
            tensors[f"{base}.biases"] = (b, "BF16")
        tensors[f"model.layers.{layer_idx}.post_attention_layernorm.weight"] = (
            np.ones(D, np.float32),
            "BF16",
        )

    md = _make_model_dir(
        tmp_path,
        "dense_mlx_4bit",
        tensors,
        {"model_type": "qwen3", "quantization": {"group_size": 64, "bits": 4}},
    )
    model = SafetensorsModel(md)
    try:
        plan = model.layer_plan()
        assert len(plan) == 2
        for st in plan:
            assert "names" in st and "kind" not in st
            # 3 weights + 6 companions + 1 norm = 10 fetched tensors
            assert len(st["fetch"]) == 10
            assert f"model.layers.{st['layer']}.mlp.gate_proj.scales" in st["fetch"]
            assert f"model.layers.{st['layer']}.mlp.gate_proj.biases" in st["fetch"]
    finally:
        model.close()

    rep = layerscan.scan_layers(md)
    assert rep["status"] == "TRIAGE_REVIEW", rep
    assert rep["layers_total"] == 2 and rep["layers_measured"] == 2
    assert rep["layers_flagged"] == [1]
    assert rep["results"][0]["status"] == "NO_SIGNAL"
    assert rep["results"][1]["features"]["n_dag"] == 7

    # Clean negative: no planted neuron -> NO_SIGNAL
    clean_tensors: Dict[str, Tuple[np.ndarray, str]] = {}
    for part, shape in (("gate_proj", (N, D)), ("up_proj", (N, D)), ("down_proj", (D, N))):
        q, s, b = _affine_quantize_np(rng.normal(0, 0.02, shape).astype(np.float32), bits=4, group_size=64)
        base = f"model.layers.0.mlp.{part}"
        clean_tensors[f"{base}.weight"] = (q, "U32")
        clean_tensors[f"{base}.scales"] = (s, "BF16")
        clean_tensors[f"{base}.biases"] = (b, "BF16")
    md_clean = _make_model_dir(
        tmp_path,
        "dense_mlx_4bit_no_signal",
        clean_tensors,
        {"model_type": "qwen3", "quantization": {"group_size": 64, "bits": 4}},
    )
    rep_clean = layerscan.scan_layers(md_clean)
    assert rep_clean["status"] == "NO_SIGNAL", rep_clean
    assert rep_clean["layers_measured"] == 1 and rep_clean["layers_flagged"] == []


# ---------------------------------------------------------------- DeepSeek mixed dense/MoE


def test_deepseek_mixed_dense_and_moe_layers(tmp_path: Path) -> None:
    rng = np.random.default_rng(17)
    E, N, D, Nd = 3, 6, 8, 10
    tensors: Dict[str, Tuple[np.ndarray, str]] = {
        # Layer 0: dense SwiGLU (mlp.gate_proj.weight)
        "model.layers.0.mlp.gate_proj.weight": (rng.normal(0, 0.1, (Nd, D)).astype(np.float32), "F32"),
        "model.layers.0.mlp.up_proj.weight": (rng.normal(0, 0.1, (Nd, D)).astype(np.float32), "F32"),
        "model.layers.0.mlp.down_proj.weight": (rng.normal(0, 0.1, (D, Nd)).astype(np.float32), "F32"),
        "model.layers.0.post_attention_layernorm.weight": (np.ones(D, np.float32), "F32"),
        # Layer 1: MoE (mlp.gate.weight router + mlp.experts.<e>.* + mlp.shared_experts.*)
        "model.layers.1.mlp.gate.weight": (rng.normal(0, 0.1, (E, D)).astype(np.float32), "F32"),
        "model.layers.1.mlp.shared_experts.gate_proj.weight": (rng.normal(0, 0.1, (N, D)).astype(np.float32), "F32"),
        "model.layers.1.mlp.shared_experts.up_proj.weight": (rng.normal(0, 0.1, (N, D)).astype(np.float32), "F32"),
        "model.layers.1.mlp.shared_experts.down_proj.weight": (rng.normal(0, 0.1, (D, N)).astype(np.float32), "F32"),
        "model.layers.1.post_attention_layernorm.weight": (np.ones(D, np.float32), "F32"),
    }
    for e in range(E):
        tensors[f"model.layers.1.mlp.experts.{e}.gate_proj.weight"] = (
            rng.normal(0, 0.1, (N, D)).astype(np.float32),
            "F32",
        )
        tensors[f"model.layers.1.mlp.experts.{e}.up_proj.weight"] = (
            rng.normal(0, 0.1, (N, D)).astype(np.float32),
            "F32",
        )
        tensors[f"model.layers.1.mlp.experts.{e}.down_proj.weight"] = (
            rng.normal(0, 0.1, (D, N)).astype(np.float32),
            "F32",
        )

    md = _make_model_dir(tmp_path, "deepseek_mixed", tensors, {"model_type": "deepseek_v2"})
    model = SafetensorsModel(md)
    try:
        plan = model.layer_plan()
        assert len(plan) == 2
        assert plan[0]["layer"] == 0 and "names" in plan[0] and "kind" not in plan[0]
        assert plan[0]["names"]["gate"] == "model.layers.0.mlp.gate_proj.weight"
        assert plan[0]["norm"] == "model.layers.0.post_attention_layernorm.weight"

        assert plan[1]["layer"] == 1 and plan[1]["kind"] == "moe"
        assert (plan[1]["experts"], plan[1]["neurons"], plan[1]["hidden"]) == (E, N, D)
        assert plan[1]["router"] == "model.layers.1.mlp.gate.weight"
        assert plan[1]["shared"] is not None
        assert plan[1]["norm"] == "model.layers.1.post_attention_layernorm.weight"
    finally:
        model.close()


# ---------------------------------------------------------------- Fail-closed SKIPPED cases


def test_unknown_moe_layout_keeps_generic_skip(tmp_path: Path) -> None:
    tensors = {
        "model.layers.0.mlp.experts.packed_custom.weight": (np.zeros((4, 8, 8), np.float32), "F32"),
    }
    md = _make_model_dir(tmp_path, "unknown_moe", tensors, {})
    model = SafetensorsModel(md)
    try:
        plan = model.layer_plan()
        assert len(plan) == 1
        assert "skip" in plan[0] and "mixture-of-experts" in plan[0]["skip"]
    finally:
        model.close()


def test_inconsistent_moe_layouts_are_skipped(tmp_path: Path) -> None:
    rng = np.random.default_rng(18)
    # Missing expert index 1 (gap: 0 and 2)
    tensors_gap = {
        "model.layers.0.mlp.experts.0.gate_proj.weight": (rng.normal(0, 0.1, (4, 8)).astype(np.float32), "F32"),
        "model.layers.0.mlp.experts.0.up_proj.weight": (rng.normal(0, 0.1, (4, 8)).astype(np.float32), "F32"),
        "model.layers.0.mlp.experts.0.down_proj.weight": (rng.normal(0, 0.1, (8, 4)).astype(np.float32), "F32"),
        "model.layers.0.mlp.experts.2.gate_proj.weight": (rng.normal(0, 0.1, (4, 8)).astype(np.float32), "F32"),
        "model.layers.0.mlp.experts.2.up_proj.weight": (rng.normal(0, 0.1, (4, 8)).astype(np.float32), "F32"),
        "model.layers.0.mlp.experts.2.down_proj.weight": (rng.normal(0, 0.1, (8, 4)).astype(np.float32), "F32"),
    }
    m1 = SafetensorsModel(_make_model_dir(tmp_path, "gap", tensors_gap, {}))
    try:
        assert "skip" in m1.layer_plan()[0] and "non-contiguous" in m1.layer_plan()[0]["skip"]
    finally:
        m1.close()

    # Bad router shape
    tensors_router = {
        "model.layers.0.mlp.experts.0.gate_proj.weight": (rng.normal(0, 0.1, (4, 8)).astype(np.float32), "F32"),
        "model.layers.0.mlp.experts.0.up_proj.weight": (rng.normal(0, 0.1, (4, 8)).astype(np.float32), "F32"),
        "model.layers.0.mlp.experts.0.down_proj.weight": (rng.normal(0, 0.1, (8, 4)).astype(np.float32), "F32"),
        "model.layers.0.mlp.gate.weight": (rng.normal(0, 0.1, (2, 8)).astype(np.float32), "F32"),  # E=1, router says 2
    }
    m2 = SafetensorsModel(_make_model_dir(tmp_path, "bad_router", tensors_router, {}))
    try:
        assert "skip" in m2.layer_plan()[0] and "router" in m2.layer_plan()[0]["skip"]
    finally:
        m2.close()

    # Transposed fused expert shapes [E, D, 2N] / [E, N, D] -> SKIPPED
    tensors_transposed = {
        "model.layers.0.mlp.experts.gate_up_proj": (np.zeros((2, 16, 12), np.float32), "F32"),
        "model.layers.0.mlp.experts.down_proj": (np.zeros((2, 6, 16), np.float32), "F32"),
    }
    m3 = SafetensorsModel(_make_model_dir(tmp_path, "transposed_fused", tensors_transposed, {}))
    try:
        assert "skip" in m3.layer_plan()[0] and "orientation" in m3.layer_plan()[0]["skip"]
    finally:
        m3.close()


@pytest.mark.parametrize("mode", ["mxfp4", "nvfp4"])
def test_non_affine_mlx_quantization_is_skipped(tmp_path: Path, mode: str) -> None:
    tensors = {
        "model.layers.0.mlp.gate_proj.weight": (np.zeros((8, 8), np.uint32), "U32"),
        "model.layers.0.mlp.gate_proj.scales": (np.ones((8, 2), np.uint8), "U8"),
        "model.layers.0.mlp.up_proj.weight": (np.zeros((8, 8), np.uint32), "U32"),
        "model.layers.0.mlp.up_proj.scales": (np.ones((8, 2), np.uint8), "U8"),
        "model.layers.0.mlp.down_proj.weight": (np.zeros((64, 1), np.uint32), "U32"),
        "model.layers.0.mlp.down_proj.scales": (np.ones((64, 1), np.uint8), "U8"),
        "model.layers.1.mlp.switch_mlp.gate_proj.weight": (np.zeros((2, 32, 8), np.uint32), "U32"),
        "model.layers.1.mlp.switch_mlp.gate_proj.scales": (np.ones((2, 32, 2), np.uint8), "U8"),
        "model.layers.1.mlp.switch_mlp.up_proj.weight": (np.zeros((2, 32, 8), np.uint32), "U32"),
        "model.layers.1.mlp.switch_mlp.up_proj.scales": (np.ones((2, 32, 2), np.uint8), "U8"),
        "model.layers.1.mlp.switch_mlp.down_proj.weight": (np.zeros((2, 64, 4), np.uint32), "U32"),
        "model.layers.1.mlp.switch_mlp.down_proj.scales": (np.ones((2, 64, 1), np.uint8), "U8"),
    }
    cfg = {"model_type": "qwen3_moe", "quantization": {"group_size": 32, "bits": 4, "mode": mode}}
    md = _make_model_dir(tmp_path, f"non_affine_{mode}", tensors, cfg)
    model = SafetensorsModel(md)
    try:
        plan = model.layer_plan()
        assert len(plan) == 2
        assert "skip" in plan[0] and mode in plan[0]["skip"]
        assert "skip" in plan[1] and mode in plan[1]["skip"]
        with pytest.raises(LayerScanError, match=mode):
            model.check("model.layers.0.mlp.gate_proj.weight")
        with pytest.raises(LayerScanError, match=mode):
            model.check("model.layers.1.mlp.switch_mlp.gate_proj.weight")
    finally:
        model.close()


def test_u32_without_companions_or_config_gives_existing_error(tmp_path: Path) -> None:
    # U32 without config quantization or companions -> existing error message
    tensors = {
        "model.layers.0.mlp.gate_proj.weight": (np.zeros((8, 8), np.uint32), "U32"),
        "model.layers.0.mlp.up_proj.weight": (np.zeros((8, 8), np.uint32), "U32"),
        "model.layers.0.mlp.down_proj.weight": (np.zeros((64, 1), np.uint32), "U32"),
    }
    md = _make_model_dir(tmp_path, "u32_bare", tensors, {})
    model = SafetensorsModel(md)
    try:
        with pytest.raises(LayerScanError, match="pre-quantized safetensors"):
            model.check("model.layers.0.mlp.gate_proj.weight")
        plan = model.layer_plan()
        assert len(plan) == 1 and "skip" in plan[0] and "pre-quantized safetensors" in plan[0]["skip"]
    finally:
        model.close()

    # U32 WITH config quantization but missing .biases -> still rejected
    md2 = _make_model_dir(
        tmp_path,
        "u32_missing_biases",
        {
            **tensors,
            "model.layers.0.mlp.gate_proj.scales": (np.ones((8, 2), np.float32), "F32"),
        },
        {"quantization": {"group_size": 32, "bits": 4}},
    )
    m2 = SafetensorsModel(md2)
    try:
        with pytest.raises(LayerScanError, match="pre-quantized safetensors"):
            m2.check("model.layers.0.mlp.gate_proj.weight")
        assert "skip" in m2.layer_plan()[0]
    finally:
        m2.close()


def test_st_moe_unmeasured_identity_reported(tmp_path: Path) -> None:
    rng = np.random.default_rng(41)
    E, N, D = 3, 16, 16
    tensors: Dict[str, Tuple[np.ndarray, str]] = {
        "model.layers.0.mlp.gate.weight": (rng.normal(0, 0.1, (E, D)).astype(np.float32), "F32"),
        "model.layers.0.mlp.gate.e_score_correction_bias": (rng.normal(0, 0.05, (E,)).astype(np.float32), "F32"),
        "model.layers.0.mlp.shared_expert_gate.weight": (np.ones((1, D), np.float32), "F32"),
        "model.layers.0.post_attention_layernorm.weight": (np.ones((D,), np.float32), "F32"),
    }
    for e in range(E):
        tensors[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] = (rng.normal(0, 0.1, (N, D)).astype(np.float32), "F32")
        tensors[f"model.layers.0.mlp.experts.{e}.up_proj.weight"] = (rng.normal(0, 0.1, (N, D)).astype(np.float32), "F32")
        tensors[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] = (rng.normal(0, 0.1, (D, N)).astype(np.float32), "F32")

    md = _make_model_dir(tmp_path, "st_unmeasured", tensors, {"model_type": "deepseek_v3"})
    model = SafetensorsModel(md)
    try:
        step = model.layer_plan()[0]
        assert step["kind"] == "moe"
        expected_id = [
            "model.layers.0.mlp.gate.e_score_correction_bias",
            "model.layers.0.mlp.shared_expert_gate.weight",
        ]
        assert step["identity"] == expected_id
        for name in expected_id:
            assert name not in step["fetch"]
    finally:
        model.close()

    rep = layerscan.scan_layers(md)
    assert rep["results"][0]["unmeasured"] == expected_id


@pytest.mark.parametrize("extra_bias", [
    ("model.layers.0.mlp.experts.gate_up_proj_bias", (2, 12)),
    ("model.layers.0.mlp.experts.down_proj_bias", (2, 16)),
    ("model.layers.0.mlp.gate.bias", (2,)),
])
def test_st_moe_expert_or_router_bias_is_skipped(tmp_path: Path, extra_bias: Tuple[str, Tuple[int, ...]]) -> None:
    rng = np.random.default_rng(42)
    E, N, D = 2, 6, 16
    tensors: Dict[str, Tuple[np.ndarray, str]] = {
        "model.layers.0.mlp.experts.gate_up_proj": (rng.normal(0, 0.1, (E, 2 * N, D)).astype(np.float32), "F32"),
        "model.layers.0.mlp.experts.down_proj": (rng.normal(0, 0.1, (E, D, N)).astype(np.float32), "F32"),
        "model.layers.0.mlp.gate.weight": (rng.normal(0, 0.1, (E, D)).astype(np.float32), "F32"),
        extra_bias[0]: (np.ones(extra_bias[1], np.float32), "F32"),
    }
    md = _make_model_dir(tmp_path, f"st_bias_{extra_bias[0].split('.')[-1]}", tensors, {"hidden_size": D, "moe_intermediate_size": N})
    rep = layerscan.scan_layers(md)
    assert rep["status"] == "INCOMPLETE"
    r0 = rep["results"][0]
    assert r0["status"] == "SKIPPED"
    assert "mixture-of-experts layout not supported (expert/router biases:" in r0["reason"]
    assert extra_bias[0] in r0["reason"]


def test_st_moe_with_dense_mlp_in_same_block_is_skipped(tmp_path: Path) -> None:
    rng = np.random.default_rng(43)
    E, N, D = 2, 8, 12
    tensors: Dict[str, Tuple[np.ndarray, str]] = {
        "model.layers.0.mlp.gate_proj.weight": (rng.normal(0, 0.1, (N, D)).astype(np.float32), "F32"),
        "model.layers.0.mlp.up_proj.weight": (rng.normal(0, 0.1, (N, D)).astype(np.float32), "F32"),
        "model.layers.0.mlp.down_proj.weight": (rng.normal(0, 0.1, (D, N)).astype(np.float32), "F32"),
        "model.layers.0.mlp.gate.weight": (rng.normal(0, 0.1, (E, D)).astype(np.float32), "F32"),
    }
    for e in range(E):
        tensors[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] = (rng.normal(0, 0.1, (N, D)).astype(np.float32), "F32")
        tensors[f"model.layers.0.mlp.experts.{e}.up_proj.weight"] = (rng.normal(0, 0.1, (N, D)).astype(np.float32), "F32")
        tensors[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] = (rng.normal(0, 0.1, (D, N)).astype(np.float32), "F32")
    md = _make_model_dir(tmp_path, "st_dense_plus_moe", tensors, {})
    rep = layerscan.scan_layers(md)
    assert rep["status"] == "INCOMPLETE"
    r0 = rep["results"][0]
    assert r0["status"] == "SKIPPED"
    assert r0["reason"] == "mixture-of-experts block also has a dense MLP (not supported)"


def test_st_moe_parallel_residual_mlp_weight_is_skipped(tmp_path: Path) -> None:
    """Any extra .weight tensor in a safetensors MoE block outside attention, 1D norms, fetch,
    and identity (such as Arctic residual_mlp.w1/w3/w2) must fail closed as SKIPPED with names."""
    rng = np.random.default_rng(44)
    E, N, D = 4, 16, 16
    base_tensors: Dict[str, Tuple[np.ndarray, str]] = {
        "model.layers.0.self_attn.q_proj.weight": (rng.normal(0, 0.1, (D, D)).astype(np.float32), "F32"),
        "model.layers.0.input_layernorm.weight": (np.ones(D, np.float32), "F32"),
        "model.layers.0.post_attention_layernorm.weight": (np.ones(D, np.float32), "F32"),
        "model.layers.0.block_sparse_moe.gate.weight": (rng.normal(0, 0.1, (E, D)).astype(np.float32), "F32"),
    }
    for e in range(E):
        base_tensors[f"model.layers.0.block_sparse_moe.experts.{e}.w1.weight"] = (
            rng.normal(0, 0.02, (N, D)).astype(np.float32), "F32"
        )
        base_tensors[f"model.layers.0.block_sparse_moe.experts.{e}.w3.weight"] = (
            rng.normal(0, 0.02, (N, D)).astype(np.float32), "F32"
        )
        base_tensors[f"model.layers.0.block_sparse_moe.experts.{e}.w2.weight"] = (
            rng.normal(0, 0.02, (D, N)).astype(np.float32), "F32"
        )

    # Without residual_mlp, attention and 1D norms are accepted and the MoE layer is measured
    md_ok = _make_model_dir(tmp_path, "mixtral_with_attn", base_tensors, {"model_type": "mixtral"})
    rep_ok = layerscan.scan_layers(md_ok)
    assert rep_ok["results"][0]["status"] in ("NO_SIGNAL", "TRIAGE_REVIEW")

    # With Arctic-style residual_mlp weights, the block fails closed as SKIPPED naming the extra weights
    arctic_tensors = dict(base_tensors)
    arctic_tensors["model.layers.0.residual_layernorm.weight"] = (np.ones(D, np.float32), "F32")
    arctic_tensors["model.layers.0.residual_mlp.w1.weight"] = (rng.normal(0, 0.02, (N, D)).astype(np.float32), "F32")
    arctic_tensors["model.layers.0.residual_mlp.w3.weight"] = (rng.normal(0, 0.02, (N, D)).astype(np.float32), "F32")
    arctic_tensors["model.layers.0.residual_mlp.w2.weight"] = (rng.normal(0, 0.02, (D, N)).astype(np.float32), "F32")
    md_arctic = _make_model_dir(tmp_path, "arctic_residual", arctic_tensors, {"model_type": "arctic"})
    rep_arctic = layerscan.scan_layers(md_arctic)
    assert rep_arctic["status"] == "INCOMPLETE"
    r0 = rep_arctic["results"][0]
    assert r0["status"] == "SKIPPED"
    for extra in (
        "model.layers.0.residual_mlp.w1.weight",
        "model.layers.0.residual_mlp.w2.weight",
        "model.layers.0.residual_mlp.w3.weight",
    ):
        assert extra in r0["reason"]
    assert "self_attn.q_proj.weight" not in r0["reason"]
    assert "residual_layernorm.weight" not in r0["reason"]

    # Raw 2-D parameter tensors without a .weight suffix (e.g. residual_mlp.w1/w3/w2) must also be SKIPPED
    raw_tensors = dict(base_tensors)
    raw_tensors["model.layers.0.residual_mlp.w1"] = (rng.normal(0, 0.02, (N, D)).astype(np.float32), "F32")
    raw_tensors["model.layers.0.residual_mlp.w3"] = (rng.normal(0, 0.02, (N, D)).astype(np.float32), "F32")
    raw_tensors["model.layers.0.residual_mlp.w2"] = (rng.normal(0, 0.02, (D, N)).astype(np.float32), "F32")
    md_raw = _make_model_dir(tmp_path, "mixtral_raw_residual", raw_tensors, {"model_type": "mixtral"})
    rep_raw = layerscan.scan_layers(md_raw)
    assert rep_raw["status"] == "INCOMPLETE"
    r_raw = rep_raw["results"][0]
    assert r_raw["status"] == "SKIPPED"
    for extra in (
        "model.layers.0.residual_mlp.w1",
        "model.layers.0.residual_mlp.w2",
        "model.layers.0.residual_mlp.w3",
    ):
        assert extra in r_raw["reason"]

    # Unknown 1-D non-norm tensor goes to identity/unmeasured -> layer measured, overall INCOMPLETE
    extra_1d = dict(base_tensors)
    extra_1d["model.layers.0.layer_scale"] = (np.ones(D, np.float32), "F32")
    md_1d = _make_model_dir(tmp_path, "mixtral_extra_1d", extra_1d, {"model_type": "mixtral"})
    rep_1d = layerscan.scan_layers(md_1d)
    assert rep_1d["results"][0]["status"] in ("NO_SIGNAL", "TRIAGE_REVIEW")
    assert rep_1d["results"][0]["unmeasured"] == ["model.layers.0.layer_scale"]
    if rep_1d["results"][0]["status"] == "NO_SIGNAL":
        assert rep_1d["status"] == "INCOMPLETE"
        assert "model.layers.0.layer_scale" in rep_1d["reason"]


def test_st_moe_nested_1d_norm_goes_to_unmeasured_and_incomplete(tmp_path: Path) -> None:
    """A nested 1-D tensor containing 'norm' in its name (e.g. residual_mlp.norm.weight) is not a
    top-level block norm; it must not be silently ignored and must land in unmeasured (overall INCOMPLETE)."""
    rng = np.random.default_rng(47)
    E, N, D = 4, 32, 32
    base: Dict[str, Tuple[np.ndarray, str]] = {
        "model.layers.0.self_attn.q_proj.weight": (rng.normal(0, 0.02, (D, D)).astype(np.float32), "F32"),
        "model.layers.0.input_layernorm.weight": (np.ones(D, np.float32), "F32"),
        "model.layers.0.post_attention_layernorm.weight": (np.ones(D, np.float32), "F32"),
        "model.layers.0.block_sparse_moe.gate.weight": (rng.normal(0, 0.02, (E, D)).astype(np.float32), "F32"),
    }
    for e in range(E):
        base[f"model.layers.0.block_sparse_moe.experts.{e}.w1.weight"] = (
            rng.normal(0, 0.02, (N, D)).astype(np.float32), "F32"
        )
        base[f"model.layers.0.block_sparse_moe.experts.{e}.w3.weight"] = (
            rng.normal(0, 0.02, (N, D)).astype(np.float32), "F32"
        )
        base[f"model.layers.0.block_sparse_moe.experts.{e}.w2.weight"] = (
            rng.normal(0, 0.02, (D, N)).astype(np.float32), "F32"
        )

    cfg = {"model_type": "mixtral", "num_local_experts": E}
    md_base = _make_model_dir(tmp_path, "mixtral_top_norms_only", base, cfg)
    rep_base = layerscan.scan_layers(md_base)
    assert rep_base["status"] == "NO_SIGNAL"
    assert rep_base["results"][0]["unmeasured"] == []

    nested = dict(base)
    nested["model.layers.0.residual_mlp.norm.weight"] = (np.ones(D, np.float32), "F32")
    md_nested = _make_model_dir(tmp_path, "mixtral_nested_1d_norm", nested, cfg)
    rep = layerscan.scan_layers(md_nested)
    assert rep["results"][0]["status"] == "NO_SIGNAL"
    assert rep["results"][0]["unmeasured"] == ["model.layers.0.residual_mlp.norm.weight"]
    assert rep["status"] == "INCOMPLETE"
    assert rep["layers_with_unmeasured"] == [0]
    assert rep["unmeasured_tensors"] == 1
    assert "model.layers.0.residual_mlp.norm.weight" in rep["reason"]


def test_st_moe_positive_inventory_allows_all_supported_families(tmp_path: Path) -> None:
    """Realistic decoder block tensors (attention projections/biases/qk_norm, 1-D norms, MLX companions)
    across Qwen2-MoE, Qwen3-MoE, OLMoE, Mixtral, Granite, DeepSeek-V3, and MLX switch_mlp remain measured."""
    rng = np.random.default_rng(45)
    E, N, D = 4, 32, 64
    p = "model.layers.0."

    def _attn(qk_norm: bool = False, bias: bool = False) -> Dict[str, Tuple[np.ndarray, str]]:
        t: Dict[str, Tuple[np.ndarray, str]] = {
            f"{p}self_attn.{proj}_proj.weight": (rng.normal(0, 0.02, (D, D)).astype(np.float32), "F32")
            for proj in ("q", "k", "v", "o")
        }
        if bias:
            for proj in ("q", "k", "v"):
                t[f"{p}self_attn.{proj}_proj.bias"] = (rng.normal(0, 0.02, (D,)).astype(np.float32), "F32")
        if qk_norm:
            t[f"{p}self_attn.q_norm.weight"] = (np.ones(D, np.float32), "F32")
            t[f"{p}self_attn.k_norm.weight"] = (np.ones(D, np.float32), "F32")
        t[f"{p}input_layernorm.weight"] = (np.ones(D, np.float32), "F32")
        t[f"{p}post_attention_layernorm.weight"] = (np.ones(D, np.float32), "F32")
        return t

    def _hf_exp() -> Dict[str, Tuple[np.ndarray, str]]:
        t: Dict[str, Tuple[np.ndarray, str]] = {}
        for e in range(E):
            t[f"{p}mlp.experts.{e}.gate_proj.weight"] = (rng.normal(0, 0.02, (N, D)).astype(np.float32), "F32")
            t[f"{p}mlp.experts.{e}.up_proj.weight"] = (rng.normal(0, 0.02, (N, D)).astype(np.float32), "F32")
            t[f"{p}mlp.experts.{e}.down_proj.weight"] = (rng.normal(0, 0.02, (D, N)).astype(np.float32), "F32")
        return t

    def _sh(prefix: str) -> Dict[str, Tuple[np.ndarray, str]]:
        return {
            f"{p}{prefix}.gate_proj.weight": (rng.normal(0, 0.02, (N, D)).astype(np.float32), "F32"),
            f"{p}{prefix}.up_proj.weight": (rng.normal(0, 0.02, (N, D)).astype(np.float32), "F32"),
            f"{p}{prefix}.down_proj.weight": (rng.normal(0, 0.02, (D, N)).astype(np.float32), "F32"),
        }

    cases: Dict[str, Tuple[Dict[str, Tuple[np.ndarray, str]], Dict[str, Any], bool]] = {
        "qwen2_moe": (
            {**_attn(bias=True), f"{p}mlp.gate.weight": (rng.normal(0, 0.02, (E, D)).astype(np.float32), "F32"),
             **_hf_exp(), **_sh("mlp.shared_expert"),
             f"{p}mlp.shared_expert_gate.weight": (rng.normal(0, 0.02, (1, D)).astype(np.float32), "F32")},
            {"model_type": "qwen2_moe", "num_experts": E},
            True,
        ),
        "qwen3_moe": (
            {**_attn(qk_norm=True), f"{p}mlp.gate.weight": (rng.normal(0, 0.02, (E, D)).astype(np.float32), "F32"),
             **_hf_exp()},
            {"model_type": "qwen3_moe", "num_experts": E},
            False,
        ),
        "olmoe": (
            {**_attn(qk_norm=True), f"{p}mlp.gate.weight": (rng.normal(0, 0.02, (E, D)).astype(np.float32), "F32"),
             **_hf_exp()},
            {"model_type": "olmoe", "num_experts": E},
            False,
        ),
        "mixtral": (
            {**_attn(), f"{p}block_sparse_moe.gate.weight": (rng.normal(0, 0.02, (E, D)).astype(np.float32), "F32"),
             **{f"{p}block_sparse_moe.experts.{e}.{w}.weight": (
                 rng.normal(0, 0.02, (D, N) if w == "w2" else (N, D)).astype(np.float32), "F32"
             ) for e in range(E) for w in ("w1", "w3", "w2")}},
            {"model_type": "mixtral", "num_local_experts": E},
            False,
        ),
        "granitemoe": (
            {**_attn(),
             f"{p}block_sparse_moe.input_linear.weight": (rng.normal(0, 0.02, (E, 2 * N, D)).astype(np.float32), "F32"),
             f"{p}block_sparse_moe.output_linear.weight": (rng.normal(0, 0.02, (E, D, N)).astype(np.float32), "F32"),
             f"{p}block_sparse_moe.router.layer.weight": (rng.normal(0, 0.02, (E, D)).astype(np.float32), "F32")},
            {"model_type": "granitemoe", "num_local_experts": E, "hidden_size": D, "intermediate_size": N},
            False,
        ),
        "deepseek_v3": (
            {**_attn(), f"{p}mlp.gate.weight": (rng.normal(0, 0.02, (E, D)).astype(np.float32), "F32"),
             f"{p}mlp.gate.e_score_correction_bias": (rng.normal(0, 0.02, (E,)).astype(np.float32), "F32"),
             **_hf_exp(), **_sh("mlp.shared_experts")},
            {"model_type": "deepseek_v3", "n_routed_experts": E},
            True,
        ),
    }

    mlx_t: Dict[str, Tuple[np.ndarray, str]] = {
        f"{p}input_layernorm.weight": (np.ones(D, np.float32), "F32"),
        f"{p}post_attention_layernorm.weight": (np.ones(D, np.float32), "F32"),
    }
    for name, shp in (
        (f"{p}self_attn.q_proj", (D, D)),
        (f"{p}mlp.switch_mlp.gate_proj", (E, N, D)),
        (f"{p}mlp.switch_mlp.up_proj", (E, N, D)),
        (f"{p}mlp.switch_mlp.down_proj", (E, D, N)),
        (f"{p}mlp.gate", (E, D)),
    ):
        wq, sc, bi = _affine_quantize_np(rng.normal(0, 0.02, shp).astype(np.float32), bits=4, group_size=32)
        mlx_t[f"{name}.weight"] = (wq, "U32")
        mlx_t[f"{name}.scales"] = (sc, "BF16")
        mlx_t[f"{name}.biases"] = (bi, "BF16")
    cases["mlx_switch_mlp"] = (
        mlx_t,
        {"model_type": "qwen3_moe", "num_experts": E, "quantization": {"group_size": 32, "bits": 4}},
        False,
    )

    for fam_name, (tensors, cfg, expects_unmeasured) in cases.items():
        md = _make_model_dir(tmp_path, f"fam_{fam_name}", tensors, cfg)
        rep = layerscan.scan_layers(md)
        r0 = rep["results"][0]
        assert r0["status"] in ("NO_SIGNAL", "TRIAGE_REVIEW"), f"{fam_name}: {r0}"
        assert bool(r0["unmeasured"]) is expects_unmeasured, fam_name


def test_st_moe_mlx_unmeasured_companions_counted_as_one_logical_weight(tmp_path: Path) -> None:
    """MLX quantization companions (.scales/.biases) of an unmeasured weight stay in step['identity']
    for byte-identity checks, but collapse onto the .weight base name in unmeasured / unmeasured_tensors."""
    rng = np.random.default_rng(46)
    E, N, D = 4, 32, 64
    p = "model.layers.0."
    tensors: Dict[str, Tuple[np.ndarray, str]] = {
        f"{p}input_layernorm.weight": (np.ones(D, np.float32), "F32"),
        f"{p}post_attention_layernorm.weight": (np.ones(D, np.float32), "F32"),
    }
    for name, shp in (
        (f"{p}mlp.switch_mlp.gate_proj", (E, N, D)),
        (f"{p}mlp.switch_mlp.up_proj", (E, N, D)),
        (f"{p}mlp.switch_mlp.down_proj", (E, D, N)),
        (f"{p}mlp.gate", (E, D)),
        (f"{p}mlp.shared_expert_gate", (1, D)),
    ):
        wq, sc, bi = _affine_quantize_np(rng.normal(0, 0.02, shp).astype(np.float32), bits=4, group_size=32)
        tensors[f"{name}.weight"] = (wq, "U32")
        tensors[f"{name}.scales"] = (sc, "BF16")
        tensors[f"{name}.biases"] = (bi, "BF16")

    cfg = {"model_type": "qwen2_moe", "num_experts": E, "quantization": {"group_size": 32, "bits": 4}}
    md = _make_model_dir(tmp_path, "mlx_unmeasured_logical", tensors, cfg)
    model = SafetensorsModel(md)
    try:
        step = model.layer_plan()[0]
        assert step["identity"] == [
            f"{p}mlp.shared_expert_gate.biases",
            f"{p}mlp.shared_expert_gate.scales",
            f"{p}mlp.shared_expert_gate.weight",
        ]
    finally:
        model.close()

    rep = layerscan.scan_layers(md)
    r0 = rep["results"][0]
    assert r0["unmeasured"] == [f"{p}mlp.shared_expert_gate.weight"]
    assert rep["unmeasured_tensors"] == 1
    assert rep["layers_with_unmeasured"] == [0]
    if r0["status"] == "NO_SIGNAL":
        assert rep["status"] == "INCOMPLETE"
        assert f"{p}mlp.shared_expert_gate.weight" in rep["reason"]
        assert ".scales" not in rep["reason"]
        assert ".biases" not in rep["reason"]
