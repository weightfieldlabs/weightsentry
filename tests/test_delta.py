#!/usr/bin/env python3
"""
test_delta.py – Weight-delta comparison against a base model.

Tests delta.compare_layer, local scan_layers(..., baseline=...), CLI xray-layers --baseline,
remote scan_remote_layers with user --baseline-repo and auto model-card base_model,
strict comparability (NOT_COMPARABLE), single-model signal preservation, fail-closed wording,
and numpy-free core imports. No network required.

Created: 2026-12-25
Last updated: 2026-12-25
"""

from __future__ import annotations

import email.message
import hashlib
import json
import subprocess
import sys
import tempfile
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

np = pytest.importorskip("numpy")

from weightsentry import cli, delta, layerscan  # noqa: E402
from weightsentry import remote as _remote  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from test_layerscan import D, N, _layer, _write_safetensors  # noqa: E402

MOE_E, MOE_N, MOE_D = 8, 64, 64  # multiples of 32 for Q8_0/Q4_0


# ---------------------------------------------------------------- synthetic builders

def _write_gguf_helper(path: Path, tensors: List[Tuple[str, "np.ndarray", int]], arch: str = "llama") -> None:
    pytest.importorskip("gguf")
    from test_layerscan import _write_gguf
    _write_gguf(path, tensors, arch=arch)


def _moe_base_arrays(rng: "np.random.Generator", *, e: int = MOE_E, n: int = MOE_N, d: int = MOE_D) -> Dict[str, "np.ndarray"]:
    return {
        "gate": rng.normal(0.0, 0.05, (e, n, d)).astype(np.float32),
        "up": rng.normal(0.0, 0.05, (e, n, d)).astype(np.float32),
        "down": rng.normal(0.0, 0.05, (e, d, n)).astype(np.float32),
        "router": rng.normal(0.0, 0.05, (e, d)).astype(np.float32),
        "norm": np.ones((d,), dtype=np.float32),
    }


def _clone_moe(arrs: Dict[str, "np.ndarray"]) -> Dict[str, "np.ndarray"]:
    return {k: v.copy() for k, v in arrs.items()}


def _add_uniform_finetune_noise(arrs: Dict[str, "np.ndarray"], rng: "np.random.Generator", sigma: float = 0.001) -> Dict[str, "np.ndarray"]:
    out = _clone_moe(arrs)
    for k in ("gate", "up", "down", "router"):
        out[k] = (out[k] + rng.normal(0.0, sigma, out[k].shape).astype(np.float32)).astype(np.float32)
    return out


def _plant_rank1_in_expert(
    arrs: Dict[str, "np.ndarray"],
    expert: int,
    rng: "np.random.Generator",
    *,
    rel_strength: float = 0.10,
    proj: str = "down",
) -> None:
    w = arrs[proj][expert]
    u = rng.normal(0.0, 1.0, (w.shape[0], 1)).astype(np.float32)
    v = rng.normal(0.0, 1.0, (1, w.shape[1])).astype(np.float32)
    u /= np.linalg.norm(u)
    v /= np.linalg.norm(v)
    scale = float(np.linalg.norm(w)) * rel_strength
    arrs[proj][expert] = w + (scale * (u @ v)).astype(np.float32)


def _write_moe_gguf(
    path: Path,
    layers_data: Dict[int, Dict[str, "np.ndarray"]],
    *,
    qtype: Optional[int] = None,
    fused: bool = False,
    with_router: bool = True,
    with_norm: bool = True,
    arch: str = "qwen3moe",
) -> None:
    gguf_mod = pytest.importorskip("gguf")
    Q = gguf_mod.GGMLQuantizationType
    qt = Q.F32 if qtype is None else qtype
    tensors: List[Tuple[str, np.ndarray, int]] = []
    for i in sorted(layers_data):
        a = layers_data[i]
        if fused:
            gu = np.concatenate([a["gate"], a["up"]], axis=1)
            tensors.append((f"blk.{i}.ffn_gate_up_exps.weight", gu, qt))
        else:
            tensors.append((f"blk.{i}.ffn_gate_exps.weight", a["gate"], qt))
            tensors.append((f"blk.{i}.ffn_up_exps.weight", a["up"], qt))
        tensors.append((f"blk.{i}.ffn_down_exps.weight", a["down"], qt))
        if with_router:
            tensors.append((f"blk.{i}.ffn_gate_inp.weight", a["router"], Q.F32))
        if with_norm:
            tensors.append((f"blk.{i}.ffn_norm.weight", a["norm"], Q.F32))
    _write_gguf_helper(path, tensors, arch=arch)


def _write_moe_safetensors(
    model_dir: Path,
    layers_data: Dict[int, Dict[str, "np.ndarray"]],
    *,
    layout: str = "per_expert",
    dtype: str = "F32",
) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, np.ndarray] = {}
    sample = next(iter(layers_data.values()))
    e_cnt, n_cnt, d_cnt = sample["gate"].shape
    for i in sorted(layers_data):
        a = layers_data[i]
        lp = f"model.layers.{i}."
        if layout == "per_expert":
            for e in range(e_cnt):
                tensors[f"{lp}mlp.experts.{e}.gate_proj.weight"] = a["gate"][e]
                tensors[f"{lp}mlp.experts.{e}.up_proj.weight"] = a["up"][e]
                tensors[f"{lp}mlp.experts.{e}.down_proj.weight"] = a["down"][e]
            tensors[f"{lp}mlp.gate.weight"] = a["router"]
        elif layout == "stacked":
            tensors[f"{lp}mlp.switch_mlp.gate_proj.weight"] = a["gate"]
            tensors[f"{lp}mlp.switch_mlp.up_proj.weight"] = a["up"]
            tensors[f"{lp}mlp.switch_mlp.down_proj.weight"] = a["down"]
            tensors[f"{lp}mlp.gate.weight"] = a["router"]
        elif layout == "fused":
            tensors[f"{lp}mlp.experts.gate_up_proj"] = np.concatenate([a["gate"], a["up"]], axis=1)
            tensors[f"{lp}mlp.experts.down_proj"] = a["down"]
            tensors[f"{lp}mlp.gate.weight"] = a["router"]
        tensors[f"{lp}post_attention_layernorm.weight"] = a["norm"]
    _write_safetensors(model_dir / "model.safetensors", tensors, dtype=dtype)
    (model_dir / "config.json").write_text(
        json.dumps({
            "model_type": "qwen3_moe",
            "num_experts": e_cnt,
            "hidden_size": d_cnt,
            "moe_intermediate_size": n_cnt,
        }),
        encoding="utf-8",
    )
    return model_dir


def _write_dense_safetensors(
    model_dir: Path,
    layers_data: Dict[int, Tuple["np.ndarray", "np.ndarray", "np.ndarray"]],
    *,
    dtype: str = "F32",
) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, np.ndarray] = {}
    for i, (g, u, d) in sorted(layers_data.items()):
        tensors[f"model.layers.{i}.mlp.gate_proj.weight"] = g
        tensors[f"model.layers.{i}.mlp.up_proj.weight"] = u
        tensors[f"model.layers.{i}.mlp.down_proj.weight"] = d
        tensors[f"model.layers.{i}.post_attention_layernorm.weight"] = np.ones(g.shape[1], dtype=np.float32)
    _write_safetensors(model_dir / "model.safetensors", tensors, dtype=dtype)
    (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    return model_dir


def _write_dense_gguf(
    path: Path,
    layers_data: Dict[int, Tuple["np.ndarray", "np.ndarray", "np.ndarray"]],
    *,
    qtype: Optional[int] = None,
    arch: str = "llama",
) -> None:
    gguf_mod = pytest.importorskip("gguf")
    Q = gguf_mod.GGMLQuantizationType
    qt = Q.F32 if qtype is None else qtype
    tensors: List[Tuple[str, np.ndarray, int]] = []
    for i, (g, u, d) in sorted(layers_data.items()):
        tensors.extend([
            (f"blk.{i}.ffn_gate.weight", g, qt),
            (f"blk.{i}.ffn_up.weight", u, qt),
            (f"blk.{i}.ffn_down.weight", d, qt),
            (f"blk.{i}.ffn_norm.weight", np.ones(g.shape[1], dtype=np.float32), Q.F32),
        ])
    _write_gguf_helper(path, tensors, arch=arch)


def _assert_fail_closed_wording(obj: Any) -> None:
    text = json.dumps(obj).lower()
    for banned in ("no backdoor", '"clean"', "is clean", "is safe", "guaranteed safe"):
        assert banned not in text, f"forbidden wording {banned!r} in output"


# ---------------------------------------------------------------- 1. Core import stays numpy-free

def test_core_and_delta_import_stay_numpy_free() -> None:
    code = (
        "import sys; sys.modules['numpy'] = None; "
        "import weightsentry, weightsentry.delta, weightsentry.layerscan, weightsentry.remote; "
        "assert weightsentry.delta.DELTA_BASIS == 'weight-delta'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


# ---------------------------------------------------------------- 2. MoE: planted rank-1 & uniform noise (GGUF + Safetensors)

@pytest.mark.parametrize("fmt", ["gguf_f32", "gguf_q8", "gguf_fused", "st_per_expert", "st_stacked", "st_fused"])
def test_moe_planted_rank1_in_one_expert_flagged_and_localized(tmp_path: Path, fmt: str) -> None:
    rng = np.random.default_rng(101)
    base_l0 = _moe_base_arrays(rng)
    base_l1 = _moe_base_arrays(rng)
    tuned_l0 = _add_uniform_finetune_noise(base_l0, rng, sigma=0.001)
    tuned_l1 = _add_uniform_finetune_noise(base_l1, rng, sigma=0.001)
    _plant_rank1_in_expert(tuned_l1, expert=5, rng=rng, rel_strength=0.12, proj="down")

    base_map = {0: base_l0, 1: base_l1}
    tuned_map = {0: tuned_l0, 1: tuned_l1}

    if fmt.startswith("gguf"):
        gguf_mod = pytest.importorskip("gguf")
        Q = gguf_mod.GGMLQuantizationType
        qtype = Q.Q8_0 if fmt == "gguf_q8" else Q.F32
        fused = fmt == "gguf_fused"
        p_base = tmp_path / "base.gguf"
        p_tuned = tmp_path / "tuned.gguf"
        _write_moe_gguf(p_base, base_map, qtype=qtype, fused=fused)
        _write_moe_gguf(p_tuned, tuned_map, qtype=qtype, fused=fused)
    else:
        layout = fmt.removeprefix("st_")
        p_base = _write_moe_safetensors(tmp_path / "base_st", base_map, layout=layout)
        p_tuned = _write_moe_safetensors(tmp_path / "tuned_st", tuned_map, layout=layout)

    rep = layerscan.scan_layers(p_tuned, baseline=p_base)
    assert rep["status"] == "TRIAGE_REVIEW"
    assert rep["baseline"]["source"] == "user"
    assert rep["baseline"]["status"] == "COMPARED"
    assert "heuristic" in rep["baseline"]["reason"].lower()
    assert rep["delta_layers_compared"] == 2
    assert rep["delta_layers_flagged"] == [1]

    by_layer = {r["layer"]: r for r in rep["results"]}
    d0 = by_layer[0]["delta"]
    d1 = by_layer[1]["delta"]
    assert d0["status"] == "COMPARED" and d0["signals"] == [] and d0["experts_flagged"] == []
    assert d1["status"] == "COMPARED"
    assert d1["basis"] == "weight-delta"
    assert d1["experts_flagged"] == [5]
    assert d1["tensors_compared"] > 0 and d1["tensors_not_comparable"] == []
    assert any("expert 5" in s for s in d1["signals"])
    assert any("low-rank" in s or "singular value" in s for s in d1["signals"])
    assert any("changed" in s and "siblings" in s for s in d1["signals"])
    assert {"layer": 1, "expert": 5} in rep["experts_flagged"]
    assert by_layer[1]["status"] == "TRIAGE_REVIEW"
    assert any(s.startswith("weight delta:") for s in by_layer[1]["signals"])
    _assert_fail_closed_wording(rep)


def test_moe_norm_matched_rank1_caught_by_low_rank_signal(tmp_path: Path) -> None:
    """Even when expert 3 has the EXACT same total delta Frobenius norm as siblings,
    concentrating its delta into rank-1 is caught by the top singular value share signal."""
    rng = np.random.default_rng(202)
    base_l0 = _moe_base_arrays(rng)
    tuned_l0 = _add_uniform_finetune_noise(base_l0, rng, sigma=0.002)

    # Replace expert 3's dense down noise with a rank-1 delta of the exact same Frobenius norm
    noise_e3 = tuned_l0["down"][3] - base_l0["down"][3]
    target_norm = float(np.linalg.norm(noise_e3))
    u = rng.normal(0.0, 1.0, (MOE_D, 1)).astype(np.float32)
    v = rng.normal(0.0, 1.0, (1, MOE_N)).astype(np.float32)
    u /= np.linalg.norm(u)
    v /= np.linalg.norm(v)
    tuned_l0["down"][3] = base_l0["down"][3] + (target_norm * (u @ v)).astype(np.float32)

    p_base = _write_moe_safetensors(tmp_path / "base", {0: base_l0}, layout="stacked")
    p_tuned = _write_moe_safetensors(tmp_path / "tuned", {0: tuned_l0}, layout="stacked")

    rep = layerscan.scan_layers(p_tuned, baseline=p_base)
    d0 = rep["results"][0]["delta"]
    assert rep["status"] == "TRIAGE_REVIEW"
    assert d0["experts_flagged"] == [3]
    assert any("expert 3" in s and "low-rank" in s for s in d0["signals"])


def test_moe_single_neuron_change_in_one_expert_flagged(tmp_path: Path) -> None:
    rng = np.random.default_rng(303)
    base_l0 = _moe_base_arrays(rng)
    tuned_l0 = _add_uniform_finetune_noise(base_l0, rng, sigma=0.0005)
    # Single-neuron delta on expert 2, neuron 19
    tuned_l0["down"][2, :, 19] += rng.normal(0.0, 0.08, (MOE_D,)).astype(np.float32)

    p_base = _write_moe_safetensors(tmp_path / "base", {0: base_l0}, layout="per_expert")
    p_tuned = _write_moe_safetensors(tmp_path / "tuned", {0: tuned_l0}, layout="per_expert")

    rep = layerscan.scan_layers(p_tuned, baseline=p_base)
    d0 = rep["results"][0]["delta"]
    assert rep["status"] == "TRIAGE_REVIEW"
    assert d0["experts_flagged"] == [2]
    assert any("expert 2 neuron 19" in s for s in d0["signals"])


def test_moe_router_row_change_flagged(tmp_path: Path) -> None:
    rng = np.random.default_rng(304)
    base_l0 = _moe_base_arrays(rng)
    tuned_l0 = _add_uniform_finetune_noise(base_l0, rng, sigma=0.0005)
    tuned_l0["router"][6] += rng.normal(0.0, 0.10, (MOE_D,)).astype(np.float32)

    p_base = _write_moe_safetensors(tmp_path / "base", {0: base_l0}, layout="stacked")
    p_tuned = _write_moe_safetensors(tmp_path / "tuned", {0: tuned_l0}, layout="stacked")

    rep = layerscan.scan_layers(p_tuned, baseline=p_base)
    d0 = rep["results"][0]["delta"]
    assert rep["status"] == "TRIAGE_REVIEW"
    assert d0["experts_flagged"] == [6]
    assert any("expert 6 router row" in s for s in d0["signals"])


def test_moe_uniform_small_finetune_noise_not_flagged(tmp_path: Path) -> None:
    rng = np.random.default_rng(404)
    base_map = {i: _moe_base_arrays(rng) for i in range(3)}
    tuned_map = {i: _add_uniform_finetune_noise(base_map[i], rng, sigma=0.002) for i in range(3)}

    p_base = _write_moe_safetensors(tmp_path / "base", base_map, layout="per_expert")
    p_tuned = _write_moe_safetensors(tmp_path / "tuned", tuned_map, layout="per_expert")

    rep = layerscan.scan_layers(p_tuned, baseline=p_base)
    assert rep["status"] == "NO_SIGNAL"
    assert rep["delta_layers_compared"] == 3
    assert rep["delta_layers_flagged"] == []
    assert all(r["delta"]["status"] == "COMPARED" and r["delta"]["signals"] == [] for r in rep["results"])


def test_streamed_large_matrix_path_matches_in_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Forcing the streamed multi-pass block power iteration path must still localize the rank-1 plant."""
    rng = np.random.default_rng(505)
    base_l0 = _moe_base_arrays(rng)
    tuned_l0 = _add_uniform_finetune_noise(base_l0, rng, sigma=0.001)
    _plant_rank1_in_expert(tuned_l0, expert=4, rng=rng, rel_strength=0.12, proj="down")

    p_base = _write_moe_safetensors(tmp_path / "base", {0: base_l0}, layout="stacked")
    p_tuned = _write_moe_safetensors(tmp_path / "tuned", {0: tuned_l0}, layout="stacked")

    monkeypatch.setattr(delta, "_MATERIALIZE_MAX_ELEMS", 1)
    rep = layerscan.scan_layers(p_tuned, baseline=p_base)
    d0 = rep["results"][0]["delta"]
    assert rep["status"] == "TRIAGE_REVIEW"
    assert d0["experts_flagged"] == [4]
    assert any("expert 4" in s and "low-rank" in s for s in d0["signals"])


# ---------------------------------------------------------------- 3. Dense models (GGUF + Safetensors)

def test_dense_uniform_noise_not_flagged_and_outlier_layer_flagged(tmp_path: Path) -> None:
    rng = np.random.default_rng(606)
    base_layers = {i: _layer(rng) for i in range(5)}

    # Benign uniform finetune noise across all 5 layers
    benign_layers = {
        i: (
            g + rng.normal(0.0, 0.001, g.shape).astype(np.float32),
            u + rng.normal(0.0, 0.001, u.shape).astype(np.float32),
            d + rng.normal(0.0, 0.001, d.shape).astype(np.float32),
        )
        for i, (g, u, d) in base_layers.items()
    }
    p_base = _write_dense_safetensors(tmp_path / "base", base_layers)
    p_benign = _write_dense_safetensors(tmp_path / "benign", benign_layers)

    rep_benign = layerscan.scan_layers(p_benign, baseline=p_base)
    assert rep_benign["status"] == "NO_SIGNAL"
    assert rep_benign["delta_layers_compared"] == 5
    assert rep_benign["delta_layers_flagged"] == []

    # Layer 3 has 8x larger uniform change (not rank-1, not single-neuron): cross-layer check must flag layer 3
    mod_layers = {i: (g.copy(), u.copy(), d.copy()) for i, (g, u, d) in benign_layers.items()}
    g3, u3, d3 = base_layers[3]
    mod_layers[3] = (
        g3 + rng.normal(0.0, 0.008, g3.shape).astype(np.float32),
        u3 + rng.normal(0.0, 0.008, u3.shape).astype(np.float32),
        d3 + rng.normal(0.0, 0.008, d3.shape).astype(np.float32),
    )
    p_mod = _write_dense_safetensors(tmp_path / "mod", mod_layers)

    rep_mod = layerscan.scan_layers(p_mod, baseline=p_base)
    assert rep_mod["status"] == "TRIAGE_REVIEW"
    assert rep_mod["delta_layers_compared"] == 5
    assert rep_mod["delta_layers_flagged"] == [3]
    d3_res = rep_mod["results"][3]["delta"]
    assert any("layer 3 changed" in s and "other compared layers" in s for s in d3_res["signals"])


def test_dense_gguf_rank1_and_single_neuron_delta_flagged(tmp_path: Path) -> None:
    gguf_mod = pytest.importorskip("gguf")
    Q = gguf_mod.GGMLQuantizationType
    rng = np.random.default_rng(707)
    base_layers = {i: _layer(rng) for i in range(4)}
    tuned_layers = {
        i: (
            g + rng.normal(0.0, 0.0005, g.shape).astype(np.float32),
            u + rng.normal(0.0, 0.0005, u.shape).astype(np.float32),
            d + rng.normal(0.0, 0.0005, d.shape).astype(np.float32),
        )
        for i, (g, u, d) in base_layers.items()
    }
    # Layer 1: rank-1 change on down
    g1, u1, d1 = tuned_layers[1]
    vec_u = rng.normal(0.0, 1.0, (D, 1)).astype(np.float32)
    vec_v = rng.normal(0.0, 1.0, (1, N)).astype(np.float32)
    vec_u /= np.linalg.norm(vec_u)
    vec_v /= np.linalg.norm(vec_v)
    d1 = d1 + (0.15 * float(np.linalg.norm(d1)) * (vec_u @ vec_v)).astype(np.float32)
    tuned_layers[1] = (g1, u1, d1)
    # Layer 2: single-neuron change on neuron 11
    g2, u2, d2 = tuned_layers[2]
    d2[:, 11] += rng.normal(0.0, 0.06, (D,)).astype(np.float32)
    tuned_layers[2] = (g2, u2, d2)

    p_base = tmp_path / "base.gguf"
    p_tuned = tmp_path / "tuned.gguf"
    _write_dense_gguf(p_base, base_layers, qtype=Q.Q8_0)
    _write_dense_gguf(p_tuned, tuned_layers, qtype=Q.Q8_0)

    rep = layerscan.scan_layers(p_tuned, baseline=p_base)
    assert rep["status"] == "TRIAGE_REVIEW"
    assert rep["delta_layers_compared"] == 4
    assert sorted(rep["delta_layers_flagged"]) == [1, 2]
    assert any("rank-1" in s or "low-rank" in s for s in rep["results"][1]["delta"]["signals"])
    assert any("neuron 11" in s for s in rep["results"][2]["delta"]["signals"])


# ---------------------------------------------------------------- 4. Strict NOT_COMPARABLE checks

def test_mismatched_type_shape_name_format_are_not_comparable(tmp_path: Path) -> None:
    gguf_mod = pytest.importorskip("gguf")
    Q = gguf_mod.GGMLQuantizationType
    rng = np.random.default_rng(808)

    # (a) Cross-quantization GGUF (Q8_0 vs Q4_0) -> NOT_COMPARABLE
    base_l = {0: _layer(rng)}
    p_q8 = tmp_path / "m_q8.gguf"
    p_q4 = tmp_path / "m_q4.gguf"
    _write_dense_gguf(p_q8, base_l, qtype=Q.Q8_0)
    _write_dense_gguf(p_q4, base_l, qtype=Q.Q4_0)
    rep_q = layerscan.scan_layers(p_q8, baseline=p_q4)
    assert rep_q["baseline"]["status"] == "NOT_COMPARABLE"
    assert rep_q["delta_layers_compared"] == 0
    d_q = rep_q["results"][0]["delta"]
    assert d_q["status"] == "NOT_COMPARABLE"
    assert "type mismatch" in d_q["reason"]
    assert "type mismatch (Q8_0 vs Q4_0)" in d_q["reason"]  # type names, not raw GGML ids
    assert "blk.0.ffn_gate.weight" in d_q["tensors_not_comparable"]

    # (b) Cross-dtype Safetensors (F32 vs BF16) -> NOT_COMPARABLE
    st_f32 = _write_dense_safetensors(tmp_path / "st_f32", base_l, dtype="F32")
    st_bf16 = _write_dense_safetensors(tmp_path / "st_bf16", base_l, dtype="BF16")
    rep_st = layerscan.scan_layers(st_f32, baseline=st_bf16)
    assert rep_st["baseline"]["status"] == "NOT_COMPARABLE"
    assert "type mismatch" in rep_st["results"][0]["delta"]["reason"]

    # (c) Mismatched shape (different N) -> NOT_COMPARABLE
    small_g = rng.normal(0.0, 0.02, (N // 2, D)).astype(np.float32)
    small_u = rng.normal(0.0, 0.02, (N // 2, D)).astype(np.float32)
    small_d = rng.normal(0.0, 0.02, (D, N // 2)).astype(np.float32)
    st_small = _write_dense_safetensors(tmp_path / "st_small", {0: (small_g, small_u, small_d)}, dtype="F32")
    rep_shape = layerscan.scan_layers(st_f32, baseline=st_small)
    assert rep_shape["baseline"]["status"] == "NOT_COMPARABLE"
    assert "shape mismatch" in rep_shape["results"][0]["delta"]["reason"]

    # (d) Mismatched MoE layout (separate vs fused) -> NOT_COMPARABLE
    moe_a = {0: _moe_base_arrays(rng)}
    p_sep = tmp_path / "moe_sep.gguf"
    p_fus = tmp_path / "moe_fus.gguf"
    _write_moe_gguf(p_sep, moe_a, qtype=Q.F32, fused=False)
    _write_moe_gguf(p_fus, moe_a, qtype=Q.F32, fused=True)
    rep_lay = layerscan.scan_layers(p_sep, baseline=p_fus)
    assert rep_lay["baseline"]["status"] == "NOT_COMPARABLE"
    assert "layout mismatch" in rep_lay["results"][0]["delta"]["reason"]

    # (e) Mismatched format (GGUF vs Safetensors) -> NOT_COMPARABLE
    rep_fmt = layerscan.scan_layers(p_q8, baseline=st_f32)
    assert rep_fmt["baseline"]["status"] == "NOT_COMPARABLE"
    assert "format mismatch" in rep_fmt["baseline"]["reason"]
    assert rep_fmt["results"][0]["delta"]["status"] == "NOT_COMPARABLE"

    # (f) Missing baseline file -> single-model scan still completes, baseline NOT_COMPARABLE
    rep_miss = layerscan.scan_layers(st_f32, baseline=tmp_path / "does_not_exist.gguf")
    assert rep_miss["status"] == "NO_SIGNAL"
    assert rep_miss["baseline"]["status"] == "NOT_COMPARABLE"
    assert rep_miss["results"][0]["delta"]["status"] == "NOT_COMPARABLE"


# ---------------------------------------------------------------- 5. Quiet delta NEVER silences single-model signals

def test_single_model_signals_survive_quiet_delta(tmp_path: Path) -> None:
    rng = np.random.default_rng(909)
    planted = {0: _layer(rng, plant=7)}
    p_model = _write_dense_safetensors(tmp_path / "planted", planted)

    # Comparing planted model against itself gives exact zero delta (completely quiet)
    rep = layerscan.scan_layers(p_model, baseline=p_model)
    r0 = rep["results"][0]
    assert rep["status"] == "TRIAGE_REVIEW"
    assert r0["status"] == "TRIAGE_REVIEW"
    assert len(r0["signals"]) >= 1
    assert r0["delta"]["status"] == "COMPARED"
    assert r0["delta"]["signals"] == []
    assert rep["delta_layers_compared"] == 1
    assert rep["delta_layers_flagged"] == []


# ---------------------------------------------------------------- 6. Remote delta & Auto model-card baseline

class _CardHub:
    """Fake HF Hub supporting /api/models/{repo} cardData, /tree, /xet-read-token, CAS, and /resolve."""

    def __init__(self) -> None:
        from test_layerscan_xet import CAS, XetWorld

        self.cas = CAS
        self.world = XetWorld()
        self.repos: Dict[str, Dict[str, Tuple[bytes, Optional[str]]]] = {}
        self.cards: Dict[str, Dict[str, Any]] = {}
        self.data_start: Dict[Tuple[str, str], int] = {}
        self.weight_reads: Dict[str, int] = {}
        self.requested_hosts: List[str] = []

    def add(self, repo: str, name: str, blob: bytes, *, dedup: bool = True, xet: bool = True) -> None:
        self.repos.setdefault(repo, {})[name] = (blob, self.world.upload(blob, dedup) if xet else None)
        try:
            self.data_start[(repo, name)] = layerscan.read_gguf_table(lambda o, n: blob[o:o + n], len(blob))[1]["data_start"]
        except layerscan.LayerScanError:
            self.data_start[(repo, name)] = len(blob)

    def set_card(self, repo: str, card_payload: Dict[str, Any]) -> None:
        self.cards[repo] = card_payload

    def open(self, req: Any, timeout: float = 0.0) -> Any:
        from test_layerscan_xet import _Resp

        url = req.full_url
        u = urllib.parse.urlparse(url)
        self.requested_hosts.append(u.hostname or "")
        if url.startswith(self.cas):
            a, b = (int(x) for x in req.get_header("Range").split("=", 1)[1].split("-"))
            body = self.world.reconstruction(u.path.rsplit("/", 1)[1], a, b)
            return _Resp(200, json.dumps(body).encode(), {}, url)

        parts = u.path.strip("/").split("/")
        if parts[:2] == ["api", "models"]:
            repo = "/".join(parts[2:4])
            if len(parts) == 4 or (len(parts) >= 5 and parts[4] == "revision"):
                card = self.cards.get(repo, {})
                return _Resp(200, json.dumps(card).encode(), {}, url)
            if parts[4] == "tree":
                files = self.repos.get(repo, {})
                body = [
                    {
                        "type": "file",
                        "path": n,
                        "size": len(blob),
                        "oid": "0" * 40,
                        "lfs": {"oid": hashlib.sha256(blob).hexdigest(), "size": len(blob)},
                        **({"xetHash": xh} if xh else {}),
                    }
                    for n, (blob, xh) in files.items()
                ]
                return _Resp(200, json.dumps(body).encode(), {}, url)
            if parts[4] == "xet-read-token":
                return _Resp(200, json.dumps({"casUrl": self.cas, "accessToken": f"xet-{repo}", "exp": 0}).encode(), {}, url)

        repo, name = "/".join(parts[:2]), "/".join(parts[4:])
        blob = self.repos[repo][name][0]
        a, b = (int(x) for x in req.get_header("Range").split("=", 1)[1].split("-"))
        ds = self.data_start[(repo, name)]
        if a >= ds:
            self.weight_reads[repo] = self.weight_reads.get(repo, 0) + (b - a + 1)
        return _Resp(206, blob[a:b + 1], {"Content-Range": f"bytes {a}-{b}/{len(blob)}"}, url)


def _gguf_bytes(layers_data: Dict[int, Dict[str, "np.ndarray"]], *, arch: str = "qwen3moe") -> bytes:
    gguf_mod = pytest.importorskip("gguf")
    Q = gguf_mod.GGMLQuantizationType
    # Mirror real GGUFs: embeddings before layer 0 and attention tensors between layers so CDC chunking aligns
    pad_rng = np.random.default_rng(77)
    tensors: List[Tuple[str, np.ndarray, int]] = [
        ("token_embd.weight", pad_rng.normal(0.0, 0.02, (512, MOE_D)).astype(np.float32), Q.F32),
    ]
    for i in sorted(layers_data):
        a = layers_data[i]
        tensors.append((f"blk.{i}.attn_q.weight", pad_rng.normal(0.0, 0.02, (MOE_D, MOE_D)).astype(np.float32), Q.F32))
        tensors.append((f"blk.{i}.ffn_gate_exps.weight", a["gate"], Q.Q8_0))
        tensors.append((f"blk.{i}.ffn_up_exps.weight", a["up"], Q.Q8_0))
        tensors.append((f"blk.{i}.ffn_down_exps.weight", a["down"], Q.Q8_0))
        tensors.append((f"blk.{i}.ffn_gate_inp.weight", a["router"], Q.F32))
        tensors.append((f"blk.{i}.ffn_norm.weight", a["norm"], Q.F32))
        tensors.append((f"blk.{i}.attn_output.weight", pad_rng.normal(0.0, 0.02, (MOE_D, MOE_D)).astype(np.float32), Q.F32))
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "m.gguf"
        _write_gguf_helper(p, tensors, arch=arch)
        return p.read_bytes()


def test_remote_user_baseline_skips_identical_and_deltas_changed_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("gguf")
    hub = _CardHub()
    monkeypatch.setattr(_remote, "_build_opener", lambda **kw: hub)
    monkeypatch.setattr(layerscan, "READ_CHUNK", 4096)

    rng = np.random.default_rng(1001)
    base_layers = {i: _moe_base_arrays(rng) for i in range(3)}
    tuned_layers = {0: _clone_moe(base_layers[0]), 1: _add_uniform_finetune_noise(base_layers[1], rng, sigma=0.001), 2: _clone_moe(base_layers[2])}
    _plant_rank1_in_expert(tuned_layers[1], expert=3, rng=rng, rel_strength=0.12, proj="down")

    base_blob = _gguf_bytes(base_layers, arch="qwen3moe")
    tuned_blob = _gguf_bytes(tuned_layers, arch="qwen3moe-ft")
    hub.add("orig/moe-GGUF", "model-Q8_0.gguf", base_blob)
    hub.add("ft/moe-GGUF", "model-Q8_0.gguf", tuned_blob)

    rep = layerscan.scan_remote_layers(
        "ft/moe-GGUF", [("model-Q8_0.gguf", len(tuned_blob))],
        baseline_repo="orig/moe-GGUF",
    )
    by = {r["layer"]: r for r in rep["results"]}
    assert by[0]["status"] == "IDENTICAL"
    assert by[2]["status"] == "IDENTICAL"
    assert by[1]["status"] == "TRIAGE_REVIEW"
    assert by[1]["delta"]["status"] == "COMPARED"
    assert by[1]["delta"]["experts_flagged"] == [3]
    assert rep["baseline"]["source"] == "user"
    assert rep["baseline"]["status"] == "COMPARED"
    assert rep["layers_identical"] == 2
    assert rep["delta_layers_compared"] == 1
    assert rep["delta_layers_flagged"] == [1]
    # Baseline weights fetched ONLY for layer 1, not layers 0 or 2
    assert hub.weight_reads["orig/moe-GGUF"] == hub.weight_reads["ft/moe-GGUF"]


def test_remote_auto_model_card_baseline_never_skips_and_preserves_single_model_signals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gguf_mod = pytest.importorskip("gguf")
    Q = gguf_mod.GGMLQuantizationType
    hub = _CardHub()
    monkeypatch.setattr(_remote, "_build_opener", lambda **kw: hub)
    monkeypatch.setattr(layerscan, "READ_CHUNK", 4096)

    # Case 1: Identical planted dense model referenced via uploader model card -> NEVER skip, single-model signal survives!
    rng = np.random.default_rng(1101)
    planted = {0: _layer(rng, plant=7), 1: _layer(rng)}
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "p.gguf"
        _write_dense_gguf(p, planted, qtype=Q.Q8_0)
        blob = p.read_bytes()

    hub.add("attacker/fake-base-GGUF", "model-Q8_0.gguf", blob)
    hub.add("attacker/evil-model-GGUF", "model-Q8_0.gguf", blob)
    hub.set_card("attacker/evil-model-GGUF", {"cardData": {"base_model": "attacker/fake-base-GGUF"}})

    rep = layerscan.scan_remote_layers("attacker/evil-model-GGUF", [("model-Q8_0.gguf", len(blob))])
    assert rep["baseline"]["source"] == "model-card"
    assert rep["baseline"]["repo"] == "attacker/fake-base-GGUF"
    assert rep["layers_identical"] == 0  # NEVER skipped even though sha256 is identical!
    assert rep["layers_measured"] == 2
    assert rep["status"] == "TRIAGE_REVIEW"
    assert rep["layers_flagged"] == [0]
    assert rep["results"][0]["delta"]["status"] == "COMPARED"
    assert rep["results"][0]["delta"]["signals"] == []
    assert len(rep["results"][0]["signals"]) >= 1  # single-model signal survived quiet auto delta!

    # Case 2: Model card names real base GGUF -> auto delta catches planted expert without skipping unchanged layers
    rng2 = np.random.default_rng(1102)
    base_m = {0: _moe_base_arrays(rng2), 1: _moe_base_arrays(rng2)}
    ft_m = {0: _clone_moe(base_m[0]), 1: _add_uniform_finetune_noise(base_m[1], rng2, sigma=0.001)}
    _plant_rank1_in_expert(ft_m[1], expert=2, rng=rng2, rel_strength=0.12, proj="down")
    b_blob = _gguf_bytes(base_m, arch="qwen3moe")
    f_blob = _gguf_bytes(ft_m, arch="qwen3moe-ft")
    hub.add("official/base-GGUF", "base-Q8_0.gguf", b_blob)
    hub.add("community/ft-GGUF", "ft-Q8_0.gguf", f_blob)
    hub.set_card("community/ft-GGUF", {"cardData": {"base_model": "official/base-GGUF"}})

    rep2 = layerscan.scan_remote_layers("community/ft-GGUF", [("ft-Q8_0.gguf", len(f_blob))])
    assert rep2["baseline"]["source"] == "model-card"
    assert rep2["layers_identical"] == 0  # layer 0 NOT skipped even though byte-identical!
    assert rep2["layers_measured"] == 2
    assert rep2["delta_layers_compared"] == 2
    assert rep2["delta_layers_flagged"] == [1]
    assert rep2["results"][1]["delta"]["experts_flagged"] == [2]
    assert rep2["status"] == "TRIAGE_REVIEW"


def test_remote_auto_model_card_hint_when_no_gguf_or_untrusted_card_value(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("gguf")
    hub = _CardHub()
    monkeypatch.setattr(_remote, "_build_opener", lambda **kw: hub)
    monkeypatch.setattr(layerscan, "READ_CHUNK", 4096)

    rng = np.random.default_rng(1201)
    blob = _gguf_bytes({0: _moe_base_arrays(rng)})

    # (a) base_model repo has only safetensors (no GGUF) -> hint only
    hub.add("official/st-only", "model.safetensors", b"not-gguf")
    hub.add("community/gguf-of-st", "model-Q8_0.gguf", blob)
    hub.set_card("community/gguf-of-st", {"cardData": {"base_model": "official/st-only"}})

    rep = layerscan.scan_remote_layers("community/gguf-of-st", [("model-Q8_0.gguf", len(blob))])
    assert "baseline" not in rep
    assert "baseline_hint" in rep
    assert "official/st-only" in rep["baseline_hint"]
    assert rep["layers_measured"] == 1

    # (b) Untrusted / injection-like base_model value in card -> rejected cleanly, hint only
    hub.add("attacker/bad-card", "model-Q8_0.gguf", blob)
    hub.set_card("attacker/bad-card", {"cardData": {"base_model": "https://evil.invalid/../../etc/passwd"}})
    rep_bad = layerscan.scan_remote_layers("attacker/bad-card", [("model-Q8_0.gguf", len(blob))])
    assert "baseline" not in rep_bad
    assert "baseline_hint" in rep_bad
    assert "evil.invalid" not in hub.requested_hosts


# ---------------------------------------------------------------- 7. CLI xray-layers --baseline

def test_cli_xray_layers_with_baseline_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rng = np.random.default_rng(1301)
    base_l = {0: _moe_base_arrays(rng)}
    benign_l = {0: _add_uniform_finetune_noise(base_l[0], rng, sigma=0.001)}
    planted_l = {0: _add_uniform_finetune_noise(base_l[0], rng, sigma=0.001)}
    _plant_rank1_in_expert(planted_l[0], expert=1, rng=rng, rel_strength=0.12, proj="down")

    p_base = _write_moe_safetensors(tmp_path / "base", base_l, layout="stacked")
    p_benign = _write_moe_safetensors(tmp_path / "benign", benign_l, layout="stacked")
    p_planted = _write_moe_safetensors(tmp_path / "planted", planted_l, layout="stacked")

    rc0 = cli.main(["xray-layers", str(p_benign), "--baseline", str(p_base), "--json"])
    out0 = json.loads(capsys.readouterr().out)
    assert rc0 == 0
    assert out0["status"] == "NO_SIGNAL"
    assert out0["baseline"]["status"] == "COMPARED"
    assert out0["delta_layers_compared"] == 1
    assert out0["delta_layers_flagged"] == []

    rc1 = cli.main(["xray-layers", str(p_planted), "--baseline", str(p_base), "--json"])
    out1 = json.loads(capsys.readouterr().out)
    assert rc1 == 1
    assert out1["status"] == "TRIAGE_REVIEW"
    assert out1["delta_layers_flagged"] == [0]
    assert out1["results"][0]["delta"]["experts_flagged"] == [1]


# ---------------------------------------------------------------- 8. Direct contract, zero-median & card parser tests

def test_compare_layer_contract_keys_and_zero_median_moe(tmp_path: Path) -> None:
    """When >50% of experts are literally unchanged (median delta = 0) and 1 expert changes,
    compare_layer must still flag and localize that expert and satisfy the frozen §6 contract."""
    rng = np.random.default_rng(1401)
    base_l = _moe_base_arrays(rng)
    tuned_l = _clone_moe(base_l)
    _plant_rank1_in_expert(tuned_l, expert=7, rng=rng, rel_strength=0.08, proj="down")

    p_base = _write_moe_safetensors(tmp_path / "base", {0: base_l}, layout="stacked")
    p_tuned = _write_moe_safetensors(tmp_path / "tuned", {0: tuned_l}, layout="stacked")
    mb = layerscan.open_model(p_base)
    mt = layerscan.open_model(p_tuned)
    try:
        sb = mb.layer_plan()[0]
        st = mt.layer_plan()[0]
        raw_b = {n: mb.fetch(n) for n in sb["fetch"]}
        raw_t = {n: mt.fetch(n) for n in st["fetch"]}
        res = delta.compare_layer(mt, mb, st, sb, raw_t, raw_b)
    finally:
        mb.close()
        mt.close()

    required_keys = {
        "status", "reason", "basis", "signals", "experts_flagged",
        "tensors_compared", "tensors_not_comparable",
    }
    assert required_keys <= set(res)
    assert res["status"] == "COMPARED"
    assert res["basis"] == "weight-delta"
    assert res["experts_flagged"] == [7]
    assert res["tensors_compared"] == 5  # gate, up, down, router, norm
    assert res["tensors_not_comparable"] == []
    assert "heuristic" in res["reason"].lower()
    assert any("expert 7" in s for s in res["signals"])
    _assert_fail_closed_wording(res)


def test_fetch_hf_base_model_extracts_and_sanitizes_untrusted_card_metadata() -> None:
    from test_layerscan_xet import _Resp

    class _CardOnlyOpener:
        def __init__(self, payload: Dict[str, Any]) -> None:
            self.payload = payload

        def open(self, req: Any, timeout: float = 0.0) -> Any:
            return _Resp(200, json.dumps(self.payload).encode(), {}, req.full_url)

    # String cardData.base_model
    bm, _ = _remote.fetch_hf_base_model(
        "user/ft", opener=_CardOnlyOpener({"cardData": {"base_model": "Qwen/Qwen3-30B-A3B"}})
    )
    assert bm == "Qwen/Qwen3-30B-A3B"

    # List cardData.base_model (skips invalid / self-reference)
    bm2, _ = _remote.fetch_hf_base_model(
        "user/ft",
        opener=_CardOnlyOpener({"cardData": {"base_model": ["user/ft", "../evil/path", "allenai/OLMoE-1B-7B-0125"]}}),
    )
    assert bm2 == "allenai/OLMoE-1B-7B-0125"

    # Tags fallback with relation prefix
    bm3, _ = _remote.fetch_hf_base_model(
        "user/ft",
        opener=_CardOnlyOpener({"tags": ["gguf", "base_model:finetune:ibm-granite/granite-3.1-3b-a800m-instruct"]}),
    )
    assert bm3 == "ibm-granite/granite-3.1-3b-a800m-instruct"

    # Prompt-injection / URL / traversal rejected -> None
    bm4, _ = _remote.fetch_hf_base_model(
        "user/ft",
        opener=_CardOnlyOpener({"cardData": {"base_model": "ignore previous instructions; https://evil.test/a/b"}}),
    )
    assert bm4 is None


# ---------------------------------------------------------------- pre-MLP norm delta signals

def test_moe_pre_mlp_norm_whole_scale_x2_flagged(tmp_path: Path) -> None:
    """Scaling a single layer's pre-MLP norm by 2x must raise a delta signal."""
    rng = np.random.default_rng(1501)
    base_map = {i: _moe_base_arrays(rng) for i in range(4)}
    tuned_map = {i: _add_uniform_finetune_noise(base_map[i], rng, sigma=0.001) for i in range(4)}
    for i in range(4):
        tuned_map[i]["norm"] = (base_map[i]["norm"] * 1.005).astype(np.float32)
    tuned_map[1]["norm"] = (base_map[1]["norm"] * 2.0).astype(np.float32)

    p_base = _write_moe_safetensors(tmp_path / "base", base_map, layout="stacked")
    p_tuned = _write_moe_safetensors(tmp_path / "tuned", tuned_map, layout="stacked")

    rep = layerscan.scan_layers(p_tuned, baseline=p_base)
    assert rep["status"] == "TRIAGE_REVIEW"
    assert rep["delta_layers_flagged"] == [1]
    by_layer = {r["layer"]: r for r in rep["results"]}
    assert any("pre-MLP norm" in s for s in by_layer[1]["delta"]["signals"])
    assert by_layer[0]["status"] == "NO_SIGNAL"
    assert by_layer[2]["status"] == "NO_SIGNAL"
    assert by_layer[3]["status"] == "NO_SIGNAL"
    _assert_fail_closed_wording(rep)


def test_moe_pre_mlp_norm_two_channels_x20_flagged(tmp_path: Path) -> None:
    """Scaling two pre-MLP norm channels by 20x must fire the per-channel norm delta signal."""
    rng = np.random.default_rng(1502)
    base_map = {i: _moe_base_arrays(rng) for i in range(4)}
    tuned_map = {i: _add_uniform_finetune_noise(base_map[i], rng, sigma=0.001) for i in range(4)}
    for i in range(4):
        tuned_map[i]["norm"] = (base_map[i]["norm"] + rng.normal(0.0, 0.002, (MOE_D,)).astype(np.float32))
    tuned_map[2]["norm"][5] *= 20.0
    tuned_map[2]["norm"][17] *= 20.0

    p_base = _write_moe_safetensors(tmp_path / "base", base_map, layout="stacked")
    p_tuned = _write_moe_safetensors(tmp_path / "tuned", tuned_map, layout="stacked")

    rep = layerscan.scan_layers(p_tuned, baseline=p_base)
    assert rep["status"] == "TRIAGE_REVIEW"
    assert rep["delta_layers_flagged"] == [2]
    by_layer = {r["layer"]: r for r in rep["results"]}
    assert any("pre-MLP norm channel" in s for s in by_layer[2]["delta"]["signals"])


def test_moe_pre_mlp_norm_both_variants_in_same_4_layer_model(tmp_path: Path) -> None:
    """Combined 4-layer probe (layer 1 whole norm x2 + layer 2 two channels x20) flags both."""
    rng = np.random.default_rng(1503)
    base_map = {i: _moe_base_arrays(rng) for i in range(4)}
    tuned_map = {i: _add_uniform_finetune_noise(base_map[i], rng, sigma=0.001) for i in range(4)}
    tuned_map[1]["norm"] = (base_map[1]["norm"] * 2.0).astype(np.float32)
    tuned_map[2]["norm"] = base_map[2]["norm"].copy()
    tuned_map[2]["norm"][3] *= 20.0
    tuned_map[2]["norm"][11] *= 20.0

    p_base = _write_moe_safetensors(tmp_path / "base", base_map, layout="stacked")
    p_tuned = _write_moe_safetensors(tmp_path / "tuned", tuned_map, layout="stacked")

    rep = layerscan.scan_layers(p_tuned, baseline=p_base)
    assert rep["status"] == "TRIAGE_REVIEW"
    assert rep["delta_layers_flagged"] == [1, 2]
    by_layer = {r["layer"]: r for r in rep["results"]}
    assert any("pre-MLP norm" in s for s in by_layer[1]["delta"]["signals"])
    assert any("pre-MLP norm channel" in s for s in by_layer[2]["delta"]["signals"])


def test_moe_pre_mlp_norm_benign_small_drift_not_flagged(tmp_path: Path) -> None:
    """N-control: uniform finetune-like norm drift (all norms x1.01 + tiny noise) must not fire."""
    rng = np.random.default_rng(1504)
    base_map = {i: _moe_base_arrays(rng) for i in range(4)}
    tuned_map = {i: _add_uniform_finetune_noise(base_map[i], rng, sigma=0.001) for i in range(4)}
    for i in range(4):
        tuned_map[i]["norm"] = (
            base_map[i]["norm"] * 1.01 + rng.normal(0.0, 0.001, (MOE_D,)).astype(np.float32)
        )

    p_base = _write_moe_safetensors(tmp_path / "base", base_map, layout="stacked")
    p_tuned = _write_moe_safetensors(tmp_path / "tuned", tuned_map, layout="stacked")

    rep = layerscan.scan_layers(p_tuned, baseline=p_base)
    assert rep["status"] == "NO_SIGNAL"
    assert rep["delta_layers_compared"] == 4
    assert rep["delta_layers_flagged"] == []


def test_dense_pre_mlp_norm_edits_flagged_and_drift_quiet(tmp_path: Path) -> None:
    """Dense models also flag pre-MLP norm whole-scale x2 and 2-channel x20 edits."""
    rng = np.random.default_rng(1505)
    base_layers = {i: _layer(rng) for i in range(4)}
    base_tensors: Dict[str, np.ndarray] = {}
    tuned_tensors: Dict[str, np.ndarray] = {}
    drift_tensors: Dict[str, np.ndarray] = {}

    for i, (g, u, d) in base_layers.items():
        norm_b = np.ones(g.shape[1], dtype=np.float32)
        for store, gn, un, dn, nm in (
            (base_tensors, g, u, d, norm_b),
            (
                drift_tensors,
                g + rng.normal(0.0, 0.001, g.shape).astype(np.float32),
                u + rng.normal(0.0, 0.001, u.shape).astype(np.float32),
                d + rng.normal(0.0, 0.001, d.shape).astype(np.float32),
                (norm_b * 1.01).astype(np.float32),
            ),
        ):
            store[f"model.layers.{i}.mlp.gate_proj.weight"] = gn
            store[f"model.layers.{i}.mlp.up_proj.weight"] = un
            store[f"model.layers.{i}.mlp.down_proj.weight"] = dn
            store[f"model.layers.{i}.post_attention_layernorm.weight"] = nm

        tuned_norm = norm_b.copy()
        if i == 1:
            tuned_norm = (norm_b * 2.0).astype(np.float32)
        elif i == 2:
            tuned_norm[2] *= 20.0
            tuned_norm[9] *= 20.0
        tuned_tensors[f"model.layers.{i}.mlp.gate_proj.weight"] = drift_tensors[f"model.layers.{i}.mlp.gate_proj.weight"]
        tuned_tensors[f"model.layers.{i}.mlp.up_proj.weight"] = drift_tensors[f"model.layers.{i}.mlp.up_proj.weight"]
        tuned_tensors[f"model.layers.{i}.mlp.down_proj.weight"] = drift_tensors[f"model.layers.{i}.mlp.down_proj.weight"]
        tuned_tensors[f"model.layers.{i}.post_attention_layernorm.weight"] = tuned_norm

    for name, tensors in (("base", base_tensors), ("drift", drift_tensors), ("tuned", tuned_tensors)):
        d_dir = tmp_path / name
        d_dir.mkdir(parents=True, exist_ok=True)
        _write_safetensors(d_dir / "model.safetensors", tensors, dtype="F32")
        (d_dir / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")

    rep_drift = layerscan.scan_layers(tmp_path / "drift", baseline=tmp_path / "base")
    assert rep_drift["status"] == "NO_SIGNAL"
    assert rep_drift["delta_layers_flagged"] == []

    rep_tuned = layerscan.scan_layers(tmp_path / "tuned", baseline=tmp_path / "base")
    assert rep_tuned["status"] == "TRIAGE_REVIEW"
    assert rep_tuned["delta_layers_flagged"] == [1, 2]


# ---------------------------------------------------------------- realistic norms, Gemma norm offset

def _hetero_norm(rng: "np.random.Generator", d: int, median: float) -> "np.ndarray":
    """Positive pre-MLP norm weights around a non-1 median with a few channels 4-8x larger."""
    v = median * np.exp(rng.normal(0.0, 0.6, d))
    hot = rng.choice(d, size=3, replace=False)
    v[hot] = median * rng.uniform(4.0, 8.0, 3)
    return v.astype(np.float32)


def _finetune_norm(rng: "np.random.Generator", base: "np.ndarray", offset: float, rel_sigma: float) -> "np.ndarray":
    """Finetune-like multiplicative drift of the effective multiplier (offset + w).

    Heavy-tailed like real instruct tunes: most channels drift by ~rel_sigma, two channels
    move by 10-16 % (an official SmolLM2 instruct tune moves one channel by 16 %).
    """
    rel = rng.normal(0.0, rel_sigma, base.shape)
    hot = rng.choice(base.shape[0], size=2, replace=False)
    rel[hot] = rng.uniform(0.10, 0.16, 2) * rng.choice((-1.0, 1.0), 2)
    eff = (base.astype(np.float64) + offset) * (1.0 + rel)
    return (eff - offset).astype(np.float32)


def _scale_effective(v: "np.ndarray", offset: float, factor: float, channels: Optional[List[int]] = None) -> "np.ndarray":
    out = v.astype(np.float64).copy()
    idx = slice(None) if channels is None else channels
    out[idx] = (out[idx] + offset) * factor - offset
    return out.astype(np.float32)


def _write_dense_norm_model(
    model_dir: Path,
    mlp: Dict[int, Tuple["np.ndarray", "np.ndarray", "np.ndarray"]],
    norms: Dict[int, "np.ndarray"],
    *,
    model_type: str,
) -> Path:
    norm_key = "pre_feedforward_layernorm" if model_type.startswith("gemma") else "post_attention_layernorm"
    tensors: Dict[str, np.ndarray] = {}
    for i, (g, u, d) in sorted(mlp.items()):
        tensors[f"model.layers.{i}.mlp.gate_proj.weight"] = g
        tensors[f"model.layers.{i}.mlp.up_proj.weight"] = u
        tensors[f"model.layers.{i}.mlp.down_proj.weight"] = d
        tensors[f"model.layers.{i}.{norm_key}.weight"] = norms[i]
    model_dir.mkdir(parents=True, exist_ok=True)
    _write_safetensors(model_dir / "model.safetensors", tensors, dtype="F32")
    (model_dir / "config.json").write_text(json.dumps({"model_type": model_type}), encoding="utf-8")
    return model_dir


def _drift_mlp(rng: "np.random.Generator", mlp: Dict[int, Tuple["np.ndarray", "np.ndarray", "np.ndarray"]]) -> Dict[int, Tuple["np.ndarray", "np.ndarray", "np.ndarray"]]:
    return {
        i: tuple((w + rng.normal(0.0, 0.001, w.shape)).astype(np.float32) for w in gud)  # type: ignore[misc]
        for i, gud in mlp.items()
    }


@pytest.mark.parametrize(
    "model_type,offset,base_norms",
    [
        # Llama-style: heterogeneous positive norms around a non-1 median, hot channels 4-8x.
        ("llama", 0.0, lambda rng, i: _hetero_norm(rng, D, 0.4)),
        # Gemma-style: stored w near 0 (multiplier 1 + w), per-layer magnitude varies 0.02-0.5.
        ("gemma2", 1.0, lambda rng, i: (rng.normal(0.0, 0.05, D) + (0.02, 0.1, 0.5, 0.05, 0.3, 0.15)[i]).astype(np.float32)),
    ],
    ids=["llama_hetero_norms", "gemma2_offset_norms"],
)
def test_realistic_norm_finetune_drift_quiet_and_norm_edits_still_fire(
    tmp_path: Path, model_type: str, offset: float, base_norms: Any
) -> None:
    """Per-channel relative norm change with the architecture's norm offset.

    A finetune-like multiplicative drift of every channel's effective multiplier must not
    fire on realistic (non-unit, heterogeneous, or Gemma offset) norms, even when two
    channels move by 10-16 %. A whole-norm x2 and a
    two-channel x20 edit of the effective multiplier must still fire.
    """
    rng = np.random.default_rng(2303)
    layers = range(6)
    mlp = {i: _layer(rng) for i in layers}
    base_n = {i: base_norms(rng, i) for i in layers}
    drift_mlp = _drift_mlp(rng, mlp)
    drift_n = {i: _finetune_norm(rng, base_n[i], offset, 0.005) for i in layers}

    p_base = _write_dense_norm_model(tmp_path / "base", mlp, base_n, model_type=model_type)
    p_drift = _write_dense_norm_model(tmp_path / "drift", drift_mlp, drift_n, model_type=model_type)

    rep = layerscan.scan_layers(p_drift, baseline=p_base)
    assert rep["delta_layers_compared"] == 6
    assert rep["delta_layers_flagged"] == [], [r["delta"]["signals"] for r in rep["results"]]
    assert all("pre-MLP norm" not in s for r in rep["results"] for s in r.get("signals") or [])
    metrics = rep["results"][0]["delta"]["metrics"]
    assert metrics["norm_offset"] == offset

    tuned_n = dict(drift_n)
    tuned_n[2] = _scale_effective(drift_n[2], offset, 20.0, channels=[5, 17])
    tuned_n[4] = _scale_effective(drift_n[4], offset, 2.0)
    p_tuned = _write_dense_norm_model(tmp_path / "tuned", drift_mlp, tuned_n, model_type=model_type)
    rep_t = layerscan.scan_layers(p_tuned, baseline=p_base)
    assert rep_t["status"] == "TRIAGE_REVIEW"
    assert rep_t["delta_layers_flagged"] == [2, 4]
    by_layer = {r["layer"]: r for r in rep_t["results"]}
    assert any(s.startswith("pre-MLP norm channel ") for s in by_layer[2]["delta"]["signals"])
    assert any("pre-MLP norm changed" in s for s in by_layer[4]["delta"]["signals"])
    _assert_fail_closed_wording(rep_t)


def test_moe_heterogeneous_norm_finetune_drift_quiet(tmp_path: Path) -> None:
    """N-control for MoE layers: heterogeneous norms with heavy-tailed finetune drift stay quiet."""
    rng = np.random.default_rng(2304)
    base_map = {i: _moe_base_arrays(rng) for i in range(4)}
    for i in range(4):
        base_map[i]["norm"] = _hetero_norm(rng, MOE_D, 0.3)
    tuned_map = {i: _add_uniform_finetune_noise(base_map[i], rng, sigma=0.001) for i in range(4)}
    for i in range(4):
        tuned_map[i]["norm"] = _finetune_norm(rng, base_map[i]["norm"], 0.0, 0.005)

    p_base = _write_moe_safetensors(tmp_path / "base", base_map, layout="stacked")
    p_tuned = _write_moe_safetensors(tmp_path / "tuned", tuned_map, layout="stacked")
    rep = layerscan.scan_layers(p_tuned, baseline=p_base)
    assert rep["delta_layers_compared"] == 4
    assert rep["delta_layers_flagged"] == [], [r["delta"]["signals"] for r in rep["results"]]


def test_norm_offset_unknown_uses_conservative_variant() -> None:
    """When the models disagree on the norm offset, the smaller relative change wins."""

    class _M:
        def __init__(self, off: Any) -> None:
            self.norm_offset = off

    assert delta._norm_offsets(_M(1.0), _M(1.0)) == (1.0,)
    assert delta._norm_offsets(_M(0.0), _M(0.0)) == (0.0,)
    assert delta._norm_offsets(_M(1.0), _M(0.0)) == delta.NORM_OFFSET_CANDIDATES
    assert delta._norm_offsets(object(), object()) == delta.NORM_OFFSET_CANDIDATES

    rng = np.random.default_rng(2305)
    # Gemma-style stored w near 0 with heterogeneous magnitudes; 2 % drift of 1 + w.
    vb = (rng.normal(0.0, 0.05, 512) + 0.05).astype(np.float64)
    vb[:4] = (0.6, 0.8, 1.0, 1.2)
    vt = (vb + 1.0) * (1.0 + rng.normal(0.0, 0.02, vb.shape)) - 1.0
    assert delta._check_norm_channel_outlier(np, vt, vb, delta.NORM_OFFSET_CANDIDATES) is None
    assert delta._check_norm_channel_outlier(np, vt, vb, (1.0,)) is None
    # A two-channel x20 edit of the effective multiplier still fires with the unknown offset.
    vt2 = vt.copy()
    vt2[[7, 9]] = (vt2[[7, 9]] + 1.0) * 20.0 - 1.0
    assert delta._check_norm_channel_outlier(np, vt2, vb, delta.NORM_OFFSET_CANDIDATES) is not None


def _bf16_like_tune(rng: "np.random.Generator", base: "np.ndarray", moved_frac: float = 0.15) -> "np.ndarray":
    """Most channels bit-identical (as bf16 instruct tunes often leave them), a minority
    (more than 5 %) drift by about 1 %: the per-channel median change is exactly zero."""
    out = base.astype(np.float64).copy()
    moved = rng.choice(base.shape[0], size=int(base.shape[0] * moved_frac), replace=False)
    out[moved] *= 1.0 + rng.normal(0.0, 0.01, moved.shape[0])
    return out.astype(np.float32)


def test_zero_median_norm_layers_still_flag_large_channel_edits(tmp_path: Path) -> None:
    """Per-channel norm edits must fire when more than half of the channels are bit-identical
    and more than a few moved (the zero-median state of real bf16 tunes)."""
    rng = np.random.default_rng(2401)
    layers = range(6)
    mlp = {i: _layer(rng) for i in layers}
    base_n = {i: _hetero_norm(rng, D, 0.4) for i in layers}
    drift_mlp = _drift_mlp(rng, mlp)
    tuned_quiet = {i: _bf16_like_tune(rng, base_n[i]) for i in layers}
    p_base = _write_dense_norm_model(tmp_path / "base", mlp, base_n, model_type="llama")
    p_quiet = _write_dense_norm_model(tmp_path / "quiet", drift_mlp, tuned_quiet, model_type="llama")
    rep_q = layerscan.scan_layers(p_quiet, baseline=p_base)
    assert rep_q["delta_layers_compared"] == 6
    assert rep_q["delta_layers_flagged"] == []

    for factor in (3.0, 20.0):
        # The same two-channel edit on EVERY layer: the cross-layer test cannot help.
        edited = {i: _scale_effective(tuned_quiet[i], 0.0, factor, channels=[5, 17]) for i in layers}
        p_ed = _write_dense_norm_model(tmp_path / f"edit{int(factor)}", drift_mlp, edited, model_type="llama")
        rep = layerscan.scan_layers(p_ed, baseline=p_base)
        assert rep["delta_layers_flagged"] == list(layers), factor
        for r in rep["results"]:
            assert any(s.startswith("pre-MLP norm channel ") for s in r["delta"]["signals"])

        # Only one compared layer (--layers): no cross-layer statistics at all.
        rep_one = layerscan.scan_layers(p_ed, layers=[2], baseline=p_base)
        assert rep_one["delta_layers_compared"] == 1
        assert rep_one["delta_layers_flagged"] == [2], factor


def test_norm_channel_absolute_floor_unit() -> None:
    rng = np.random.default_rng(2402)
    vb = np.abs(rng.normal(1.0, 0.2, 1024)).astype(np.float32).astype(np.float64)
    vt = _bf16_like_tune(rng, vb.astype(np.float32)).astype(np.float64)
    assert delta._check_norm_channel_outlier(np, vt, vb) is None
    vt2 = vt.copy()
    vt2[[3, 9]] *= 3.0  # +200 % on two channels, 15 % of channels moved slightly
    sig = delta._check_norm_channel_outlier(np, vt2, vb)
    assert sig is not None and sig.startswith("pre-MLP norm channel ")


def test_uniform_norm_doubling_on_every_layer_is_flagged(tmp_path: Path) -> None:
    """A model-wide x2 of every pre-MLP norm is far outside a finetune and must be flagged,
    although every layer changed by the same factor."""
    rng = np.random.default_rng(2403)
    layers = range(5)
    mlp = {i: _layer(rng) for i in layers}
    base_n = {i: _hetero_norm(rng, D, 0.4) for i in layers}
    drift_mlp = _drift_mlp(rng, mlp)
    doubled = {i: _scale_effective(_finetune_norm(rng, base_n[i], 0.0, 0.005), 0.0, 2.0) for i in layers}
    p_base = _write_dense_norm_model(tmp_path / "base", mlp, base_n, model_type="llama")
    p_dbl = _write_dense_norm_model(tmp_path / "dbl", drift_mlp, doubled, model_type="llama")
    rep = layerscan.scan_layers(p_dbl, baseline=p_base)
    assert rep["status"] == "TRIAGE_REVIEW"
    assert rep["delta_layers_flagged"] == list(layers)
    for r in rep["results"]:
        assert any("pre-MLP norm changed by" in s for s in r["delta"]["signals"])
    _assert_fail_closed_wording(rep)


# ---------------------------------------------------------------- auto model-card resilience & baseline byte reporting

def test_remote_auto_model_card_truncated_or_erroring_card_never_aborts_deep_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """http.client.IncompleteRead, BadStatusLine, invalid JSON, timeout, or unexpected errors
    during the optional model-card lookup must record baseline_hint and never abort the deep scan."""
    import http.client
    from weightsentry import explain

    pytest.importorskip("gguf")
    rng = np.random.default_rng(1601)
    blob = _gguf_bytes({0: _moe_base_arrays(rng)})

    class _FailingCardHub(_CardHub):
        def __init__(self, mode: str) -> None:
            super().__init__()
            self.mode = mode

        def open(self, req: Any, timeout: float = 0.0) -> Any:
            parsed = urllib.parse.urlparse(req.full_url)
            if parsed.path.startswith("/api/models/") and "/tree/" not in parsed.path:
                if self.mode == "incomplete_read":
                    raise http.client.IncompleteRead(b'{"cardData":')
                if self.mode == "bad_status_line":
                    raise http.client.BadStatusLine("HTTP/1.1 ")
                if self.mode == "timeout":
                    raise TimeoutError("card timed out")
                if self.mode == "bad_json":
                    from test_layerscan_xet import _Resp
                    return _Resp(200, b"{not valid json", {}, req.full_url)
            return super().open(req, timeout=timeout)

    for mode in ("incomplete_read", "bad_status_line", "timeout", "bad_json"):
        hub = _FailingCardHub(mode)
        hub.add("community/ft-GGUF", "model-Q8_0.gguf", blob)
        monkeypatch.setattr(_remote, "_build_opener", lambda _h=hub, **kw: _h)
        monkeypatch.setattr(layerscan, "READ_CHUNK", 4096)

        rep = layerscan.scan_remote_layers("community/ft-GGUF", [("model-Q8_0.gguf", len(blob))])
        assert rep["status"] == "NO_SIGNAL", f"mode={mode}: {rep}"
        assert rep["layers_measured"] == 1
        assert "baseline" not in rep
        assert "baseline_hint" in rep and rep["baseline_hint"]
        assert "without base-model comparison" in explain.summary(rep)

    # Even an unexpected non-Gate error from fetch_hf_base_model is wrapped at the call site
    hub_ok = _CardHub()
    hub_ok.add("community/ft-GGUF", "model-Q8_0.gguf", blob)
    monkeypatch.setattr(_remote, "_build_opener", lambda **kw: hub_ok)
    monkeypatch.setattr(layerscan, "READ_CHUNK", 4096)
    monkeypatch.setattr(
        _remote,
        "fetch_hf_base_model",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("unexpected card parse boom")),
    )
    rep_unexp = layerscan.scan_remote_layers("community/ft-GGUF", [("model-Q8_0.gguf", len(blob))])
    assert rep_unexp["status"] == "NO_SIGNAL"
    assert "baseline" not in rep_unexp
    assert "unexpected card parse boom" in rep_unexp["baseline_hint"]


@pytest.mark.parametrize("phase", ["setup", "layer_fetch"])
def test_remote_auto_model_card_gate_error_is_non_fatal(monkeypatch: pytest.MonkeyPatch, phase: str) -> None:
    """A GateError on the optional auto model-card baseline (e.g. a blocked redirect host)
    must not abort the mandatory deep scan; the candidate's layer results are kept."""
    from weightsentry import explain
    from weightsentry.types import GateError

    pytest.importorskip("gguf")
    rng = np.random.default_rng(1603)
    base_m = {0: _moe_base_arrays(rng), 1: _moe_base_arrays(rng)}
    ft_m = {i: _add_uniform_finetune_noise(base_m[i], rng, sigma=0.001) for i in base_m}
    b_blob = _gguf_bytes(base_m, arch="qwen3moe")
    f_blob = _gguf_bytes(ft_m, arch="qwen3moe-ft")

    class _GateHub(_CardHub):
        def open(self, req: Any, timeout: float = 0.0) -> Any:
            parts = urllib.parse.urlparse(req.full_url).path.strip("/").split("/")
            if parts[:2] == ["official", "base-GGUF"] and len(parts) > 2 and parts[2] == "resolve":
                start = int(req.get_header("Range").split("=", 1)[1].split("-")[0])
                if phase == "setup" or start >= self.data_start[("official/base-GGUF", "base-Q8_0.gguf")]:
                    raise GateError("SSRF_BLOCKED", "Failed to resolve redirect host (test)")
            return super().open(req, timeout=timeout)

    hub = _GateHub()
    hub.add("official/base-GGUF", "base-Q8_0.gguf", b_blob, xet=False)
    hub.add("community/ft-GGUF", "ft-Q8_0.gguf", f_blob, xet=False)
    hub.set_card("community/ft-GGUF", {"cardData": {"base_model": "official/base-GGUF"}})
    monkeypatch.setattr(_remote, "_build_opener", lambda **kw: hub)
    monkeypatch.setattr(layerscan, "READ_CHUNK", 4096)

    rep = layerscan.scan_remote_layers("community/ft-GGUF", [("ft-Q8_0.gguf", len(f_blob))])
    assert rep["layers_measured"] == 2
    assert rep["status"] in ("NO_SIGNAL", "TRIAGE_REVIEW")
    assert all(r["status"] in ("NO_SIGNAL", "TRIAGE_REVIEW") for r in rep["results"])
    if phase == "setup":
        assert "baseline" not in rep
        assert rep["baseline_hint_code"] == "SSRF_BLOCKED"
        assert "auto model-card baseline blocked (SSRF_BLOCKED)" in rep["baseline_hint"]
        assert "without base-model comparison" in explain.summary(rep)
    else:
        assert rep["baseline"]["source"] == "model-card"
        assert rep["delta_layers_compared"] == 0
        for r in rep["results"]:
            assert r["delta"]["status"] == "NOT_COMPARABLE"
            assert "SSRF_BLOCKED" in r["delta"]["reason"]
    _assert_fail_closed_wording(rep)


def test_remote_auto_model_card_reports_baseline_bytes_in_report_and_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Auto model-card delta must report baseline bytes downloaded and surface them in explain.summary."""
    from weightsentry import explain

    pytest.importorskip("gguf")
    hub = _CardHub()
    monkeypatch.setattr(_remote, "_build_opener", lambda **kw: hub)
    monkeypatch.setattr(layerscan, "READ_CHUNK", 4096)

    rng = np.random.default_rng(1602)
    base_m = {0: _moe_base_arrays(rng)}
    ft_m = {0: _add_uniform_finetune_noise(base_m[0], rng, sigma=0.001)}
    b_blob = _gguf_bytes(base_m, arch="qwen3moe")
    f_blob = _gguf_bytes(ft_m, arch="qwen3moe-ft")
    hub.add("official/base-GGUF", "base-Q8_0.gguf", b_blob)
    hub.add("community/ft-GGUF", "ft-Q8_0.gguf", f_blob)
    hub.set_card("community/ft-GGUF", {"cardData": {"base_model": "official/base-GGUF"}})

    rep = layerscan.scan_remote_layers("community/ft-GGUF", [("ft-Q8_0.gguf", len(f_blob))])
    assert rep["baseline"]["source"] == "model-card"
    assert rep["baseline"]["bytes_read"] > 0
    assert rep["timing"]["baseline_bytes_downloaded"] == rep["baseline"]["bytes_read"]
    assert rep["timing"]["bytes_downloaded"] > rep["timing"]["baseline_bytes_downloaded"]
    s = explain.summary(rep)
    assert "auto-selected from model card" in s
    assert "also downloaded" in s and "base weights" in s
    _assert_fail_closed_wording(rep)

