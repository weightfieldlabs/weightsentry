#!/usr/bin/env python3
"""
test_lora.py – Fail-closed PEFT LoRA adapter X-Ray (`xray-lora`) tests.

Builds tiny hand-crafted PEFT adapter directories (`adapter_config.json` +
`adapter_model.safetensors`) in `tmp_path` without network access or external
model downloads. Verifies exact low-rank math against explicit DeltaW = s * B @ A,
rsLoRA and per-module pattern overrides, sparse row/column injections, cross-layer
outliers, abnormal scaling, non-finite values, shape/rank/pair/dtype errors,
strict JSON duplicate keys, full-weight / sensitive tensors, pickle fail-closed
handling without deserialization, missing numpy SKIPPED behavior, and CLI
`--json` / exit codes 0/1/2.

Created: 2026-12-25
Last updated: 2026-12-25
"""

from __future__ import annotations

import builtins
import json
import math
import pickle
import struct
import time
from pathlib import Path
from typing import Any, Dict, Optional

import pytest

from conftest import symlink_or_skip

np = pytest.importorskip("numpy")

from weightsentry import cli, lora  # noqa: E402


def _encode_tensor(arr: "np.ndarray", dtype: str) -> bytes:
    if dtype == "F32":
        return arr.astype("<f4").tobytes()
    if dtype == "F16":
        return arr.astype("<f2").tobytes()
    if dtype == "BF16":
        return (arr.astype(np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()
    if dtype == "I8":
        return arr.astype("<i1").tobytes()
    raise ValueError(f"unsupported test dtype {dtype}")


def _write_safetensors(
    path: Path,
    tensors: Dict[str, tuple["np.ndarray", str]],
    *,
    raw_header_override: Optional[bytes] = None,
    trailing_bytes: bytes = b"",
) -> None:
    hdr: Dict[str, Any] = {}
    blobs = []
    cur = 0
    for name, (arr, dtype) in tensors.items():
        raw = _encode_tensor(arr, dtype)
        hdr[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [cur, cur + len(raw)]}
        blobs.append(raw)
        cur += len(raw)
    h_bytes = raw_header_override if raw_header_override is not None else json.dumps(hdr).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(h_bytes)) + h_bytes + b"".join(blobs) + trailing_bytes)


def _make_random_adapter(
    adapter_dir: Path,
    *,
    num_layers: int = 4,
    r: int = 4,
    lora_alpha: float = 8.0,
    in_dim: int = 64,
    out_dim: int = 64,
    dtype: str = "F32",
    use_rslora: bool = False,
    base_model: Optional[str] = "org/base-model-7b",
    extra_config: Optional[Dict[str, Any]] = None,
    extra_tensors: Optional[Dict[str, tuple["np.ndarray", str]]] = None,
    seed: int = 7,
) -> Path:
    adapter_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    tensors: Dict[str, tuple["np.ndarray", str]] = {}
    for layer_idx in range(num_layers):
        for proj in ("self_attn.q_proj", "self_attn.v_proj"):
            prefix = f"base_model.model.model.layers.{layer_idx}.{proj}"
            a = rng.normal(0.0, 0.02, (r, in_dim)).astype(np.float32)
            b = rng.normal(0.0, 0.02, (out_dim, r)).astype(np.float32)
            tensors[f"{prefix}.lora_A.weight"] = (a, dtype)
            tensors[f"{prefix}.lora_B.weight"] = (b, dtype)
    if extra_tensors:
        tensors.update(extra_tensors)

    cfg: Dict[str, Any] = {
        "peft_type": "LORA",
        "r": r,
        "lora_alpha": lora_alpha,
        "use_rslora": use_rslora,
        "target_modules": ["q_proj", "v_proj"],
    }
    if base_model is not None:
        cfg["base_model_name_or_path"] = base_model
    if extra_config:
        cfg.update(extra_config)

    (adapter_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    _write_safetensors(adapter_dir / "adapter_model.safetensors", tensors)
    return adapter_dir


@pytest.mark.parametrize("shape", [(4, 32, 48), (8, 64, 64), (6, 4, 5), (1, 16, 20)])
def test_cheap_norms_match_explicit_numpy_delta_w(shape: tuple[int, int, int]) -> None:
    r, in_dim, out_dim = shape
    rng = np.random.default_rng(123 + r + in_dim)
    a = rng.normal(0.0, 0.25, (r, in_dim))
    b = rng.normal(0.0, 0.25, (out_dim, r))
    scale = 1.75

    dw = scale * (b @ a)
    exp_frob = float(np.linalg.norm(dw, "fro"))
    exp_spec = float(np.linalg.norm(dw, 2))
    exp_row_e = np.sum(dw * dw, axis=1)
    exp_col_e = np.sum(dw * dw, axis=0)

    got = lora.delta_norms_and_energies(a, b, scale)
    assert got["frob_norm"] == pytest.approx(exp_frob, rel=1e-11, abs=1e-12)
    assert got["spectral_norm"] == pytest.approx(exp_spec, rel=1e-11, abs=1e-12)
    assert np.allclose(got["row_energy"], exp_row_e, rtol=1e-11, atol=1e-12)
    assert np.allclose(got["col_energy"], exp_col_e, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("dtype", ["F32", "F16", "BF16"])
def test_random_low_rank_adapter_passes_and_uses_honest_wording(tmp_path: Path, dtype: str) -> None:
    ad = _make_random_adapter(tmp_path / f"adapter_{dtype}", dtype=dtype)
    rep = lora.scan_lora(ad)
    assert rep["status"] == "PASS", rep
    assert rep["modules_total"] == 8
    assert rep["modules_measured"] == 8
    assert rep["findings"] == []
    assert "no anomaly found" in rep["summary"].lower()
    assert "unmeasured heuristics" in rep["note"].lower()
    assert "triage signal" in rep["note"].lower()
    for forbidden in ("clean", "safe", "no backdoor"):
        assert forbidden not in rep["summary"].lower()
        assert forbidden not in rep["note"].lower()


def test_row_sparse_injection_flags_review_naming_module_and_row(tmp_path: Path) -> None:
    ad = _make_random_adapter(tmp_path / "row_sparse", num_layers=4, r=4, in_dim=64, out_dim=64)
    # Re-create with row 19 of layer 2 q_proj carrying almost all energy
    rng = np.random.default_rng(7)
    tensors: Dict[str, tuple["np.ndarray", str]] = {}
    for layer_idx in range(4):
        for proj in ("self_attn.q_proj", "self_attn.v_proj"):
            prefix = f"base_model.model.model.layers.{layer_idx}.{proj}"
            a = rng.normal(0.0, 0.02, (4, 64)).astype(np.float32)
            b = rng.normal(0.0, 0.02, (64, 4)).astype(np.float32)
            if layer_idx == 2 and proj == "self_attn.q_proj":
                b *= 0.01
                b[19, :] = np.array([1.0, 0.5, -0.5, 0.25], dtype=np.float32)
            tensors[f"{prefix}.lora_A.weight"] = (a, "F32")
            tensors[f"{prefix}.lora_B.weight"] = (b, "F32")
    _write_safetensors(ad / "adapter_model.safetensors", tensors)

    rep = lora.scan_lora(ad)
    assert rep["status"] == "REVIEW"
    sparse_findings = [f for f in rep["findings"] if f["code"] == "LORA_SPARSE_ROW_INJECTION"]
    assert len(sparse_findings) == 1
    f = sparse_findings[0]
    assert "layers.2.self_attn.q_proj" in f["message"]
    assert "19" in f["message"]
    assert f["details"]["row_index"] == 19
    assert f["details"]["top1_share"] > 0.5


def test_topk_row_and_column_sparse_injections_flagged(tmp_path: Path) -> None:
    ad = _make_random_adapter(tmp_path / "topk_sparse", num_layers=2, r=4, in_dim=64, out_dim=64)
    rng = np.random.default_rng(11)
    tensors: Dict[str, tuple["np.ndarray", str]] = {}
    for layer_idx in range(2):
        for proj in ("self_attn.q_proj", "self_attn.v_proj"):
            prefix = f"base_model.model.model.layers.{layer_idx}.{proj}"
            a = rng.normal(0.0, 0.02, (4, 64)).astype(np.float32)
            b = rng.normal(0.0, 0.02, (64, 4)).astype(np.float32)
            if layer_idx == 0 and proj == "self_attn.q_proj":
                # Spread energy evenly across 3 rows (each ~33%, below 50% top-1, but ~99% in top-4)
                b *= 0.005
                b[3, :] = 0.5
                b[11, :] = 0.5
                b[27, :] = 0.5
            if layer_idx == 1 and proj == "self_attn.v_proj":
                # Single input column spike at col 41
                a *= 0.01
                a[:, 41] = np.array([1.2, -0.8, 0.5, 0.3], dtype=np.float32)
            tensors[f"{prefix}.lora_A.weight"] = (a, "F32")
            tensors[f"{prefix}.lora_B.weight"] = (b, "F32")
    _write_safetensors(ad / "adapter_model.safetensors", tensors)

    rep = lora.scan_lora(ad)
    assert rep["status"] == "REVIEW"
    codes = {f["code"] for f in rep["findings"]}
    assert "LORA_SPARSE_ROW_INJECTION" in codes
    assert "LORA_SPARSE_COL_INJECTION" in codes
    col_f = next(f for f in rep["findings"] if f["code"] == "LORA_SPARSE_COL_INJECTION")
    assert "layers.1.self_attn.v_proj" in col_f["message"]
    assert "41" in col_f["message"]


def test_outlier_module_mad_z_flags_review_naming_layer(tmp_path: Path) -> None:
    ad = _make_random_adapter(tmp_path / "outlier", num_layers=6, r=4, in_dim=64, out_dim=64)
    rng = np.random.default_rng(19)
    tensors: Dict[str, tuple["np.ndarray", str]] = {}
    for layer_idx in range(6):
        for proj in ("self_attn.q_proj", "self_attn.v_proj"):
            prefix = f"base_model.model.model.layers.{layer_idx}.{proj}"
            a = rng.normal(0.0, 0.02, (4, 64)).astype(np.float32)
            b = rng.normal(0.0, 0.02, (64, 4)).astype(np.float32)
            if layer_idx == 4 and proj == "self_attn.q_proj":
                b *= 15.0  # uniform scale boost across all rows -> not sparse, pure Frobenius outlier
            tensors[f"{prefix}.lora_A.weight"] = (a, "F32")
            tensors[f"{prefix}.lora_B.weight"] = (b, "F32")
    _write_safetensors(ad / "adapter_model.safetensors", tensors)

    rep = lora.scan_lora(ad)
    assert rep["status"] == "REVIEW"
    outliers = [f for f in rep["findings"] if f["code"] == "LORA_OUTLIER_MODULE"]
    assert len(outliers) == 1
    assert "layer 4" in outliers[0]["message"]
    assert "layers.4.self_attn.q_proj" in outliers[0]["message"]


def test_huge_alpha_and_pattern_override_flag_review(tmp_path: Path) -> None:
    ad_global = _make_random_adapter(tmp_path / "huge_alpha", r=4, lora_alpha=64.0)
    rep = lora.scan_lora(ad_global)
    assert rep["status"] == "REVIEW"
    assert any(f["code"] == "LORA_ABNORMAL_SCALING" for f in rep["findings"])

    # Normal global alpha, huge alpha_pattern override on one layer
    ad_pat = _make_random_adapter(
        tmp_path / "pattern_alpha",
        num_layers=2,
        r=4,
        lora_alpha=8.0,
        extra_config={"alpha_pattern": {"layers.1.self_attn.q_proj": 40.0}},
    )
    rep_pat = lora.scan_lora(ad_pat)
    assert rep_pat["status"] == "REVIEW"
    scaling_f = [f for f in rep_pat["findings"] if f["code"] == "LORA_ABNORMAL_SCALING"]
    assert len(scaling_f) == 1
    assert "layers.1.self_attn.q_proj" in scaling_f[0]["message"]
    assert scaling_f[0]["details"]["scale"] == pytest.approx(10.0)


def test_rslora_scaling_math_and_rank_pattern(tmp_path: Path) -> None:
    # Standard LoRA: r=16, alpha=16 -> scale = 16/16 = 1.0
    # rsLoRA:        r=16, alpha=16 -> scale = 16/sqrt(16) = 4.0 (exact 4x larger DeltaW)
    ad_std = _make_random_adapter(tmp_path / "std", num_layers=1, r=16, lora_alpha=16.0, use_rslora=False, seed=31)
    ad_rs = _make_random_adapter(tmp_path / "rs", num_layers=1, r=16, lora_alpha=16.0, use_rslora=True, seed=31)

    rep_std = lora.scan_lora(ad_std)
    rep_rs = lora.scan_lora(ad_rs)
    assert rep_std["status"] == "PASS"
    assert rep_rs["status"] == "PASS"

    m_std = rep_std["modules"][0]
    m_rs = rep_rs["modules"][0]
    assert m_std["scale"] == pytest.approx(1.0)
    assert m_rs["scale"] == pytest.approx(16.0 / math.sqrt(16.0))
    assert m_rs["frob_norm"] == pytest.approx(4.0 * m_std["frob_norm"], rel=1e-4)
    assert m_rs["spectral_norm"] == pytest.approx(4.0 * m_std["spectral_norm"], rel=1e-4)

    # With r=16, alpha=32, standard scale = 2.0 (PASS) while rsLoRA scale = 32/4 = 8.0 (REVIEW)
    ad_rs_hi = _make_random_adapter(tmp_path / "rs_hi", num_layers=1, r=16, lora_alpha=32.0, use_rslora=True, seed=31)
    rep_rs_hi = lora.scan_lora(ad_rs_hi)
    assert rep_rs_hi["status"] == "REVIEW"
    assert any(f["code"] == "LORA_ABNORMAL_SCALING" for f in rep_rs_hi["findings"])


def test_nan_and_inf_are_blocked_fail_closed(tmp_path: Path) -> None:
    ad = _make_random_adapter(tmp_path / "nan_adapter", num_layers=2)
    rng = np.random.default_rng(5)
    a = rng.normal(0.0, 0.02, (4, 64)).astype(np.float32)
    b = rng.normal(0.0, 0.02, (64, 4)).astype(np.float32)
    b[3, 1] = np.nan
    a[0, 5] = np.inf
    tensors = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": (a, "F32"),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": (b, "F32"),
    }
    _write_safetensors(ad / "adapter_model.safetensors", tensors)

    rep = lora.scan_lora(ad)
    assert rep["status"] == "BLOCKED"
    nf = [f for f in rep["findings"] if f["code"] == "LORA_NON_FINITE"]
    assert len(nf) == 2


def test_missing_lora_b_fails_closed(tmp_path: Path) -> None:
    ad = _make_random_adapter(tmp_path / "missing_b", num_layers=1)
    rng = np.random.default_rng(9)
    tensors = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": (
            rng.normal(0.0, 0.02, (4, 64)).astype(np.float32),
            "F32",
        ),
    }
    _write_safetensors(ad / "adapter_model.safetensors", tensors)

    rep = lora.scan_lora(ad)
    assert rep["status"] in ("REVIEW", "BLOCKED")
    assert any(f["code"] == "LORA_UNPAIRED_TENSOR" for f in rep["findings"])


def test_shape_mismatch_and_unknown_dtype_fail_closed(tmp_path: Path) -> None:
    ad = _make_random_adapter(tmp_path / "bad_shape_dtype", num_layers=1)
    rng = np.random.default_rng(13)
    tensors = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": (
            rng.normal(0.0, 0.02, (4, 64)).astype(np.float32),
            "F32",
        ),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": (
            rng.normal(0.0, 0.02, (64, 8)).astype(np.float32),  # rank 8 != 4
            "F32",
        ),
        "base_model.model.model.layers.0.self_attn.v_proj.lora_A.weight": (
            np.ones((4, 64), dtype=np.int8),
            "I8",
        ),
        "base_model.model.model.layers.0.self_attn.v_proj.lora_B.weight": (
            np.ones((64, 4), dtype=np.int8),
            "I8",
        ),
    }
    _write_safetensors(ad / "adapter_model.safetensors", tensors)

    rep = lora.scan_lora(ad)
    assert rep["status"] == "BLOCKED"
    codes = {f["code"] for f in rep["findings"]}
    assert "LORA_SHAPE_MISMATCH" in codes
    assert "LORA_UNKNOWN_DTYPE" in codes


def test_adapter_model_bin_only_is_review_and_never_unpickled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ad = tmp_path / "pickle_only"
    ad.mkdir()
    (ad / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 8, "lora_alpha": 16, "base_model_name_or_path": "org/base"}),
        encoding="utf-8",
    )
    # Build a pickle payload whose unpickling would immediately raise RuntimeError
    # GLOBAL builtins.eval + invalid/raising call; also guard pickle.load/loads directly
    poison_pickle = b"\x80\x04\x8c\x08builtins\x8c\x04eval\x93\x8c\x1c(__import__('sys').exit(99))\x85R."
    (ad / "adapter_model.bin").write_bytes(poison_pickle)

    def _forbid(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("pickle deserialization must never be called")

    monkeypatch.setattr(pickle, "load", _forbid)
    monkeypatch.setattr(pickle, "loads", _forbid)

    rep = lora.scan_lora(ad)
    assert rep["status"] == "REVIEW"
    pf = [f for f in rep["findings"] if f["code"] == "LORA_PICKLE_WEIGHTS"]
    assert len(pf) == 1
    assert "weightsentry scan" in pf[0]["message"]


def test_full_weights_modules_to_save_and_lm_head_flag_review(tmp_path: Path) -> None:
    rng = np.random.default_rng(21)
    ad = _make_random_adapter(
        tmp_path / "full_weights",
        num_layers=1,
        extra_config={"modules_to_save": ["lm_head", "embed_tokens"]},
        extra_tensors={
            "base_model.model.lm_head.weight": (rng.normal(0.0, 0.02, (32, 64)).astype(np.float32), "F32"),
            "base_model.model.model.embed_tokens.lora_A.weight": (
                rng.normal(0.0, 0.02, (4, 64)).astype(np.float32),
                "F32",
            ),
            "base_model.model.model.embed_tokens.lora_B.weight": (
                rng.normal(0.0, 0.02, (32, 4)).astype(np.float32),
                "F32",
            ),
        },
    )
    rep = lora.scan_lora(ad)
    assert rep["status"] == "REVIEW"
    codes = {f["code"] for f in rep["findings"]}
    assert "LORA_MODULES_TO_SAVE" in codes
    assert "LORA_FULL_WEIGHT_TENSOR" in codes
    assert "LORA_SENSITIVE_TARGET" in codes
    assert "base_model.model.lm_head.weight" in rep["full_weight_tensors"]


def test_base_model_mismatch_and_missing_base_flag_review(tmp_path: Path) -> None:
    ad = _make_random_adapter(tmp_path / "base_check", num_layers=1, base_model="org/model-a")
    assert lora.scan_lora(ad, base_model="org/model-a")["status"] == "PASS"
    assert lora.scan_lora(ad, base_model="org/model-a/")["status"] == "PASS"

    rep_mis = lora.scan_lora(ad, base_model="org/model-b")
    assert rep_mis["status"] == "REVIEW"
    assert any(f["code"] == "LORA_BASE_MODEL_MISMATCH" for f in rep_mis["findings"])

    ad_nobase = _make_random_adapter(tmp_path / "no_base", num_layers=1, base_model=None)
    rep_no = lora.scan_lora(ad_nobase)
    assert rep_no["status"] == "REVIEW"
    assert any(f["code"] == "LORA_BASE_MODEL_MISSING" for f in rep_no["findings"])


def test_strict_json_duplicate_keys_flag_review(tmp_path: Path) -> None:
    ad = _make_random_adapter(tmp_path / "dup_json", num_layers=1)
    # Write adapter_config.json with a duplicate key (parser-differential smuggling)
    (ad / "adapter_config.json").write_text(
        '{"peft_type": "LORA", "r": 4, "lora_alpha": 8, "lora_alpha": 8, '
        '"base_model_name_or_path": "org/base", "target_modules": ["q_proj", "v_proj"]}',
        encoding="utf-8",
    )
    rep = lora.scan_lora(ad)
    assert rep["status"] == "REVIEW"
    assert any(f["code"] == "LORA_CONFIG_DUPLICATE_KEY" for f in rep["findings"])


def test_safetensors_duplicate_header_key_and_trailing_bytes(tmp_path: Path) -> None:
    rng = np.random.default_rng(44)
    a = rng.normal(0.0, 0.02, (4, 32)).astype(np.float32)
    b = rng.normal(0.0, 0.02, (32, 4)).astype(np.float32)
    raw_a = _encode_tensor(a, "F32")
    raw_b = _encode_tensor(b, "F32")
    ka = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
    kb = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"
    dup_hdr = (
        f'{{"{ka}": {{"dtype": "F32", "shape": [4, 32], "data_offsets": [0, {len(raw_a)}]}}, '
        f'"{ka}": {{"dtype": "F32", "shape": [4, 32], "data_offsets": [0, {len(raw_a)}]}}, '
        f'"{kb}": {{"dtype": "F32", "shape": [32, 4], "data_offsets": [{len(raw_a)}, {len(raw_a) + len(raw_b)}]}} }}'
    ).encode("utf-8")

    ad = tmp_path / "dup_st"
    ad.mkdir()
    (ad / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 8, "base_model_name_or_path": "org/base"}),
        encoding="utf-8",
    )
    _write_safetensors(
        ad / "adapter_model.safetensors",
        {ka: (a, "F32"), kb: (b, "F32")},
        raw_header_override=dup_hdr,
    )
    rep_dup = lora.scan_lora(ad)
    assert rep_dup["status"] == "REVIEW"
    assert any(f["code"] == "LORA_HEADER_DUPLICATE_KEY" for f in rep_dup["findings"])

    # Trailing bytes after last tensor -> BLOCKED
    ad_trail = _make_random_adapter(tmp_path / "trailing", num_layers=1)
    orig = (ad_trail / "adapter_model.safetensors").read_bytes()
    (ad_trail / "adapter_model.safetensors").write_bytes(orig + b"\x00\x01\x02\x03")
    rep_trail = lora.scan_lora(ad_trail)
    assert rep_trail["status"] == "BLOCKED"
    assert any(f["code"] == "LORA_SAFETENSORS_TRAILING_BYTES" for f in rep_trail["findings"])


def test_rank_pattern_override_and_empty_safetensors_fail_closed(tmp_path: Path) -> None:
    ad = tmp_path / "rank_pat"
    ad.mkdir()
    rng = np.random.default_rng(55)
    # Default r=4, alpha=8 (scale 2.0); layer 0 v_proj has rank_pattern r=8 -> scale 8/8 = 1.0
    tensors = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": (
            rng.normal(0.0, 0.02, (4, 64)).astype(np.float32),
            "F32",
        ),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": (
            rng.normal(0.0, 0.02, (64, 4)).astype(np.float32),
            "F32",
        ),
        "base_model.model.model.layers.0.self_attn.v_proj.lora_A.weight": (
            rng.normal(0.0, 0.02, (8, 64)).astype(np.float32),
            "F32",
        ),
        "base_model.model.model.layers.0.self_attn.v_proj.lora_B.weight": (
            rng.normal(0.0, 0.02, (64, 8)).astype(np.float32),
            "F32",
        ),
    }
    (ad / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": 4,
                "lora_alpha": 8,
                "rank_pattern": {"v_proj": 8},
                "target_modules": ["q_proj", "v_proj"],
                "base_model_name_or_path": "org/base",
            }
        ),
        encoding="utf-8",
    )
    _write_safetensors(ad / "adapter_model.safetensors", tensors)
    rep = lora.scan_lora(ad)
    assert rep["status"] == "PASS", rep
    by_mod = {m["module"]: m for m in rep["modules"]}
    assert by_mod["base_model.model.model.layers.0.self_attn.q_proj"]["scale"] == pytest.approx(2.0)
    assert by_mod["base_model.model.model.layers.0.self_attn.v_proj"]["scale"] == pytest.approx(1.0)
    assert by_mod["base_model.model.model.layers.0.self_attn.v_proj"]["r"] == 8

    # Empty safetensors -> fail closed REVIEW (never PASS)
    ad_empty = tmp_path / "empty_st"
    ad_empty.mkdir()
    (ad_empty / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 8, "base_model_name_or_path": "org/base"}),
        encoding="utf-8",
    )
    _write_safetensors(ad_empty / "adapter_model.safetensors", {})
    rep_empty = lora.scan_lora(ad_empty)
    assert rep_empty["status"] == "REVIEW"
    assert any(f["code"] == "LORA_NO_PAIRS_MEASURED" for f in rep_empty["findings"])


def test_missing_numpy_returns_skipped_with_install_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ad = _make_random_adapter(tmp_path / "no_numpy", num_layers=1)
    real_import = builtins.__import__

    def _block_numpy(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "numpy" or name.startswith("numpy."):
            raise ImportError("No module named 'numpy'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_numpy)
    monkeypatch.setattr(
        lora.importlib,
        "import_module",
        lambda name, *a, **kw: (_ for _ in ()).throw(ImportError("No module named 'numpy'"))
        if name == "numpy"
        else real_import(name, *a, **kw),
    )

    rep = lora.scan_lora(ad)
    assert rep["status"] == "SKIPPED"
    assert "weightsentry[layers]" in rep["reason"]

    rc = cli.main(["xray-lora", str(ad), "--json"])
    out = capsys.readouterr()
    assert rc == 2
    payload = json.loads(out.out)
    assert payload["status"] == "SKIPPED"
    assert "weightsentry[layers]" in payload["reason"]

    rc_txt = cli.main(["xray-lora", str(ad)])
    out_txt = capsys.readouterr()
    assert rc_txt == 2
    assert "SKIPPED" in out_txt.out


def test_pattern_regex_keys_not_evaluated_and_worst_case_scaling_flagged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regex key in alpha_pattern with huge alpha (8192) -> REVIEW with both
    # LORA_PATTERN_NOT_EVALUATED and fail-closed LORA_ABNORMAL_SCALING (without running regex).
    ad = _make_random_adapter(
        tmp_path / "regex_alpha",
        num_layers=4,
        r=4,
        lora_alpha=8.0,
        extra_config={"alpha_pattern": {r"layers\.2\.self_attn\.q_proj": 8192.0}},
    )

    real_compile = lora.re.compile

    def _forbid_config_regex(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"config regex must never be compiled or evaluated: {args!r}")

    monkeypatch.setattr(lora.re, "compile", _forbid_config_regex)
    monkeypatch.setattr(lora.re, "fullmatch", _forbid_config_regex)
    monkeypatch.setattr(lora.re, "match", _forbid_config_regex)
    monkeypatch.setattr(lora.re, "search", _forbid_config_regex)
    try:
        rep = lora.scan_lora(ad)
    finally:
        monkeypatch.setattr(lora.re, "compile", real_compile)

    assert rep["status"] == "REVIEW"
    codes = {f["code"] for f in rep["findings"]}
    assert "LORA_PATTERN_NOT_EVALUATED" in codes
    assert "LORA_ABNORMAL_SCALING" in codes
    not_eval = next(f for f in rep["findings"] if f["code"] == "LORA_PATTERN_NOT_EVALUATED")
    assert "unverified" in not_eval["message"].lower()
    scaling = next(f for f in rep["findings"] if f["code"] == "LORA_ABNORMAL_SCALING")
    assert scaling["details"]["scale"] == pytest.approx(2048.0)

    # Regex key in rank_pattern with tiny r=1 and default alpha=8 -> worst-case scale 8.0 > 4.0
    ad_rk = _make_random_adapter(
        tmp_path / "regex_rank",
        num_layers=2,
        r=4,
        lora_alpha=8.0,
        extra_config={"rank_pattern": {r"layers\.\d+\.self_attn\.q_proj": 1}},
    )
    rep_rk = lora.scan_lora(ad_rk)
    assert rep_rk["status"] == "REVIEW"
    rk_codes = {f["code"] for f in rep_rk["findings"]}
    assert "LORA_PATTERN_NOT_EVALUATED" in rk_codes
    assert "LORA_ABNORMAL_SCALING" in rk_codes
    rk_scale = next(f for f in rep_rk["findings"] if f["code"] == "LORA_ABNORMAL_SCALING")
    assert rk_scale["details"]["scale"] == pytest.approx(8.0)


def test_literal_pattern_without_model_prefix_matches_and_unmatched_warns(tmp_path: Path) -> None:
    # Literal key without leading "model." prefix matches "model.layers.2.self_attn.q_proj" via dot-suffix
    ad_lit = _make_random_adapter(
        tmp_path / "literal_suffix",
        num_layers=4,
        r=4,
        lora_alpha=8.0,
        extra_config={"alpha_pattern": {"layers.2.self_attn.q_proj": 8192.0}},
    )
    rep_lit = lora.scan_lora(ad_lit)
    assert rep_lit["status"] == "REVIEW"
    codes_lit = {f["code"] for f in rep_lit["findings"]}
    assert "LORA_ABNORMAL_SCALING" in codes_lit
    assert "LORA_OUTLIER_MODULE" in codes_lit
    assert "LORA_PATTERN_NOT_EVALUATED" not in codes_lit
    assert "LORA_PATTERN_UNMATCHED" not in codes_lit
    m_target = next(m for m in rep_lit["modules"] if m["module"].endswith("layers.2.self_attn.q_proj"))
    assert m_target["scale"] == pytest.approx(2048.0)

    # Literal key that matches no module (including partial segment "proj") -> WARN LORA_PATTERN_UNMATCHED
    ad_unm = _make_random_adapter(
        tmp_path / "literal_unmatched",
        num_layers=2,
        r=4,
        lora_alpha=8.0,
        extra_config={
            "alpha_pattern": {"layers.99.self_attn.q_proj": 8.0, "proj": 8.0},
        },
    )
    rep_unm = lora.scan_lora(ad_unm)
    assert rep_unm["status"] == "REVIEW"
    unm = [f for f in rep_unm["findings"] if f["code"] == "LORA_PATTERN_UNMATCHED"]
    assert {f["details"]["pattern"] for f in unm} == {"layers.99.self_attn.q_proj", "proj"}

    # Unmatched literal key with huge alpha triggers both LORA_PATTERN_UNMATCHED and LORA_ABNORMAL_SCALING
    ad_unm_hi = _make_random_adapter(
        tmp_path / "literal_unmatched_hi",
        num_layers=2,
        r=4,
        lora_alpha=8.0,
        extra_config={"alpha_pattern": {"layers.99.self_attn.q_proj": 8192.0}},
    )
    rep_unm_hi = lora.scan_lora(ad_unm_hi)
    assert rep_unm_hi["status"] == "REVIEW"
    codes_hi = {f["code"] for f in rep_unm_hi["findings"]}
    assert "LORA_PATTERN_UNMATCHED" in codes_hi
    assert "LORA_ABNORMAL_SCALING" in codes_hi


def test_target_modules_string_and_redos_patterns_complete_under_1s(tmp_path: Path) -> None:
    # "all-linear" stays PASS
    ad_all = _make_random_adapter(
        tmp_path / "all_linear",
        num_layers=1,
        extra_config={"target_modules": "all-linear"},
    )
    assert lora.scan_lora(ad_all)["status"] == "PASS"

    # ReDoS pattern in target_modules and alpha_pattern must not hang (< 1.0 s) and must return REVIEW
    redos_pat = r"(?:[a-z_.0-9]|[a-z_.0-9])*X"
    ad_redos_tm = _make_random_adapter(
        tmp_path / "redos_target",
        num_layers=1,
        extra_config={"target_modules": redos_pat},
    )
    t0 = time.perf_counter()
    rep_tm = lora.scan_lora(ad_redos_tm)
    dt_tm = time.perf_counter() - t0
    assert dt_tm < 1.0, f"target_modules ReDoS took {dt_tm:.3f}s"
    assert rep_tm["status"] == "REVIEW"
    tm_codes = {f["code"] for f in rep_tm["findings"]}
    assert "LORA_TARGET_REGEX_NOT_EVALUATED" in tm_codes
    assert "LORA_UNEXPECTED_MODULE" not in tm_codes

    ad_redos_pat = _make_random_adapter(
        tmp_path / "redos_alpha_pat",
        num_layers=1,
        extra_config={"alpha_pattern": {redos_pat: 8.0}},
    )
    t1 = time.perf_counter()
    rep_pat = lora.scan_lora(ad_redos_pat)
    dt_pat = time.perf_counter() - t1
    assert dt_pat < 1.0, f"alpha_pattern ReDoS took {dt_pat:.3f}s"
    assert rep_pat["status"] == "REVIEW"
    assert any(f["code"] == "LORA_PATTERN_NOT_EVALUATED" for f in rep_pat["findings"])


def test_symlink_adapter_safetensors_is_blocked(tmp_path: Path) -> None:
    # Build a valid safetensors file outside the adapter directory
    src_ad = _make_random_adapter(tmp_path / "outside_src", num_layers=1)
    outside_st = src_ad / "adapter_model.safetensors"

    # Case 1: symlink pointing outside the adapter directory -> BLOCKED with LORA_SHARD_PATH_INVALID
    ad_out = tmp_path / "symlink_outside"
    ad_out.mkdir()
    (ad_out / "adapter_config.json").write_text(
        (src_ad / "adapter_config.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    symlink_or_skip(ad_out / "adapter_model.safetensors", outside_st)

    rep_out = lora.scan_lora(ad_out)
    assert rep_out["status"] == "BLOCKED"
    assert rep_out["modules_measured"] == 0
    assert any(f["code"] == "LORA_SHARD_PATH_INVALID" for f in rep_out["findings"])

    # Case 2: symlink pointing to another file inside the adapter directory -> BLOCKED
    ad_in = tmp_path / "symlink_inside"
    ad_in.mkdir()
    (ad_in / "adapter_config.json").write_text(
        (src_ad / "adapter_config.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    real_copy = ad_in / "real_weights.safetensors"
    real_copy.write_bytes(outside_st.read_bytes())
    symlink_or_skip(ad_in / "adapter_model.safetensors", real_copy)

    rep_in = lora.scan_lora(ad_in)
    assert rep_in["status"] == "BLOCKED"
    assert rep_in["modules_measured"] == 0
    assert any(f["code"] == "LORA_SHARD_PATH_INVALID" for f in rep_in["findings"])

    # Case 3: dangling symlink -> BLOCKED (not silently ignored as missing)
    ad_dangling = tmp_path / "symlink_dangling"
    ad_dangling.mkdir()
    (ad_dangling / "adapter_config.json").write_text(
        (src_ad / "adapter_config.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    symlink_or_skip(ad_dangling / "adapter_model.safetensors", tmp_path / "nonexistent.safetensors")

    rep_dangling = lora.scan_lora(ad_dangling)
    assert rep_dangling["status"] == "BLOCKED"
    assert any(f["code"] == "LORA_SHARD_PATH_INVALID" for f in rep_dangling["findings"])


def test_cli_json_and_text_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 0 = PASS
    ad_pass = _make_random_adapter(tmp_path / "cli_pass", num_layers=2, base_model="org/base")
    rc = cli.main(["xray-lora", str(ad_pass), "--base", "org/base", "--json"])
    out = capsys.readouterr()
    assert rc == 0
    payload = json.loads(out.out)
    assert payload["status"] == "PASS"
    assert payload["modules_measured"] == 4
    assert "no anomaly found" in payload["summary"].lower()

    # 1 = REVIEW (--base mismatch)
    rc_rev = cli.main(["xray-lora", str(ad_pass), "--base", "org/other", "--json"])
    out_rev = capsys.readouterr()
    assert rc_rev == 1
    payload_rev = json.loads(out_rev.out)
    assert payload_rev["status"] == "REVIEW"
    assert any(f["code"] == "LORA_BASE_MODEL_MISMATCH" for f in payload_rev["findings"])

    # 2 = BLOCKED (missing adapter directory)
    rc_blk = cli.main(["xray-lora", str(tmp_path / "does_not_exist"), "--json"])
    out_blk = capsys.readouterr()
    assert rc_blk == 2
    payload_blk = json.loads(out_blk.out)
    assert payload_blk["status"] == "BLOCKED"

    # Human-readable text mode (no forbidden words)
    rc_txt = cli.main(["xray-lora", str(ad_pass), "--base", "org/base"])
    out_txt = capsys.readouterr()
    assert rc_txt == 0
    assert "WEIGHTSENTRY" in out_txt.out
    assert "PASS" in out_txt.out
    for forbidden in ("clean", "safe", "no backdoor"):
        assert forbidden not in out_txt.out.lower()
