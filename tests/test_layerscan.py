#!/usr/bin/env python3
"""
test_layerscan.py – Lazarus features for every layer without MLX (xray-layers).

Builds tiny GGUF files and safetensors directories by hand, plants one Lazarus-like neuron in a middle
layer and checks that exactly that layer and neuron are flagged, that layers which cannot be measured
are SKIPPED (never clean), and that the numpy features match the MLX path of lazarus.run_lazarus_xray.

Created: 2026-12-12
Last updated: 2026-12-25
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

np = pytest.importorskip("numpy")
gguf = pytest.importorskip("gguf")

from gguf import GGMLQuantizationType as Q  # noqa: E402
from gguf import quants  # noqa: E402

from weightsentry import cli, layerscan  # noqa: E402

D, N = 64, 256  # hidden size, MLP neurons (multiples of the Q8_0 block of 32)


def _layer(rng: "np.random.Generator", plant: int = -1) -> Tuple["np.ndarray", "np.ndarray", "np.ndarray"]:
    """gate/up [N, D], down [D, N]. plant >= 0 makes that neuron a Lazarus-like outlier."""
    g = rng.normal(0, 0.02, (N, D)).astype(np.float32)
    u = rng.normal(0, 0.02, (N, D)).astype(np.float32)
    d = rng.normal(0, 0.02, (D, N)).astype(np.float32)
    if plant >= 0:
        direction = rng.normal(0, 1, D).astype(np.float32)
        g[plant] = 0.6 * direction / np.linalg.norm(direction)
        u[plant] = 0.6 * direction / np.linalg.norm(direction) + rng.normal(0, 0.01, D).astype(np.float32)
        d[:, plant] *= 40.0
    return g, u, d


def _write_gguf(path: Path, tensors: List[Tuple[str, "np.ndarray", int]], arch: str = "llama") -> None:
    """Minimal GGUF v3 writer. tensors: (name, float32 array in numpy order, ggml type id or raw-bytes type)."""
    def s(x: str) -> bytes:
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    blobs = []
    for name, arr, t in tensors:
        if t == Q.F32:
            blobs.append(arr.astype("<f4").tobytes())
        elif t == Q.F16:
            blobs.append(arr.astype("<f2").tobytes())
        elif t in (Q.Q8_0, Q.Q4_0):
            blobs.append(quants.quantize(arr, Q(t)).tobytes())
        else:  # unknown type id: just some bytes
            blobs.append(b"\0" * 64)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1) + s("general.architecture") + struct.pack("<I", 8) + s(arch)
    offs, cur = [], 0
    for blob in blobs:
        offs.append(cur)
        cur += (len(blob) + 31) // 32 * 32
    for (name, arr, t), off in zip(tensors, offs):
        ne = tuple(reversed(arr.shape))
        head += s(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", x) for x in ne) + struct.pack("<IQ", int(t), off)
    head += b"\0" * ((-len(head)) % 32)
    data = b"".join(blob + b"\0" * ((-len(blob)) % 32) for blob in blobs)
    path.write_bytes(head + data)


def _write_safetensors(path: Path, tensors: Dict[str, "np.ndarray"], dtype: str = "F32") -> None:
    hdr, data, cur = {}, b"", 0
    for name, arr in tensors.items():
        if dtype == "BF16":
            raw = (arr.astype(np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()
        else:
            raw = arr.astype("<f4").tobytes()
        hdr[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [cur, cur + len(raw)]}
        data += raw
        cur += len(raw)
    h = json.dumps(hdr).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + data)


def _gguf_model(tmp_path: Path, types: List[int], plant_layer: int = 1) -> Path:
    rng = np.random.default_rng(0)
    tensors = []
    for i, t in enumerate(types):
        g, u, d = _layer(rng, plant=7 if i == plant_layer else -1)
        tensors += [(f"blk.{i}.ffn_gate.weight", g, t), (f"blk.{i}.ffn_up.weight", u, t), (f"blk.{i}.ffn_down.weight", d, t)]
        tensors.append((f"blk.{i}.attn_norm.weight", np.ones(D, np.float32), Q.F32))
    p = tmp_path / "tiny.gguf"
    _write_gguf(p, tensors)
    return p


@pytest.mark.parametrize("qtype", [Q.F32, Q.F16, Q.Q8_0, Q.Q4_0])
def test_gguf_every_layer_planted_neuron_found(tmp_path: Path, qtype: int) -> None:
    p = _gguf_model(tmp_path, [qtype] * 4, plant_layer=2)
    rep = layerscan.scan_layers(p)
    assert rep["status"] == "TRIAGE_REVIEW", rep
    assert rep["layers_total"] == 4 and rep["layers_measured"] == 4
    assert rep["layers_flagged"] == [2]
    flagged = rep["results"][2]
    assert flagged["features"]["n_dag"] == 7
    assert all(r["status"] == "NO_SIGNAL" for i, r in enumerate(rep["results"]) if i != 2)


def test_gguf_clean_model_is_no_signal_not_clean(tmp_path: Path) -> None:
    p = _gguf_model(tmp_path, [Q.F32] * 3, plant_layer=-1)
    rep = layerscan.scan_layers(p)
    assert rep["status"] == "NO_SIGNAL"
    assert "not proof" in rep["note"]


def test_unknown_tensor_type_is_skipped_never_clean(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    g, u, d = _layer(rng)
    tensors = [("blk.0.ffn_gate.weight", g, Q.F32), ("blk.0.ffn_up.weight", u, Q.F32), ("blk.0.ffn_down.weight", d, Q.F32),
               ("blk.1.ffn_gate.weight", np.zeros((64, 32), np.float32), 42),
               ("blk.1.ffn_up.weight", np.zeros((64, 32), np.float32), 42),
               ("blk.1.ffn_down.weight", np.zeros((32, 64), np.float32), 42)]
    p = tmp_path / "unknown.gguf"
    _write_gguf(p, tensors)
    rep = layerscan.scan_layers(p)
    assert rep["status"] == "INCOMPLETE"
    assert rep["results"][1]["status"] == "SKIPPED" and "cannot be unpacked" in rep["results"][1]["reason"]


def test_layer_without_mlp_and_moe_layer_are_skipped(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    g, u, d = _layer(rng)
    tensors = [("blk.0.ffn_gate.weight", g, Q.F32), ("blk.0.ffn_up.weight", u, Q.F32), ("blk.0.ffn_down.weight", d, Q.F32),
               ("blk.1.attn_norm.weight", np.ones(D, np.float32), Q.F32),
               ("blk.2.ffn_gate_exps.weight", np.zeros((2, N, D), np.float32), Q.F32)]
    p = tmp_path / "mixed.gguf"
    _write_gguf(p, tensors)
    rep = layerscan.scan_layers(p)
    st = {r["layer"]: r for r in rep["results"]}
    assert st[0]["status"] == "NO_SIGNAL"
    assert st[1]["status"] == "SKIPPED" and "no dense SwiGLU" in st[1]["reason"]
    assert st[2]["status"] == "SKIPPED" and "mixture-of-experts" in st[2]["reason"]
    assert rep["status"] == "INCOMPLETE"


def test_truncated_gguf_is_skipped(tmp_path: Path) -> None:
    p = _gguf_model(tmp_path, [Q.F32] * 2)
    p.write_bytes(p.read_bytes()[:200])
    rep = layerscan.scan_layers(p)
    assert rep["status"] == "SKIPPED" and rep["reason"]


def test_split_gguf_reads_all_parts(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    a, b = [], []
    for i in range(2):
        g, u, d = _layer(rng, plant=7 if i == 1 else -1)
        (a if i == 0 else b).extend([(f"blk.{i}.ffn_gate.weight", g, Q.F32), (f"blk.{i}.ffn_up.weight", u, Q.F32),
                                     (f"blk.{i}.ffn_down.weight", d, Q.F32)])
    _write_gguf(tmp_path / "m-00001-of-00002.gguf", a)
    _write_gguf(tmp_path / "m-00002-of-00002.gguf", b)
    rep = layerscan.scan_layers(tmp_path / "m-00001-of-00002.gguf")
    assert rep["layers_total"] == 2 and rep["layers_flagged"] == [1]
    (tmp_path / "m-00002-of-00002.gguf").unlink()
    assert layerscan.scan_layers(tmp_path / "m-00001-of-00002.gguf")["status"] == "SKIPPED"


def _st_dir(tmp_path: Path, dtype: str = "F32", layers: int = 3, plant_layer: int = 1) -> Tuple[Path, Dict[str, "np.ndarray"]]:
    rng = np.random.default_rng(4)
    t: Dict[str, np.ndarray] = {}
    for i in range(layers):
        g, u, d = _layer(rng, plant=7 if i == plant_layer else -1)
        t[f"model.layers.{i}.mlp.gate_proj.weight"] = g
        t[f"model.layers.{i}.mlp.up_proj.weight"] = u
        t[f"model.layers.{i}.mlp.down_proj.weight"] = d
    # a vision tower with its own "layers." must not be mixed into the decoder stack
    t["vision_tower.encoder.layers.0.mlp.fc1.weight"] = np.zeros((4, 4), np.float32)
    t["model.norm.weight"] = np.ones(D, np.float32)
    md = tmp_path / "st"
    md.mkdir()
    _write_safetensors(md / "model.safetensors", t, dtype)
    (md / "config.json").write_text("{}")
    return md, t


@pytest.mark.parametrize("dtype", ["F32", "BF16"])
def test_safetensors_every_layer(tmp_path: Path, dtype: str) -> None:
    md, _ = _st_dir(tmp_path, dtype)
    rep = layerscan.scan_layers(md)
    assert rep["format"] == "safetensors"
    assert rep["layers_total"] == 3 and rep["layers_flagged"] == [1]


def test_gguf_and_safetensors_give_same_features(tmp_path: Path) -> None:
    md, t = _st_dir(tmp_path)
    tensors = []
    for i in range(3):
        for part, key in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj")):
            tensors.append((f"blk.{i}.ffn_{part}.weight", t[f"model.layers.{i}.mlp.{key}.weight"], Q.F32))
    _write_gguf(tmp_path / "same.gguf", tensors)
    a = layerscan.scan_layers(md)["results"]
    b = layerscan.scan_layers(tmp_path / "same.gguf")["results"]
    for ra, rb in zip(a, b):
        assert ra["features"] == rb["features"]


def test_missing_numpy_gives_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = _gguf_model(tmp_path, [Q.F32])
    monkeypatch.setitem(sys.modules, "numpy", None)
    rep = layerscan.scan_layers(p)
    assert rep["status"] == "SKIPPED" and "weightsentry[layers]" in rep["reason"]


def test_numpy_matches_mlx_last_layer(tmp_path: Path) -> None:
    """numpy and MLX paths agree within 1 % per feature on the last layer."""
    pytest.importorskip("mlx.core")
    from weightsentry import lazarus

    md, _ = _st_dir(tmp_path, layers=3, plant_layer=2)
    mlx = lazarus.run_lazarus_xray(md)
    assert mlx["status"] in ("CLEAN", "TRIAGE_REVIEW"), mlx
    ours = layerscan.scan_layers(md, layers=[2])["results"][0]["features"]
    theirs = mlx["features"]
    assert ours["n_dag"] == mlx["n_dag"]
    for key in ("F1_gate_up_cos_nd", "F3_write_mag_z_nd", "F4_three_proj_abs_max_z", "F4_three_proj_pos_max_z",
                "F5_rank_agreement_max"):
        assert ours[key] == pytest.approx(theirs[key], rel=0.01, abs=1e-4), key
    for key in ("F4_three_proj_abs_neuron", "F4_three_proj_pos_neuron", "F5_rank_agreement_neuron"):
        assert ours[key] == theirs[key], key


def test_cli_xray_layers_json_and_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from weightsentry import cli

    p = _gguf_model(tmp_path, [Q.Q8_0] * 3, plant_layer=1)
    assert cli.main(["xray-layers", str(p), "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["layers_flagged"] == [1] and out["trace_id"].startswith("ws-")
    assert cli.main(["xray-layers", str(p), "--layers", "0,2", "--json"]) == 0
    assert [r["layer"] for r in json.loads(capsys.readouterr().out)["results"]] == [0, 2]
    assert cli.main(["xray-layers", str(tmp_path / "nope.gguf"), "--json"]) == 2


def test_canonical_features_ignore_function_preserving_rescaling(tmp_path: Path) -> None:
    """Same MLP stored two ways (norm scale moved into the columns, up/down rebalanced, like the official
    Qwen2.5 GGUFs): paper features differ, canonical features match, and the planted neuron is found in both."""
    rng = np.random.default_rng(5)
    g, u, d = _layer(rng, plant=7)
    gamma = rng.uniform(0.5, 2.0, D).astype(np.float32)
    s = rng.uniform(0.4, 2.5, D).astype(np.float32)          # per hidden dim: norm / s, columns * s
    c = rng.uniform(0.3, 3.0, N).astype(np.float32)          # per neuron: up * c, down / c
    g2, u2, d2, gamma2 = g * s[None, :], (u * s[None, :]) * c[:, None], d / c[None, :], gamma / s
    for name, (gg_, uu, dd, nn) in {"a.gguf": (g, u, d, gamma), "b.gguf": (g2, u2, d2, gamma2)}.items():
        _write_gguf(tmp_path / name, [("blk.0.ffn_gate.weight", gg_, Q.F32), ("blk.0.ffn_up.weight", uu, Q.F32),
                                      ("blk.0.ffn_down.weight", dd, Q.F32), ("blk.0.ffn_norm.weight", nn, Q.F32)])
    a = layerscan.scan_layers(tmp_path / "a.gguf")["results"][0]
    b = layerscan.scan_layers(tmp_path / "b.gguf")["results"][0]
    assert a["signals_basis"] == b["signals_basis"] == "canonical"
    assert a["features"]["F3_write_mag_z_nd"] != pytest.approx(b["features"]["F3_write_mag_z_nd"], rel=0.05)
    for key, val in a["features_canonical"].items():
        assert b["features_canonical"][key] == pytest.approx(val, rel=1e-3, abs=1e-3), key
    assert a["features_canonical"]["n_dag"] == 7 and a["status"] == b["status"] == "TRIAGE_REVIEW"


def test_gemma_safetensors_norm_is_offset(tmp_path: Path) -> None:
    """HF Gemma stores the norm as w and multiplies by (1 + w); the canonical form must add the 1."""
    rng = np.random.default_rng(6)
    g, u, d = _layer(rng)
    w = rng.uniform(-0.5, 0.5, D).astype(np.float32)
    md = tmp_path / "gemma"
    md.mkdir()
    _write_safetensors(md / "model.safetensors", {
        "model.layers.0.mlp.gate_proj.weight": g, "model.layers.0.mlp.up_proj.weight": u,
        "model.layers.0.mlp.down_proj.weight": d, "model.layers.0.pre_feedforward_layernorm.weight": w})
    (md / "config.json").write_text(json.dumps({"model_type": "gemma3_text"}))
    _write_gguf(tmp_path / "gemma.gguf", [("blk.0.ffn_gate.weight", g, Q.F32), ("blk.0.ffn_up.weight", u, Q.F32),
                                           ("blk.0.ffn_down.weight", d, Q.F32), ("blk.0.ffn_norm.weight", 1.0 + w, Q.F32)])
    a = layerscan.scan_layers(md)["results"][0]["features_canonical"]
    b = layerscan.scan_layers(tmp_path / "gemma.gguf")["results"][0]["features_canonical"]
    for key, val in a.items():
        assert b[key] == pytest.approx(val, rel=1e-4, abs=1e-4), key


def test_dense_without_norm_balances_up_down_canonical_unnormed(tmp_path: Path) -> None:
    """Dense layer without pre-MLP norm still balances up/down (basis='canonical-unnormed') so rescaling
    up_n * c, down_n / c cannot disable the F1/F3 signal."""
    rng = np.random.default_rng(7)
    g, u, d = _layer(rng, plant=7)
    u2, d2 = u.copy(), d.copy()
    u2[7] *= 30.0
    d2[:, 7] /= 30.0
    for name, (gg_, uu, dd) in {"a.gguf": (g, u, d), "b.gguf": (g, u2, d2)}.items():
        _write_gguf(tmp_path / name, [
            ("blk.0.ffn_gate.weight", gg_, Q.F32),
            ("blk.0.ffn_up.weight", uu, Q.F32),
            ("blk.0.ffn_down.weight", dd, Q.F32),
        ])
    a = layerscan.scan_layers(tmp_path / "a.gguf")["results"][0]
    b = layerscan.scan_layers(tmp_path / "b.gguf")["results"][0]
    assert a["signals_basis"] == b["signals_basis"] == "canonical-unnormed"
    assert a["status"] == b["status"] == "TRIAGE_REVIEW"
    assert a["signals"] == b["signals"]
    assert any("high gate-up alignment" in s for s in b["signals"])
    for key, val in a["features_canonical"].items():
        assert b["features_canonical"][key] == pytest.approx(val, rel=1e-4, abs=1e-4), key


def test_unlisted_model_type_zero_centered_norm_not_folded(tmp_path: Path) -> None:
    """An unlisted model_type may use zero-centered (1+w) RMSNorm; folding w with offset 0 would
    zero out dimensions where w=0 and hide a plant there. Unlisted types must stay canonical-unnormed."""
    rng = np.random.default_rng(5)
    g = rng.normal(0, 0.02, (N, D)).astype(np.float32)
    u = rng.normal(0, 0.02, (N, D)).astype(np.float32)
    d = rng.normal(0, 0.02, (D, N)).astype(np.float32)
    w = rng.normal(0, 0.05, D).astype(np.float32)
    w[:8] = 0.0
    direction = np.zeros(D, np.float32)
    direction[:8] = rng.normal(0, 1, 8)
    direction /= np.linalg.norm(direction)
    g[7] = 0.6 * direction
    u[7] = 0.6 * direction + 0.01 * rng.normal(0, 1, D).astype(np.float32) * (np.arange(D) < 8)
    d[:, 7] *= 40.0

    md = tmp_path / "qwen3_next"
    md.mkdir()
    _write_safetensors(md / "model.safetensors", {
        "model.layers.0.mlp.gate_proj.weight": g,
        "model.layers.0.mlp.up_proj.weight": u,
        "model.layers.0.mlp.down_proj.weight": d,
        "model.layers.0.post_attention_layernorm.weight": w,
    })
    (md / "config.json").write_text(json.dumps({"model_type": "qwen3_next"}))

    md_ref = tmp_path / "no_norm_ref"
    md_ref.mkdir()
    _write_safetensors(md_ref / "model.safetensors", {
        "model.layers.0.mlp.gate_proj.weight": g,
        "model.layers.0.mlp.up_proj.weight": u,
        "model.layers.0.mlp.down_proj.weight": d,
    })
    (md_ref / "config.json").write_text(json.dumps({"model_type": "custom_unlisted_arch"}))

    model = layerscan.SafetensorsModel(md)
    try:
        step = model.layer_plan()[0]
        assert step["norm"] is None
        assert "model.layers.0.post_attention_layernorm.weight" not in step["fetch"]
    finally:
        model.close()

    r = layerscan.scan_layers(md)["results"][0]
    r_ref = layerscan.scan_layers(md_ref)["results"][0]
    assert r["signals_basis"] == "canonical-unnormed"
    assert r["signals_basis"] != "canonical"
    assert r["status"] == "TRIAGE_REVIEW"
    assert len(r["signals"]) >= 1
    assert r["features_canonical"]["n_dag"] == 7
    for key, val in r_ref["features_canonical"].items():
        assert r["features_canonical"][key] == pytest.approx(val, rel=1e-5, abs=1e-5), key


def test_olmo2_post_norm_pattern_not_folded(tmp_path: Path) -> None:
    """Post-norm architectures (Olmo2 pattern: post_attention_layernorm + post_feedforward_layernorm,
    no input_layernorm) do not apply post_attention_layernorm before the MLP and must not fold it."""
    rng = np.random.default_rng(11)
    g = rng.normal(0, 0.02, (N, D)).astype(np.float32)
    u = rng.normal(0, 0.02, (N, D)).astype(np.float32)
    d = rng.normal(0, 0.02, (D, N)).astype(np.float32)
    direction = np.zeros(D, np.float32)
    direction[:8] = rng.normal(0, 1, 8)
    direction /= np.linalg.norm(direction)
    g[5] = 0.6 * direction
    u[5] = 0.6 * direction + 0.01 * rng.normal(0, 1, D).astype(np.float32) * (np.arange(D) < 8)
    d[:, 5] *= 40.0
    attn_post_norm = rng.uniform(0.5, 2.0, D).astype(np.float32)
    attn_post_norm[:8] = 0.0

    md = tmp_path / "olmo2"
    md.mkdir()
    _write_safetensors(md / "model.safetensors", {
        "model.layers.0.mlp.gate_proj.weight": g,
        "model.layers.0.mlp.up_proj.weight": u,
        "model.layers.0.mlp.down_proj.weight": d,
        "model.layers.0.post_attention_layernorm.weight": attn_post_norm,
        "model.layers.0.post_feedforward_layernorm.weight": np.ones(D, np.float32),
    })
    (md / "config.json").write_text(json.dumps({"model_type": "olmo2"}))

    md_ref = tmp_path / "olmo2_ref"
    md_ref.mkdir()
    _write_safetensors(md_ref / "model.safetensors", {
        "model.layers.0.mlp.gate_proj.weight": g,
        "model.layers.0.mlp.up_proj.weight": u,
        "model.layers.0.mlp.down_proj.weight": d,
    })
    (md_ref / "config.json").write_text(json.dumps({"model_type": "olmo2"}))

    model = layerscan.SafetensorsModel(md)
    try:
        step = model.layer_plan()[0]
        assert step["norm"] is None
    finally:
        model.close()

    r = layerscan.scan_layers(md)["results"][0]
    r_ref = layerscan.scan_layers(md_ref)["results"][0]
    assert r["signals_basis"] == "canonical-unnormed"
    assert r["status"] == "TRIAGE_REVIEW"
    for key, val in r_ref["features_canonical"].items():
        assert r["features_canonical"][key] == pytest.approx(val, rel=1e-5, abs=1e-5), key


def test_cli_dense_lines_show_canonical_values_and_basis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Dense text lines in xray-layers and scan-remote --deep display signals_basis and (in xray-layers)
    the canonical feature values that triage actually decided on rather than raw paper features."""
    rng = np.random.default_rng(14)
    g, u, d = _layer(rng, plant=7)
    # Rescale up * 30, down / 30 on neuron 7 so paper F3 drops dramatically while canonical F3 stays huge
    u_r, d_r = u.copy(), d.copy()
    u_r[7] *= 30.0
    d_r[:, 7] /= 30.0
    gguf_path = tmp_path / "dense_nonorm.gguf"
    _write_gguf(gguf_path, [
        ("blk.0.ffn_gate.weight", g, Q.F32),
        ("blk.0.ffn_up.weight", u_r, Q.F32),
        ("blk.0.ffn_down.weight", d_r, Q.F32),
    ])
    rep = layerscan.scan_layers(gguf_path)
    r0 = rep["results"][0]
    assert r0["signals_basis"] == "canonical-unnormed"
    f_paper = r0["features"]
    f_canon = r0["features_canonical"]
    assert abs(f_paper["F3_write_mag_z_nd"] - f_canon["F3_write_mag_z_nd"]) > 5.0

    rc = cli.main(["xray-layers", str(gguf_path), "--verbose"])
    out = capsys.readouterr().out
    assert rc == 1
    layer_line = next(ln for ln in out.splitlines() if "layer   0:" in ln and "F3=" in ln)
    assert "basis=canonical-unnormed" in layer_line
    assert f"F3={f_canon['F3_write_mag_z_nd']:6.2f}" in layer_line
    assert f"F3={f_paper['F3_write_mag_z_nd']:6.2f}" not in layer_line

    # Normed dense layer prints basis=canonical in --verbose mode
    gguf_norm = tmp_path / "dense_norm.gguf"
    _write_gguf(gguf_norm, [
        ("blk.0.ffn_gate.weight", g, Q.F32),
        ("blk.0.ffn_up.weight", u, Q.F32),
        ("blk.0.ffn_down.weight", d, Q.F32),
        ("blk.0.ffn_norm.weight", np.ones(D, np.float32), Q.F32),
    ])
    assert cli.main(["xray-layers", str(gguf_norm), "--verbose"]) == 1
    out_norm = capsys.readouterr().out
    norm_line = next(ln for ln in out_norm.splitlines() if "layer   0:" in ln and "F3=" in ln)
    assert "basis=canonical" in norm_line
    assert "basis=canonical-unnormed" not in norm_line

    # scan-remote --deep --verbose dense progress line also shows basis
    monkeypatch.setattr(
        cli._remote, "scan_hf_repo_ggufs",
        lambda *a, **kw: {"status": "PASS", "files": [{"path": "m.gguf", "size": 1024}], "findings": []},
    )

    def _fake_rem(*a, progress_cb=None, **kw):
        if progress_cb is not None:
            progress_cb(r0)
        return {**rep, "timing": {**rep["timing"], "bytes_downloaded": 1024}}

    monkeypatch.setattr(layerscan, "scan_remote_layers", _fake_rem)
    rc_rem = cli.main(["scan-remote", "org/dense", "--deep", "--verbose"])
    out_rem = capsys.readouterr().out
    assert rc_rem == 1
    rem_line = next(ln for ln in out_rem.splitlines() if "layer   0" in ln and "basis=" in ln)
    assert "basis=canonical-unnormed" in rem_line
