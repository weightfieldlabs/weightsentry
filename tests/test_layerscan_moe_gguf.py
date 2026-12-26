#!/usr/bin/env python3
"""
test_layerscan_moe_gguf.py – GGUF mixture-of-experts layer_plan, moe_rows, bytes_needed, and Xet identity.

Builds tiny GGUF files by hand in tmp_path (no network, no model downloads). Covers separate and fused
routed expert layouts, router/shared/norm handling, unsupported MoE layouts, shape validation, mixed
dense + MoE models, byte budgeting, and Xet byte-identity proofs.

Created: 2026-12-25
Last updated: 2026-12-25
"""

from __future__ import annotations

import hashlib
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("gguf")

from gguf import GGMLQuantizationType as Q  # noqa: E402

from weightsentry import layerscan  # noqa: E402
from weightsentry import moe as _moe  # noqa: E402
from weightsentry import remote as _remote  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from test_layerscan import _write_gguf  # noqa: E402
from test_layerscan_xet import FakeHub  # noqa: E402

E, N, D, NSH = 4, 32, 64, 32  # multiples of 32 for Q8_0


def _moe_arrays(rng: "np.random.Generator") -> Dict[str, "np.ndarray"]:
    """Distinct per-expert/per-neuron arrays so any ordering or gate/up swap error is caught immediately."""
    gate = rng.normal(0.0, 0.2, (E, N, D)).astype(np.float32)
    up = rng.normal(0.0, 0.2, (E, N, D)).astype(np.float32)
    down = rng.normal(0.0, 0.2, (E, D, N)).astype(np.float32)
    # give each expert and half a distinct offset so swaps fail loudly even under Q8_0
    for e in range(E):
        gate[e] += (e + 1) * 0.5
        up[e] -= (e + 1) * 0.5
        down[e] += (e + 1) * 0.25
    router = rng.normal(0.0, 0.1, (E, D)).astype(np.float32)
    sh_gate = rng.normal(0.0, 0.1, (NSH, D)).astype(np.float32)
    sh_up = rng.normal(0.0, 0.1, (NSH, D)).astype(np.float32)
    sh_down = rng.normal(0.0, 0.1, (D, NSH)).astype(np.float32)
    sh_scalar = rng.normal(0.0, 0.1, (D,)).astype(np.float32)
    norm = rng.uniform(0.5, 1.5, (D,)).astype(np.float32)
    probs_b = rng.normal(0.0, 0.05, (E,)).astype(np.float32)
    return {
        "gate": gate, "up": up, "down": down, "router": router,
        "sh_gate": sh_gate, "sh_up": sh_up, "sh_down": sh_down,
        "sh_scalar": sh_scalar, "norm": norm, "probs_b": probs_b,
    }


def _moe_tensors(layer: int, arrs: Dict[str, "np.ndarray"], qtype: int = Q.F32, *,
                 fused: bool = False, with_router: bool = True, with_shared: bool = True,
                 with_norm: bool = True, with_ignored: bool = True) -> List[Tuple[str, "np.ndarray", int]]:
    out: List[Tuple[str, np.ndarray, int]] = []
    if fused:
        # llama.cpp layout: per expert, [0:N] = gate, [N:2N] = up
        gate_up = np.concatenate([arrs["gate"], arrs["up"]], axis=1)
        out.append((f"blk.{layer}.ffn_gate_up_exps.weight", gate_up, qtype))
    else:
        out.append((f"blk.{layer}.ffn_gate_exps.weight", arrs["gate"], qtype))
        out.append((f"blk.{layer}.ffn_up_exps.weight", arrs["up"], qtype))
    out.append((f"blk.{layer}.ffn_down_exps.weight", arrs["down"], qtype))
    if with_router:
        out.append((f"blk.{layer}.ffn_gate_inp.weight", arrs["router"], Q.F32))
    if with_shared:
        out.append((f"blk.{layer}.ffn_gate_shexp.weight", arrs["sh_gate"], qtype))
        out.append((f"blk.{layer}.ffn_up_shexp.weight", arrs["sh_up"], qtype))
        out.append((f"blk.{layer}.ffn_down_shexp.weight", arrs["sh_down"], qtype))
        if with_ignored:
            out.append((f"blk.{layer}.ffn_gate_inp_shexp.weight", arrs["sh_scalar"], Q.F32))
    if with_norm:
        out.append((f"blk.{layer}.ffn_norm.weight", arrs["norm"], Q.F32))
    if with_ignored:
        out.append((f"blk.{layer}.exp_probs_b.bias", arrs["probs_b"], Q.F32))
    return out


def test_plan_separate_exps_router_shared_norm(tmp_path: Path) -> None:
    arrs = _moe_arrays(np.random.default_rng(1))
    tensors = _moe_tensors(0, arrs, Q.Q8_0, with_router=True, with_shared=True, with_norm=True)
    # layer 1: no norm, no router, no shared (e.g. hyper-connection / bare routed MoE)
    tensors += _moe_tensors(1, arrs, Q.Q8_0, with_router=False, with_shared=False, with_norm=False)
    p = tmp_path / "moe.gguf"
    _write_gguf(p, tensors, arch="qwen4exp")

    m = layerscan.open_model(p)
    try:
        plan = m.layer_plan()
        assert len(plan) == 2

        s0 = plan[0]
        assert s0["layer"] == 0 and s0["kind"] == "moe"
        assert (s0["experts"], s0["neurons"], s0["hidden"]) == (E, N, D)
        assert s0["norm"] == "blk.0.ffn_norm.weight"
        assert s0["router"] == "blk.0.ffn_gate_inp.weight"
        assert s0["shared"] == {
            "gate": "blk.0.ffn_gate_shexp.weight",
            "up": "blk.0.ffn_up_shexp.weight",
            "down": "blk.0.ffn_down_shexp.weight",
        }
        assert set(s0["fetch"]) == {
            "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight",
            "blk.0.ffn_norm.weight", "blk.0.ffn_gate_inp.weight",
            "blk.0.ffn_gate_shexp.weight", "blk.0.ffn_up_shexp.weight", "blk.0.ffn_down_shexp.weight",
        }
        # scalar shared-expert gate and router bias must NOT be fetched, but MUST be in identity
        assert "blk.0.ffn_gate_inp_shexp.weight" not in s0["fetch"]
        assert "blk.0.exp_probs_b.bias" not in s0["fetch"]
        assert s0["identity"] == ["blk.0.exp_probs_b.bias", "blk.0.ffn_gate_inp_shexp.weight"]
        assert len(s0["fetch"]) == len(set(s0["fetch"]))

        s1 = plan[1]
        assert s1["layer"] == 1 and s1["kind"] == "moe"
        assert s1["norm"] is None and s1["router"] is None and s1["shared"] is None
        assert set(s1["fetch"]) == {
            "blk.1.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight", "blk.1.ffn_down_exps.weight",
        }
        assert s1["identity"] == ["blk.1.exp_probs_b.bias"]
    finally:
        m.close()

    rep = layerscan.scan_layers(p)
    assert rep["results"][0]["unmeasured"] == ["blk.0.exp_probs_b.bias", "blk.0.ffn_gate_inp_shexp.weight"]
    assert rep["results"][1]["unmeasured"] == ["blk.1.exp_probs_b.bias"]


@pytest.mark.parametrize("qtype", [Q.F32, Q.Q8_0])
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("block", [20, 50])  # 20 straddles 2 experts; 50 > N straddles 3 experts
def test_moe_rows_reproduces_arrays_expert_major_lockstep(tmp_path: Path, qtype: int, fused: bool, block: int) -> None:
    arrs = _moe_arrays(np.random.default_rng(2))
    p = tmp_path / "moe.gguf"
    _write_gguf(p, _moe_tensors(0, arrs, qtype, fused=fused))

    m = layerscan.open_model(p)
    try:
        step = m.layer_plan()[0]
        assert step["kind"] == "moe"
        raw = {name: m.fetch(name) for name in step["fetch"]}

        gate_it, up_it, down_it = m.moe_rows(step, raw, block)

        # expert tensors popped from raw; non-expert tensors remain for the caller
        for name in step["fetch"]:
            if "_exps." in name:
                assert name not in raw
            else:
                assert name in raw

        gate_blocks, up_blocks = [], []
        for bg, bu in zip(gate_it, up_it):
            assert bg.dtype == np.float32 and bu.dtype == np.float32
            assert bg.shape == bu.shape  # lockstep equal block sizes
            assert 1 <= bg.shape[0] <= block and bg.shape[1] == D
            gate_blocks.append(bg)
            up_blocks.append(bu)
        # neither iterator has leftover blocks
        assert list(gate_it) == [] and list(up_it) == []

        down_blocks = []
        for bd in down_it:
            assert bd.dtype == np.float32
            assert 1 <= bd.shape[0] <= block and bd.shape[1] == N
            down_blocks.append(bd)

        got_gate = np.concatenate(gate_blocks, axis=0).reshape(E, N, D)
        got_up = np.concatenate(up_blocks, axis=0).reshape(E, N, D)
        got_down = np.concatenate(down_blocks, axis=0).reshape(E, D, N)

        if qtype == Q.F32:
            np.testing.assert_array_equal(got_gate, arrs["gate"])
            np.testing.assert_array_equal(got_up, arrs["up"])
            np.testing.assert_array_equal(got_down, arrs["down"])
        else:
            np.testing.assert_allclose(got_gate, arrs["gate"], atol=0.05, rtol=0.03)
            np.testing.assert_allclose(got_up, arrs["up"], atol=0.05, rtol=0.03)
            np.testing.assert_allclose(got_down, arrs["down"], atol=0.05, rtol=0.03)
    finally:
        m.close()


def test_moe_rows_errors_and_unknown_type_fail_closed(tmp_path: Path) -> None:
    arrs = _moe_arrays(np.random.default_rng(7))
    p = tmp_path / "err.gguf"
    _write_gguf(p, _moe_tensors(0, arrs, Q.F32))
    m = layerscan.open_model(p)
    try:
        step = m.layer_plan()[0]
        with pytest.raises(layerscan.LayerScanError):
            m.moe_rows(step, {}, 16)
        with pytest.raises(layerscan.LayerScanError):
            m.moe_rows(step, {n: m.fetch(n) for n in step["fetch"]}, 0)
    finally:
        m.close()

    # unknown GGML tensor type in an MoE block -> SKIPPED (INCOMPLETE), never PASS/NO_SIGNAL
    p_unk = tmp_path / "unk_moe.gguf"
    _write_gguf(p_unk, [
        ("blk.0.ffn_gate_exps.weight", np.zeros((E, N, D), np.float32), 42),
        ("blk.0.ffn_up_exps.weight", np.zeros((E, N, D), np.float32), 42),
        ("blk.0.ffn_down_exps.weight", np.zeros((E, D, N), np.float32), 42),
    ])
    rep = layerscan.scan_layers(p_unk)
    assert rep["status"] == "INCOMPLETE"
    assert rep["results"][0]["status"] == "SKIPPED"
    assert "cannot be unpacked" in rep["results"][0]["reason"]


@pytest.mark.parametrize("bad_name,shape", [
    ("blk.0.ffn_gate_chexps.weight", (E, N, D)),
    ("blk.0.ffn_up_chexps.weight", (E, N, D)),
    ("blk.0.ffn_down_chexps.weight", (E, D, N)),
    ("blk.0.ffn_latent_down.weight", (D, 16)),
    ("blk.0.ffn_latent_up.weight", (16, D)),
    ("blk.0.ffn_norm_exps.weight", (E, D)),
])
def test_unsupported_moe_kinds_are_skipped_naming_tensor(tmp_path: Path, bad_name: str, shape: Tuple[int, ...]) -> None:
    arrs = _moe_arrays(np.random.default_rng(3))
    # even when standard exps are also present, an unsupported expert tensor forces SKIPPED
    tensors = _moe_tensors(0, arrs, Q.F32) + [(bad_name, np.zeros(shape, np.float32), Q.F32)]
    p = tmp_path / "unsup.gguf"
    _write_gguf(p, tensors)
    m = layerscan.open_model(p)
    try:
        step = m.layer_plan()[0]
        assert "skip" in step and "fetch" not in step
        assert "mixture-of-experts" in step["skip"]
        assert bad_name in step["skip"]
    finally:
        m.close()


def test_unsupported_moe_only_block_is_skipped_naming_tensor(tmp_path: Path) -> None:
    p = tmp_path / "chexps_only.gguf"
    _write_gguf(p, [("blk.0.ffn_gate_chexps.weight", np.zeros((E, N, D), np.float32), Q.F32)])
    m = layerscan.open_model(p)
    try:
        step = m.layer_plan()[0]
        assert "skip" in step and "fetch" not in step
        assert "blk.0.ffn_gate_chexps.weight" in step["skip"]
    finally:
        m.close()


@pytest.mark.parametrize("case", [
    "gate_up_mismatch", "down_wrong_shape", "router_wrong_shape", "shared_incomplete",
    "shared_wrong_shape", "norm_wrong_shape", "fused_odd_neurons", "fused_and_separate",
    "missing_up", "single_neuron",
])
def test_inconsistent_shapes_are_skipped(tmp_path: Path, case: str) -> None:
    arrs = _moe_arrays(np.random.default_rng(4))
    tensors = _moe_tensors(0, arrs, Q.F32)

    def replace(name: str, arr: "np.ndarray") -> None:
        nonlocal tensors
        tensors = [(n, arr if n == name else a, t) for n, a, t in tensors]

    if case == "gate_up_mismatch":
        replace("blk.0.ffn_up_exps.weight", np.zeros((E, N + 2, D), np.float32))
    elif case == "down_wrong_shape":
        replace("blk.0.ffn_down_exps.weight", np.zeros((E, N, D), np.float32))
    elif case == "router_wrong_shape":
        replace("blk.0.ffn_gate_inp.weight", np.zeros((E + 1, D), np.float32))
    elif case == "shared_incomplete":
        tensors = [x for x in tensors if x[0] != "blk.0.ffn_down_shexp.weight"]
    elif case == "shared_wrong_shape":
        replace("blk.0.ffn_down_shexp.weight", np.zeros((D, NSH + 4), np.float32))
    elif case == "norm_wrong_shape":
        replace("blk.0.ffn_norm.weight", np.zeros((D + 4,), np.float32))
    elif case == "fused_odd_neurons":
        tensors = [
            ("blk.0.ffn_gate_up_exps.weight", np.zeros((E, 2 * N + 1, D), np.float32), Q.F32),
            ("blk.0.ffn_down_exps.weight", np.zeros((E, D, N), np.float32), Q.F32),
        ]
    elif case == "fused_and_separate":
        tensors.append(("blk.0.ffn_gate_up_exps.weight", np.zeros((E, 2 * N, D), np.float32), Q.F32))
    elif case == "missing_up":
        tensors = [x for x in tensors if x[0] != "blk.0.ffn_up_exps.weight"]
    elif case == "single_neuron":
        tensors = [
            ("blk.0.ffn_gate_exps.weight", np.zeros((E, 1, D), np.float32), Q.F32),
            ("blk.0.ffn_up_exps.weight", np.zeros((E, 1, D), np.float32), Q.F32),
            ("blk.0.ffn_down_exps.weight", np.zeros((E, D, 1), np.float32), Q.F32),
        ]

    p = tmp_path / f"{case}.gguf"
    _write_gguf(p, tensors)
    m = layerscan.open_model(p)
    try:
        step = m.layer_plan()[0]
        assert "skip" in step and "fetch" not in step
        assert "mixture-of-experts" in step["skip"]
    finally:
        m.close()


def test_mixed_dense_and_moe_model(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    arrs = _moe_arrays(rng)
    tensors: List[Tuple[str, np.ndarray, int]] = [
        # layer 0: dense SwiGLU
        ("blk.0.ffn_gate.weight", rng.normal(0, 0.02, (N, D)).astype(np.float32), Q.F32),
        ("blk.0.ffn_up.weight", rng.normal(0, 0.02, (N, D)).astype(np.float32), Q.F32),
        ("blk.0.ffn_down.weight", rng.normal(0, 0.02, (D, N)).astype(np.float32), Q.F32),
        ("blk.0.ffn_norm.weight", np.ones(D, np.float32), Q.F32),
    ]
    # layer 1: separate MoE
    tensors += _moe_tensors(1, arrs, Q.F32, fused=False)
    # layer 2: fused MoE
    tensors += _moe_tensors(2, arrs, Q.F32, fused=True)
    # layer 3: skipped (attention only)
    tensors.append(("blk.3.attn_norm.weight", np.ones(D, np.float32), Q.F32))

    p = tmp_path / "mixed.gguf"
    _write_gguf(p, tensors)
    m = layerscan.open_model(p)
    try:
        plan = m.layer_plan()
        assert [s["layer"] for s in plan] == [0, 1, 2, 3]
        assert "kind" not in plan[0] and "names" in plan[0] and "fetch" in plan[0]
        assert plan[1]["kind"] == "moe" and plan[1]["spec"]["layout"] == "separate"
        assert plan[2]["kind"] == "moe" and plan[2]["spec"]["layout"] == "fused"
        assert "skip" in plan[3]
    finally:
        m.close()


def test_bytes_needed_includes_expert_router_shared_norm_and_respects_max_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    arrs = _moe_arrays(np.random.default_rng(6))
    tensors = _moe_tensors(0, arrs, Q.Q8_0, with_router=True, with_shared=True, with_norm=True, with_ignored=True)
    # add a skipped MoE block (chexps) that must contribute 0 bytes
    tensors.append(("blk.1.ffn_gate_chexps.weight", np.zeros((E, N, D), np.float32), Q.F32))
    p = tmp_path / "budget.gguf"
    _write_gguf(p, tensors)

    m = layerscan.open_model(p)
    try:
        step0 = m.layer_plan()[0]
        expected = sum(m.tensors[n][0].nbytes for n in step0["fetch"])
        # explicit component check: 3 Q8_0 exps + 3 Q8_0 shexp + F32 router + F32 norm
        q8_exp = (E * N * D // 32) * 34
        q8_sh = (NSH * D // 32) * 34
        f32_router = E * D * 4
        f32_norm = D * 4
        assert expected == 3 * q8_exp + 3 * q8_sh + f32_router + f32_norm
        assert layerscan.bytes_needed(m) == expected
        assert layerscan.bytes_needed(m, skip={0: "identical"}) == 0
    finally:
        m.close()

    # scan_remote_layers enforces --max-bytes before fetching any MoE weights
    hub = FakeHub()
    monkeypatch.setattr(_remote, "_build_opener", lambda **kw: hub)
    monkeypatch.setattr(layerscan, "READ_CHUNK", 4096)
    blob = p.read_bytes()
    hub.add("someone/moe", "model-Q8_0.gguf", blob)
    rep = layerscan.scan_remote_layers("someone/moe", [("model-Q8_0.gguf", len(blob))], max_bytes=expected - 1)
    assert rep["status"] == "TOO_LARGE"
    assert rep["bytes_needed"] == expected
    assert hub.weight_reads == {}


def _moe_blob(layers_data: Dict[int, Dict[str, "np.ndarray"]], *, qtype: int = Q.Q8_0, arch: str = "qwen4exp",
              fused_layers: Optional[set] = None, drop_router: Optional[set] = None,
              drop_shared: Optional[set] = None) -> bytes:
    rng = np.random.default_rng(17)
    tensors: List[Tuple[str, np.ndarray, int]] = [
        ("token_embd.weight", rng.normal(0, 0.02, (256, D)).astype(np.float32), Q.F32),
    ]
    for i in sorted(layers_data):
        # as in real GGUFs: attention tensors sit between adjacent layers' MLPs (CDC re-syncs across layers)
        attn = rng.normal(0, 0.02, (2, D, D)).astype(np.float32)
        tensors.append((f"blk.{i}.attn_q.weight", attn[0], Q.F32))
        tensors += _moe_tensors(
            i, layers_data[i], qtype,
            fused=i in (fused_layers or set()),
            with_router=i not in (drop_router or set()),
            with_shared=i not in (drop_shared or set()),
            with_norm=True,
        )
        tensors.append((f"blk.{i}.attn_output.weight", attn[1], Q.F32))
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "moe.gguf"
        _write_gguf(p, tensors, arch=arch)
        return p.read_bytes()


@pytest.fixture
def moe_hub(monkeypatch: pytest.MonkeyPatch) -> FakeHub:
    h = FakeHub()
    monkeypatch.setattr(_remote, "_build_opener", lambda **kw: h)
    monkeypatch.setattr(layerscan, "READ_CHUNK", 4096)
    return h


def test_xet_moe_identical_copy_fetches_zero_weights(moe_hub: FakeHub) -> None:
    rng = np.random.default_rng(20)
    data = {i: _moe_arrays(rng) for i in range(3)}
    moe_hub.add("orig/moe-GGUF", "model-Q8_0.gguf", _moe_blob(data))
    # longer metadata shifts every tensor offset, but chunk hashes match
    cand = _moe_blob(data, arch="qwen4exp-" + "x" * 60)
    moe_hub.add("someone/copy", "model-Q8_0.gguf", cand)

    rep = layerscan.scan_remote_layers(
        "someone/copy", [("model-Q8_0.gguf", len(cand))],
        baseline_repo="orig/moe-GGUF", hf_token="hf_test_token",
    )
    assert rep["status"] == "IDENTICAL_TO_BASELINE"
    assert rep["layers_identical"] == 3
    assert moe_hub.weight_reads.get("someone/copy", 0) == 0


@pytest.mark.parametrize("mutate", ["expert", "router", "shared", "norm", "drop_router", "drop_shared", "fused_layout"])
def test_xet_moe_any_changed_fetched_tensor_marks_layer_non_identical(
    moe_hub: FakeHub, monkeypatch: pytest.MonkeyPatch, mutate: str,
) -> None:
    rng = np.random.default_rng(21)
    data = {i: _moe_arrays(rng) for i in range(3)}
    moe_hub.add("orig/moe-GGUF", "model-Q8_0.gguf", _moe_blob(data))

    mod = {i: dict(a) for i, a in data.items()}
    kw: Dict[str, Any] = {"arch": "qwen4exp-mod"}
    if mutate == "expert":
        g = mod[1]["gate"].copy()
        g[2, 5] += 10.0
        mod[1]["gate"] = g
    elif mutate == "router":
        r = mod[1]["router"].copy()
        r[0, 0] += 5.0
        mod[1]["router"] = r
    elif mutate == "shared":
        su = mod[1]["sh_up"].copy()
        su[3, :] += 5.0
        mod[1]["sh_up"] = su
    elif mutate == "norm":
        nm = mod[1]["norm"].copy()
        nm[0] += 5.0
        mod[1]["norm"] = nm
    elif mutate == "drop_router":
        kw["drop_router"] = {1}
    elif mutate == "drop_shared":
        kw["drop_shared"] = {1}
    elif mutate == "fused_layout":
        kw["fused_layers"] = {1}

    cand = _moe_blob(mod, **kw)
    moe_hub.add("someone/mod", "model-Q8_0.gguf", cand)

    # stub moe_layer_result to consume moe_rows and verify remote scan fetches only layer 1
    seen: List[int] = []

    def _fake_moe_result(model: Any, step: Dict[str, Any], raw: Dict[str, bytes]) -> Dict[str, Any]:
        seen.append(step["layer"])
        g_it, u_it, d_it = model.moe_rows(step, raw, 24)
        for _ in zip(g_it, u_it):
            pass
        for _ in d_it:
            pass
        raw.clear()
        return {"status": "NO_SIGNAL", "kind": "moe", "signals": []}

    monkeypatch.setattr(_moe, "moe_layer_result", _fake_moe_result)

    rep = layerscan.scan_remote_layers(
        "someone/mod", [("model-Q8_0.gguf", len(cand))],
        baseline_repo="orig/moe-GGUF", hf_token="hf_test_token",
    )
    by = {r["layer"]: r["status"] for r in rep["results"]}
    layer1 = next(r for r in rep["results"] if r["layer"] == 1)
    # the stubbed single-model scan is quiet; only the weight delta against the baseline can add signals
    expected = "TRIAGE_REVIEW" if mutate in ("expert", "router", "shared", "norm") else "NO_SIGNAL"
    assert by == {0: "IDENTICAL", 1: expected, 2: "IDENTICAL"}, layer1.get("delta")
    assert seen == [1]
    assert rep["layers_identical"] == 2
    assert rep["bytes_needed"] == moe_hub.weight_reads["someone/mod"]
    if layer1.get("delta", {}).get("status") == "COMPARED":
        # the baseline is read for the changed layer only, never for the identical ones
        assert 0 < moe_hub.weight_reads["orig/moe-GGUF"] <= moe_hub.weight_reads["someone/mod"]
    else:
        assert "orig/moe-GGUF" not in moe_hub.weight_reads


@pytest.mark.parametrize("key", ["probs_b", "sh_scalar", "drop_ignored"])
def test_xet_moe_unmeasured_identity_mutation_marks_layer_non_identical(tmp_path: Path, key: str) -> None:
    """Exact per-range content index (not coarse CDC): mutating or dropping unmeasured MoE block tensors
    (exp_probs_b.bias, ffn_gate_inp_shexp.weight) must prevent the layer from being marked IDENTICAL."""
    class ExactIdx:
        def __init__(self, blob: bytes) -> None:
            self.blob = blob

        def terms(self, off: int, n: int) -> Tuple[int, Tuple[str, ...]]:
            return (0, (hashlib.sha256(self.blob[off:off + n]).hexdigest(),))

    rng = np.random.default_rng(22)
    data = {i: _moe_arrays(rng) for i in range(2)}
    base_blob = _moe_blob(data, qtype=Q.F32, arch="qwen4exp")
    p_base = tmp_path / "base.gguf"
    p_base.write_bytes(base_blob)

    if key == "drop_ignored":
        # rebuild layer 1 without exp_probs_b.bias / ffn_gate_inp_shexp.weight
        tensors: List[Tuple[str, np.ndarray, int]] = [
            ("token_embd.weight", np.zeros((256, D), np.float32), Q.F32),
        ]
        tensors += _moe_tensors(0, data[0], Q.F32, with_ignored=True)
        tensors += _moe_tensors(1, data[1], Q.F32, with_ignored=False)
        p_cand = tmp_path / "cand.gguf"
        _write_gguf(p_cand, tensors, arch="qwen4exp-mod")
        cand_blob = p_cand.read_bytes()
    else:
        mod = {i: dict(a) for i, a in data.items()}
        v = mod[1][key].copy()
        v[:] += 50.0
        mod[1][key] = v
        cand_blob = _moe_blob(mod, qtype=Q.F32, arch="qwen4exp-mod")
        p_cand = tmp_path / "cand.gguf"
        p_cand.write_bytes(cand_blob)

    mb = layerscan.open_model(p_base)
    mc = layerscan.open_model(p_cand)
    try:
        same, _ = layerscan.prove_identical_layers(mc, mb, [ExactIdx(cand_blob)], [ExactIdx(base_blob)])
        assert 0 in same
        assert 1 not in same
    finally:
        mb.close()
        mc.close()


@pytest.mark.parametrize("bias_specs", [
    [("blk.0.ffn_gate_exps.bias", (E, N)), ("blk.0.ffn_up_exps.bias", (E, N)),
     ("blk.0.ffn_down_exps.bias", (E, D)), ("blk.0.ffn_gate_inp.bias", (E,))],
    [("blk.0.ffn_gate_exps.bias", (E, N))],
    [("blk.0.ffn_gate_inp.bias", (E,))],
])
def test_gguf_moe_expert_or_router_bias_is_skipped(tmp_path: Path, bias_specs: List[Tuple[str, Tuple[int, ...]]]) -> None:
    arrs = _moe_arrays(np.random.default_rng(31))
    tensors = _moe_tensors(0, arrs, Q.F32, with_norm=False, with_ignored=False)
    for name, shape in bias_specs:
        tensors.append((name, np.full(shape, 100.0, dtype=np.float32), Q.F32))
    p = tmp_path / "gptoss_bias.gguf"
    _write_gguf(p, tensors, arch="gpt-oss")

    rep = layerscan.scan_layers(p)
    assert rep["status"] == "INCOMPLETE"
    r0 = rep["results"][0]
    assert r0["status"] == "SKIPPED"
    assert "mixture-of-experts layout not supported (expert/router biases:" in r0["reason"]
    for name, _ in bias_specs:
        assert name in r0["reason"]


def test_gguf_moe_with_dense_mlp_in_same_block_is_skipped(tmp_path: Path) -> None:
    rng = np.random.default_rng(32)
    arrs = _moe_arrays(rng)
    dg = rng.normal(0, 0.2, (N, D)).astype(np.float32)
    dg[5] *= 40.0
    du = dg.copy()
    dd = rng.normal(0, 0.2, (D, N)).astype(np.float32)
    dd[:, 5] *= 40.0
    tensors = _moe_tensors(0, arrs, Q.F32, with_ignored=False) + [
        ("blk.0.ffn_gate.weight", dg, Q.F32),
        ("blk.0.ffn_up.weight", du, Q.F32),
        ("blk.0.ffn_down.weight", dd, Q.F32),
    ]
    p = tmp_path / "dense_plus_moe.gguf"
    _write_gguf(p, tensors, arch="grok")

    rep = layerscan.scan_layers(p)
    assert rep["status"] == "INCOMPLETE"
    r0 = rep["results"][0]
    assert r0["status"] == "SKIPPED"
    assert r0["reason"] == "mixture-of-experts block also has a dense MLP (not supported)"
