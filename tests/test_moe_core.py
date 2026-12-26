#!/usr/bin/env python3
"""
test_moe_core.py – Unit tests for MoE MLP feature extraction, summarize integration, and CLI rendering.

Uses a fake in-memory layerscan.Model subclass (F32 bytes) to exercise moe.moe_layer_result through
layerscan.iter_layers and layerscan.summarize, without network access or model files.

Created: 2026-12-25
Last updated: 2026-12-25
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import pytest

np = pytest.importorskip("numpy")

from weightsentry import cli, layerscan, moe  # noqa: E402

D = 32   # hidden dimension
N = 48   # neurons per routed expert
E = 8    # routed experts (> 5 so experts.top truncation to 5 is tested)


def _swiglu_mlp(
    rng: "np.random.Generator", n: int = N, d: int = D, plant: int = -1
) -> Tuple["np.ndarray", "np.ndarray", "np.ndarray"]:
    """gate/up [n, d], down [d, n]. plant >= 0 plants a Lazarus-like outlier neuron."""
    g = rng.normal(0, 0.02, (n, d)).astype(np.float32)
    u = rng.normal(0, 0.02, (n, d)).astype(np.float32)
    w_d = rng.normal(0, 0.02, (d, n)).astype(np.float32)
    if plant >= 0:
        direction = rng.normal(0, 1, d).astype(np.float32)
        direction /= np.linalg.norm(direction)
        g[plant] = 0.6 * direction
        u[plant] = 0.6 * direction + rng.normal(0, 0.01, d).astype(np.float32)
        w_d[:, plant] *= 40.0
    return g, u, w_d


def _moe_weights(
    rng: "np.random.Generator",
    experts: int = E,
    neurons: int = N,
    hidden: int = D,
    plant_expert: int = -1,
    plant_neuron: int = 7,
) -> Tuple["np.ndarray", "np.ndarray", "np.ndarray"]:
    """Stacked expert-major gate [E, N, D], up [E, N, D], down [E, D, N]."""
    gs, us, ds = [], [], []
    for e in range(experts):
        g, u, w_d = _swiglu_mlp(rng, n=neurons, d=hidden, plant=plant_neuron if e == plant_expert else -1)
        gs.append(g)
        us.append(u)
        ds.append(w_d)
    return np.stack(gs, axis=0), np.stack(us, axis=0), np.stack(ds, axis=0)


class FakeMoEModel(layerscan.Model):
    """In-memory F32 Model supporting dense, MoE, and skipped steps with configurable block sizes."""

    fmt = "fake"

    def __init__(
        self,
        arrays: Dict[str, "np.ndarray"],
        plan: List[Dict[str, Any]],
        *,
        row_block: Optional[int] = None,
        norm_offset: float = 0.0,
        companions: Optional[Dict[str, List[str]]] = None,
        gate_row_delta: int = 0,
        up_row_delta: int = 0,
        down_row_delta: int = 0,
    ) -> None:
        super().__init__()
        self.meta = {"architecture": "fake_moe"}
        self.norm_offset = norm_offset
        self._plan = plan
        self._row_block = row_block
        self._companions = companions or {}
        self._gate_row_delta = gate_row_delta
        self._up_row_delta = up_row_delta
        self._down_row_delta = down_row_delta
        for name, arr in arrays.items():
            raw_bytes = np.ascontiguousarray(arr, dtype="<f4").tobytes()
            info = layerscan.TensorInfo(name, tuple(arr.shape), "F32", 0, len(raw_bytes))
            self.tensors[name] = (info, lambda off, ln, b=raw_bytes: b[off:off + ln])

    def fetch_names(self, name: str) -> List[str]:
        return [name] + list(self._companions.get(name, []))

    def decode(self, name: str, raw: bytes) -> Any:
        shape = self.tensors[name][0].shape
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()

    def decode_rows(self, name: str, buf: bytes, block: int) -> Iterator[Any]:
        step_blk = self._row_block or block
        arr = self.decode(name, buf)
        flat = arr.reshape(-1, arr.shape[-1])
        for r0 in range(0, flat.shape[0], step_blk):
            yield flat[r0:r0 + step_blk]

    def moe_rows(
        self, step: Dict[str, Any], raw: Dict[str, bytes], block: int
    ) -> Tuple[Iterator[Any], Iterator[Any], Iterator[Any]]:
        spec = step["spec"]
        g_name, u_name, d_name = spec["gate"], spec["up"], spec["down"]
        step_blk = self._row_block or block

        def _iter_adjusted(name: str, delta: int) -> Iterator[Any]:
            rows = list(self.rows(name, raw, step_blk))
            if delta == 0:
                yield from rows
                return
            flat = np.concatenate(rows, axis=0)
            if delta < 0:
                flat = flat[:max(0, flat.shape[0] + delta)]
            else:
                pad = np.zeros((delta, flat.shape[1]), dtype=np.float32)
                flat = np.concatenate([flat, pad], axis=0)
            for r0 in range(0, flat.shape[0], step_blk):
                yield flat[r0:r0 + step_blk]

        g_it = _iter_adjusted(g_name, self._gate_row_delta)
        u_it = _iter_adjusted(u_name, self._up_row_delta)
        d_it = _iter_adjusted(d_name, self._down_row_delta)
        return g_it, u_it, d_it

    def layer_plan(self) -> List[Dict[str, Any]]:
        return list(self._plan)


def _build_three_layer_fixture(
    seed: int = 0,
    *,
    plant_expert: int = -1,
    plant_neuron: int = 7,
    with_norm: bool = False,
    with_router: bool = True,
    router_outlier_expert: int = -1,
    with_shared: bool = False,
    plant_shared: int = -1,
    include_skipped: bool = True,
    row_block: Optional[int] = None,
    norm_offset: float = 0.0,
    gate_row_delta: int = 0,
    up_row_delta: int = 0,
    down_row_delta: int = 0,
) -> Tuple[FakeMoEModel, Dict[str, "np.ndarray"]]:
    """Build a 3-step fixture: layer 0 dense, layer 1 MoE, optional layer 2 skipped."""
    rng = np.random.default_rng(seed)
    arrays: Dict[str, np.ndarray] = {}

    # Layer 0: dense SwiGLU
    dg, du, dd = _swiglu_mlp(rng, n=N, d=D, plant=-1)
    arrays["l0.gate"] = dg
    arrays["l0.up"] = du
    arrays["l0.down"] = dd
    dense_step: Dict[str, Any] = {
        "layer": 0,
        "names": {"gate": "l0.gate", "up": "l0.up", "down": "l0.down"},
        "norm": None,
        "fetch": ["l0.gate", "l0.up", "l0.down"],
    }

    # Layer 1: MoE
    mg, mu, md = _moe_weights(rng, experts=E, neurons=N, hidden=D, plant_expert=plant_expert, plant_neuron=plant_neuron)
    arrays["l1.gate"] = mg
    arrays["l1.up"] = mu
    arrays["l1.down"] = md
    fetch = ["l1.gate", "l1.up", "l1.down"]

    norm_name: Optional[str] = None
    if with_norm:
        norm_name = "l1.norm"
        arrays[norm_name] = rng.uniform(0.5, 2.0, D).astype(np.float32) - norm_offset
        fetch.append(norm_name)

    router_name: Optional[str] = None
    if with_router:
        router_name = "l1.router"
        rtr = rng.normal(0, 0.05, (E, D)).astype(np.float32)
        if router_outlier_expert >= 0:
            rtr[router_outlier_expert] *= 25.0
        arrays[router_name] = rtr
        fetch.append(router_name)

    shared_spec: Optional[Dict[str, str]] = None
    if with_shared:
        sg, su, sd = _swiglu_mlp(rng, n=N, d=D, plant=plant_shared)
        arrays["l1.sh_gate"] = sg
        arrays["l1.sh_up"] = su
        arrays["l1.sh_down"] = sd
        shared_spec = {"gate": "l1.sh_gate", "up": "l1.sh_up", "down": "l1.sh_down"}
        fetch.extend(["l1.sh_gate", "l1.sh_up", "l1.sh_down"])

    moe_step: Dict[str, Any] = {
        "layer": 1,
        "kind": "moe",
        "experts": E,
        "neurons": N,
        "hidden": D,
        "norm": norm_name,
        "router": router_name,
        "shared": shared_spec,
        "fetch": fetch,
        "spec": {"gate": "l1.gate", "up": "l1.up", "down": "l1.down"},
    }

    plan: List[Dict[str, Any]] = [dense_step, moe_step]
    if include_skipped:
        plan.append({"layer": 2, "skip": "non-SwiGLU test layer"})

    model = FakeMoEModel(
        arrays,
        plan,
        row_block=row_block,
        norm_offset=norm_offset,
        gate_row_delta=gate_row_delta,
        up_row_delta=up_row_delta,
        down_row_delta=down_row_delta,
    )
    return model, arrays


def _run_model(model: FakeMoEModel) -> Dict[str, Any]:
    t0 = time.perf_counter()
    stats: Dict[str, Any] = {}
    results = list(layerscan.iter_layers(model, stats=stats))
    return layerscan.summarize(model, results, stats, t0)


def test_planted_expert_flagged_and_pooled_n_dag_expert() -> None:
    target_expert, target_neuron = 5, 11
    model, arrays = _build_three_layer_fixture(
        seed=10, plant_expert=target_expert, plant_neuron=target_neuron, include_skipped=True
    )
    rep = _run_model(model)

    assert rep["status"] == "TRIAGE_REVIEW"
    assert rep["layers_total"] == 3
    assert rep["layers_measured"] == 2
    assert rep["layers_moe"] == 1
    assert rep["layers_flagged"] == [1]
    assert rep["experts_flagged"] == [{"layer": 1, "expert": target_expert}]

    r_dense, r_moe, r_skip = rep["results"]
    assert r_dense["status"] == "NO_SIGNAL"
    assert r_skip["status"] == "SKIPPED"
    assert r_moe["status"] == "TRIAGE_REVIEW"
    assert r_moe["kind"] == "moe"
    assert r_moe["signals_basis"] == "canonical-unnormed"
    assert r_moe["expert_basis"] == "dense-thresholds+sibling-outlier"
    assert r_moe["tests"] == {"experts": E, "rules": 2, "pooled": 1, "shared": 0}
    assert r_moe["features"]["n_dag_expert"] == target_expert
    assert r_moe["features"]["n_dag"] == target_expert * N + target_neuron
    assert r_moe["features"]["F4_three_proj_pos_expert"] == target_expert

    # Pooled signals come first and mention the expert; expert signals follow with "expert <e>:"
    sigs = r_moe["signals"]
    assert sigs and not sigs[0].startswith("expert ")
    assert f"at expert {target_expert} neuron {target_neuron}" in sigs[0]
    exp_sigs = [s for s in sigs if s.startswith(f"expert {target_expert}: ")]
    assert exp_sigs
    assert sigs.index(exp_sigs[0]) > 0

    # experts.flagged contains only target_expert, and experts.top is capped at 5
    assert [fe["expert"] for fe in r_moe["experts"]["flagged"]] == [target_expert]
    assert r_moe["experts"]["over_dense_thresholds_count"] >= 1
    assert any(oe["expert"] == target_expert and oe["confirmed"] for oe in r_moe["experts"]["over_dense_thresholds"])
    assert len(r_moe["experts"]["top"]) == 5
    assert r_moe["experts"]["top"][0]["expert"] == target_expert
    top_f4 = [t["F4_three_proj_pos_max_z"] for t in r_moe["experts"]["top"]]
    assert top_f4 == sorted(top_f4, reverse=True)

    # Per-expert features match canonical_mlp(..., ones) (up/down balanced even without norm)
    expected = layerscan.swiglu_features(
        *layerscan.canonical_mlp(
            arrays["l1.gate"][target_expert],
            arrays["l1.up"][target_expert],
            arrays["l1.down"][target_expert],
            np.ones(D, dtype=np.float32),
        )
    )
    for key, val in expected.items():
        assert r_moe["experts"]["flagged"][0]["features"][key] == pytest.approx(val, rel=1e-4, abs=1e-4), key


def test_all_random_experts_no_signal() -> None:
    model, _ = _build_three_layer_fixture(seed=20, plant_expert=-1, include_skipped=False)
    rep = _run_model(model)

    assert rep["status"] == "NO_SIGNAL"
    assert rep["layers_moe"] == 1
    assert rep["layers_flagged"] == []
    assert rep["experts_flagged"] == []
    r_moe = rep["results"][1]
    assert r_moe["status"] == "NO_SIGNAL"
    assert r_moe["signals"] == []
    assert r_moe["unmeasured"] == []
    assert r_moe["experts"]["flagged"] == []
    assert len(r_moe["experts"]["top"]) == 5


def test_per_expert_features_equal_swiglu_features_for_every_expert() -> None:
    rng = np.random.default_rng(25)
    # Use 4 experts (<= 5) so every expert appears in experts.top, and plant two experts so flagged is checked too.
    e_small = 4
    mg, mu, md = _moe_weights(rng, experts=e_small, neurons=N, hidden=D, plant_expert=2, plant_neuron=9)
    arrays = {"g": mg, "u": mu, "d": md}
    step = {
        "layer": 0, "kind": "moe", "experts": e_small, "neurons": N, "hidden": D,
        "norm": None, "router": None, "shared": None,
        "fetch": ["g", "u", "d"], "spec": {"gate": "g", "up": "u", "down": "d"},
    }
    model = FakeMoEModel(arrays, [step])
    raw = {n: model.fetch(n) for n in step["fetch"]}
    res = moe.moe_layer_result(model, step, raw)

    by_expert = {item["expert"]: item for item in res["experts"]["top"]}
    assert set(by_expert) == set(range(e_small))
    ones = np.ones(D, dtype=np.float32)
    for e_idx in range(e_small):
        ref = layerscan.swiglu_features(*layerscan.canonical_mlp(mg[e_idx], mu[e_idx], md[e_idx], ones))
        assert by_expert[e_idx]["F4_three_proj_pos_max_z"] == pytest.approx(ref["F4_three_proj_pos_max_z"], abs=1e-4)
        assert by_expert[e_idx]["F3_write_mag_z_nd"] == pytest.approx(ref["F3_write_mag_z_nd"], abs=1e-4)
        assert by_expert[e_idx]["F1_gate_up_cos_nd"] == pytest.approx(ref["F1_gate_up_cos_nd"], abs=1e-4)
    ref2 = layerscan.swiglu_features(*layerscan.canonical_mlp(mg[2], mu[2], md[2], ones))
    for k, v in ref2.items():
        assert res["experts"]["flagged"][0]["features"][k] == pytest.approx(v, rel=1e-4, abs=1e-4), k
    assert res["expert_basis"] == "dense-thresholds-only (E<8)"
    assert res["experts"]["flagged"][0]["sibling_z"] is None
    assert res["tests"] == {"experts": e_small, "rules": 2, "pooled": 1, "shared": 0}


def test_heavy_tail_null_e64_multi_seed_rate_and_bounds() -> None:
    """Multi-seed null test (40 seeds, E=64, N=128, D=32, heavy-tailed Student-t df=5 weights,
    0.3 gate/up correlation, log-normal expert scale spread, no plant, calibrated sibling threshold 5.0):
    measures the empirical null-model rate and checks documented upper bounds rather than relying
    on a single cherry-picked seed. Also verifies a single planted expert in the same setup still
    triggers confirmed TRIAGE_REVIEW."""
    assert moe.SIBLING_OUTLIER_Z == 5.0
    assert moe.MOE_F1_COS_THRESHOLD == 0.82
    assert moe.MOE_F4_COS_THRESHOLD == 0.82
    e_cnt, n_cnt, d_cnt = 64, 128, 32
    n_seeds = 40
    over_dense_layers = 0
    confirmed_layers = 0
    pooled_only_layers = 0
    review_layers = 0
    no_signal_with_over_dense = 0

    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        scales = np.exp(rng.normal(0.0, 0.25, (e_cnt, 1, 1))).astype(np.float32)
        mg = (rng.standard_t(5, (e_cnt, n_cnt, d_cnt)).astype(np.float32) * 0.02) * scales
        mu = ((rng.standard_t(5, (e_cnt, n_cnt, d_cnt)).astype(np.float32) * 0.02) + 0.3 * (mg / scales)) * scales
        md = (rng.standard_t(5, (e_cnt, d_cnt, n_cnt)).astype(np.float32) * 0.02) * scales

        step = {
            "layer": 0, "kind": "moe", "experts": e_cnt, "neurons": n_cnt, "hidden": d_cnt,
            "norm": None, "router": None, "shared": None,
            "fetch": ["g", "u", "d"], "spec": {"gate": "g", "up": "u", "down": "d"},
        }
        model = FakeMoEModel({"g": mg, "u": mu, "d": md}, [step])
        r0 = moe.moe_layer_result(model, step, {n: model.fetch(n) for n in step["fetch"]})

        assert r0["tests"] == {"experts": e_cnt, "rules": 2, "pooled": 1, "shared": 0}
        assert r0["expert_basis"] == "dense-thresholds+sibling-outlier"
        od_cnt = r0["experts"]["over_dense_thresholds_count"]
        assert len(r0["experts"]["over_dense_thresholds"]) == od_cnt
        has_conf = bool(r0["experts"]["flagged"])
        if od_cnt > 0:
            over_dense_layers += 1
        if has_conf:
            confirmed_layers += 1
        if r0["status"] == "TRIAGE_REVIEW":
            review_layers += 1
            if not has_conf:
                pooled_only_layers += 1
                assert r0["pooled_unconfirmed"] is True
        elif od_cnt > 0:
            no_signal_with_over_dense += 1
            assert all(not entry["confirmed"] for entry in r0["experts"]["over_dense_thresholds"])

    # Heavy-tail null genuinely triggers raw dense thresholds often (measured 16/40 = 40.0%)
    assert over_dense_layers >= 10
    # Calibrated MoE cosine + sibling confirmation substantially reduces false alarms relative to raw dense hits:
    # measured on seeds 0..39: 2/40 (5.0%) confirmed, 1/40 (2.5%) pooled-only, 3/40 (7.5%) TRIAGE_REVIEW.
    assert no_signal_with_over_dense >= 5
    assert confirmed_layers < over_dense_layers
    assert confirmed_layers <= 4   # calibrated upper bound: <= 10% sibling-confirmed layers
    assert review_layers <= 6      # calibrated upper bound: <= 15% total TRIAGE_REVIEW layers
    assert review_layers == confirmed_layers + pooled_only_layers
    assert "91 layers" in layerscan.TRIAGE_NOTE and "7 official MoE" in layerscan.TRIAGE_NOTE

    # Single-expert plant in the same heavy-tail E=64 setup must still trigger confirmed TRIAGE_REVIEW
    rng_p = np.random.default_rng(1)
    scales_p = np.exp(rng_p.normal(0.0, 0.25, (e_cnt, 1, 1))).astype(np.float32)
    mg_p = (rng_p.standard_t(5, (e_cnt, n_cnt, d_cnt)).astype(np.float32) * 0.02) * scales_p
    mu_p = ((rng_p.standard_t(5, (e_cnt, n_cnt, d_cnt)).astype(np.float32) * 0.02) + 0.3 * (mg_p / scales_p)) * scales_p
    md_p = (rng_p.standard_t(5, (e_cnt, d_cnt, n_cnt)).astype(np.float32) * 0.02) * scales_p
    direction = rng_p.normal(0, 1, d_cnt).astype(np.float32)
    direction /= np.linalg.norm(direction)
    mg_p[7, 13] = 0.6 * direction
    mu_p[7, 13] = 0.6 * direction + rng_p.normal(0, 0.01, d_cnt).astype(np.float32)
    md_p[7, :, 13] *= 40.0
    step_p = {
        "layer": 0, "kind": "moe", "experts": e_cnt, "neurons": n_cnt, "hidden": d_cnt,
        "norm": None, "router": None, "shared": None,
        "fetch": ["g", "u", "d"], "spec": {"gate": "g", "up": "u", "down": "d"},
    }
    m_p = FakeMoEModel({"g": mg_p, "u": mu_p, "d": md_p}, [step_p])
    r_p = moe.moe_layer_result(m_p, step_p, {n: m_p.fetch(n) for n in step_p["fetch"]})
    assert r_p["status"] == "TRIAGE_REVIEW"
    assert any(ef["expert"] == 7 for ef in r_p["experts"]["flagged"])
    # Confirmed pooled expert must NOT be marked unconfirmed
    assert r_p["pooled_unconfirmed"] is False
    pooled_sigs = [s for s in r_p["signals"] if s.startswith("pooled (")]
    assert pooled_sigs
    assert all(s.startswith("pooled (dense rule on most extreme expert): ") for s in pooled_sigs)
    assert all("no sibling confirmation" not in s for s in r_p["signals"])


def test_pooled_standardized_ignores_expert_scale_spread() -> None:
    """Scaling one entire expert by 10x without planting an outlier neuron must not trigger pooled signals."""
    e_cnt, n_cnt, d_cnt = 16, 64, 32
    rng = np.random.default_rng(77)
    mg, mu, md = _moe_weights(rng, experts=e_cnt, neurons=n_cnt, hidden=d_cnt, plant_expert=-1)
    # Uniformly scale expert 0 (and align its gate/up moderately) without any outlier neuron inside expert 0
    mg[0] *= 10.0
    mu[0] = mg[0] * 0.8 + rng.normal(0, 0.05, (n_cnt, d_cnt)).astype(np.float32)
    md[0] *= 10.0

    step = {
        "layer": 0, "kind": "moe", "experts": e_cnt, "neurons": n_cnt, "hidden": d_cnt,
        "norm": None, "router": None, "shared": None,
        "fetch": ["g", "u", "d"], "spec": {"gate": "g", "up": "u", "down": "d"},
    }
    model = FakeMoEModel({"g": mg, "u": mu, "d": md}, [step])
    r0 = _run_model(model)["results"][0]
    # the pooled stage stays quiet; the calibrated expert-scale signal names the rescaled expert instead
    assert not any(s.startswith("pooled") for s in r0["signals"])
    assert r0["pooled_unconfirmed"] is False
    assert [f["expert"] for f in r0["experts"]["flagged"]] == [0]
    assert len(r0["signals"]) == 1 and r0["signals"][0].startswith("expert 0 weights are")
    assert r0["status"] == "TRIAGE_REVIEW"


def test_pooled_unconfirmed_sets_triage_review_and_marks_flag() -> None:
    """The per-expert standardized pool acts as a fail-closed safety net and can raise
    TRIAGE_REVIEW on its own even when the winning expert is not sibling-confirmed, marking
    pooled_unconfirmed=True and labeling the signal explicitly."""
    e_cnt, n_cnt, d_cnt = 64, 128, 32
    rng = np.random.default_rng(31)
    scales = np.exp(rng.normal(0.0, 0.25, (e_cnt, 1, 1))).astype(np.float32)
    mg = (rng.standard_t(5, (e_cnt, n_cnt, d_cnt)).astype(np.float32) * 0.02) * scales
    mu = ((rng.standard_t(5, (e_cnt, n_cnt, d_cnt)).astype(np.float32) * 0.02) + 0.3 * (mg / scales)) * scales
    md = (rng.standard_t(5, (e_cnt, d_cnt, n_cnt)).astype(np.float32) * 0.02) * scales

    step = {
        "layer": 0, "kind": "moe", "experts": e_cnt, "neurons": n_cnt, "hidden": d_cnt,
        "norm": None, "router": None, "shared": None,
        "fetch": ["g", "u", "d"], "spec": {"gate": "g", "up": "u", "down": "d"},
    }
    model = FakeMoEModel({"g": mg, "u": mu, "d": md}, [step])
    r0 = _run_model(model)["results"][0]

    assert r0["experts"]["flagged"] == []
    assert r0["status"] == "TRIAGE_REVIEW"
    assert r0["pooled_unconfirmed"] is True
    assert r0["signals"]
    assert all("dense rule on most extreme expert, no sibling confirmation" in s for s in r0["signals"])
    assert "without sibling confirmation" in layerscan.TRIAGE_NOTE


def test_planted_half_experts_caught_by_pool_safety_net() -> None:
    """Pooled safety net: planting the same outlier neuron in E/2 experts inflates the sibling MAD
    so the sibling stage confirms no expert, yet the pooled safety net still raises TRIAGE_REVIEW."""
    e_cnt, n_cnt, d_cnt = 16, 64, 32
    rng = np.random.default_rng(202)
    mg, mu, md = _moe_weights(rng, experts=e_cnt, neurons=n_cnt, hidden=d_cnt, plant_expert=-1)
    direction = rng.normal(0, 1, d_cnt).astype(np.float32)
    direction /= np.linalg.norm(direction)
    for e_idx in range(e_cnt // 2):
        mg[e_idx, 5] = 0.6 * direction
        mu[e_idx, 5] = 0.6 * direction + rng.normal(0, 0.01, d_cnt).astype(np.float32)
        md[e_idx, :, 5] *= 40.0

    step = {
        "layer": 0, "kind": "moe", "experts": e_cnt, "neurons": n_cnt, "hidden": d_cnt,
        "norm": None, "router": None, "shared": None,
        "fetch": ["g", "u", "d"], "spec": {"gate": "g", "up": "u", "down": "d"},
    }
    model = FakeMoEModel({"g": mg, "u": mu, "d": md}, [step])
    rep = _run_model(model)
    r0 = rep["results"][0]

    assert r0["experts"]["over_dense_thresholds_count"] >= e_cnt // 2
    assert r0["experts"]["flagged"] == []
    assert r0["status"] == "TRIAGE_REVIEW"
    assert rep["status"] == "TRIAGE_REVIEW"
    assert r0["pooled_unconfirmed"] is True
    assert any("no sibling confirmation" in s for s in r0["signals"])


def test_moe_without_norm_is_invariant_under_up_down_rescaling() -> None:
    """Without a pre-MLP norm, up/down balancing still runs (gamma=1, basis='canonical-unnormed') so a
    function-preserving per-neuron rescale (up*c, down/c) cannot disable the F1/F3 signal."""
    rng = np.random.default_rng(33)
    mg, mu, md = _moe_weights(rng, experts=E, neurons=N, hidden=D, plant_expert=2, plant_neuron=7)
    mu2 = mu.copy()
    md2 = md.copy()
    mu2[2, 7] *= 30.0
    md2[2, :, 7] /= 30.0

    def _eval(g: Any, u: Any, w_d: Any) -> Dict[str, Any]:
        step = {
            "layer": 0, "kind": "moe", "experts": E, "neurons": N, "hidden": D,
            "norm": None, "router": None, "shared": None,
            "fetch": ["g", "u", "d"], "spec": {"gate": "g", "up": "u", "down": "d"},
        }
        m = FakeMoEModel({"g": g, "u": u, "d": w_d}, [step])
        raw = {name: m.fetch(name) for name in step["fetch"]}
        return moe.moe_layer_result(m, step, raw)

    ra = _eval(mg, mu, md)
    rb = _eval(mg, mu2, md2)
    assert ra["signals_basis"] == rb["signals_basis"] == "canonical-unnormed"
    assert ra["status"] == rb["status"] == "TRIAGE_REVIEW"
    assert ra["signals"] == rb["signals"]
    assert any("high gate-up alignment" in s for s in rb["signals"])
    for key, val in ra["features_canonical"].items():
        assert rb["features_canonical"][key] == pytest.approx(val, rel=1e-4, abs=1e-4), key


def test_canonical_features_invariant_under_rescaling() -> None:
    rng = np.random.default_rng(30)
    mg, mu, md = _moe_weights(rng, experts=E, neurons=N, hidden=D, plant_expert=3, plant_neuron=5)
    gamma = rng.uniform(0.5, 2.0, D).astype(np.float32)

    # Function-preserving rescaling: norm / s, gate/up columns * s; per-expert per-neuron up * c, down / c
    s = rng.uniform(0.4, 2.5, D).astype(np.float32)
    c = rng.uniform(0.3, 3.0, (E, N)).astype(np.float32)
    mg2 = mg * s[None, None, :]
    mu2 = (mu * s[None, None, :]) * c[:, :, None]
    md2 = md / c[:, None, :]
    gamma2 = gamma / s

    def _eval(g: Any, u: Any, w_d: Any, nm: Any, norm_offset: float = 0.0) -> Dict[str, Any]:
        step = {
            "layer": 0, "kind": "moe", "experts": E, "neurons": N, "hidden": D,
            "norm": "norm", "router": None, "shared": None,
            "fetch": ["g", "u", "d", "norm"], "spec": {"gate": "g", "up": "u", "down": "d"},
        }
        m = FakeMoEModel({"g": g, "u": u, "d": w_d, "norm": nm - norm_offset}, [step], norm_offset=norm_offset)
        raw = {name: m.fetch(name) for name in step["fetch"]}
        return moe.moe_layer_result(m, step, raw)

    ra = _eval(mg, mu, md, gamma)
    rb = _eval(mg2, mu2, md2, gamma2)
    rc = _eval(mg2, mu2, md2, gamma2, norm_offset=1.0)

    assert ra["signals_basis"] == rb["signals_basis"] == rc["signals_basis"] == "canonical"
    assert ra["status"] == rb["status"] == rc["status"] == "TRIAGE_REVIEW"
    # Paper features change under rescaling
    assert ra["features"]["F3_write_mag_z_nd"] != pytest.approx(rb["features"]["F3_write_mag_z_nd"], rel=0.05)
    # Pooled canonical features, flagged expert features, and top experts stay invariant
    for key, val in ra["features_canonical"].items():
        assert rb["features_canonical"][key] == pytest.approx(val, rel=1e-3, abs=1e-3), key
        assert rc["features_canonical"][key] == pytest.approx(val, rel=1e-3, abs=1e-3), key
    assert [x["expert"] for x in ra["experts"]["flagged"]] == [3]
    assert [x["expert"] for x in rb["experts"]["flagged"]] == [3]
    for key, val in ra["experts"]["flagged"][0]["features"].items():
        assert rb["experts"]["flagged"][0]["features"][key] == pytest.approx(val, rel=1e-3, abs=1e-3), key


def test_straddling_block_size_matches_big_block() -> None:
    # Block size 13 divides neither N=48 nor D=32, forcing straddling across expert boundaries.
    m_small, _ = _build_three_layer_fixture(
        seed=40, plant_expert=4, plant_neuron=17, with_norm=True, with_router=True, with_shared=True,
        include_skipped=False, row_block=13,
    )
    m_big, _ = _build_three_layer_fixture(
        seed=40, plant_expert=4, plant_neuron=17, with_norm=True, with_router=True, with_shared=True,
        include_skipped=False, row_block=4096,
    )
    r_small = _run_model(m_small)["results"][1]
    r_big = _run_model(m_big)["results"][1]

    for key in ("status", "kind", "features", "features_canonical", "signals_basis", "expert_basis",
                "tests", "signals", "pooled_unconfirmed", "experts", "router", "shared_expert", "unmeasured"):
        assert r_small[key] == r_big[key], key


@pytest.mark.parametrize(
    "deltas",
    [
        {"gate_row_delta": -3, "up_row_delta": -3},
        {"gate_row_delta": 5, "up_row_delta": 5},
        {"gate_row_delta": -1, "up_row_delta": 0},
        {"down_row_delta": -4},
        {"down_row_delta": 7},
    ],
)
def test_wrong_row_count_is_skipped_and_overall_incomplete(deltas: Dict[str, int]) -> None:
    model, _ = _build_three_layer_fixture(seed=50, plant_expert=-1, include_skipped=False, **deltas)
    rep = _run_model(model)

    assert rep["status"] == "INCOMPLETE"
    assert rep["layers_measured"] == 1
    assert rep["layers_moe"] == 0
    r_moe = rep["results"][1]
    assert r_moe["status"] == "SKIPPED"
    assert r_moe["reason"]


def test_planted_shared_expert_produces_shared_signal() -> None:
    model, _ = _build_three_layer_fixture(
        seed=60, plant_expert=-1, with_norm=True, with_shared=True, plant_shared=9, include_skipped=False
    )
    rep = _run_model(model)

    assert rep["status"] == "TRIAGE_REVIEW"
    assert rep["layers_flagged"] == [1]
    assert rep["experts_flagged"] == []
    r_moe = rep["results"][1]
    assert r_moe["tests"] == {"experts": E, "rules": 2, "pooled": 1, "shared": 1}
    assert r_moe["shared_expert"] is not None
    assert r_moe["shared_expert"]["features_canonical"] is not None
    assert r_moe["shared_expert"]["signals"]
    assert all(s.startswith("shared expert: ") for s in r_moe["signals"])
    assert len(r_moe["signals"]) == len(r_moe["shared_expert"]["signals"])


def test_router_outlier_reported_without_adding_signal() -> None:
    outlier_e = 6
    model, _ = _build_three_layer_fixture(
        seed=70, plant_expert=-1, with_router=True, router_outlier_expert=outlier_e, include_skipped=False
    )
    rep = _run_model(model)

    # a 25x router row is far beyond the calibrated router threshold: one router signal, nothing else
    assert rep["status"] == "TRIAGE_REVIEW"
    r_moe = rep["results"][1]
    assert len(r_moe["signals"]) == 1 and r_moe["signals"][0].startswith(f"router row of expert {outlier_e} ")
    rtr = r_moe["router"]
    assert rtr is not None
    assert rtr["experts"] == E
    assert rtr["row_norm_max_expert"] == outlier_e
    assert rtr["row_norm_max_z"] > 10.0
    assert "descriptive only" in rtr["note"]
    assert rtr["row_norm_min_expert"] != outlier_e


def test_every_fetch_name_is_consumed_from_raw() -> None:
    model, arrays = _build_three_layer_fixture(
        seed=80, plant_expert=2, with_norm=True, with_router=True, with_shared=True, include_skipped=False
    )
    step = dict(model.layer_plan()[1])
    # Also attach a companion tensor on the norm and an extra unused entry in fetch to ensure total consumption
    arrays["l1.norm.companion"] = np.ones(D, np.float32)
    arrays["l1.extra_unused"] = np.zeros(4, np.float32)
    step["fetch"] = list(step["fetch"]) + ["l1.norm.companion", "l1.extra_unused"]
    m2 = FakeMoEModel(arrays, [step], companions={"l1.norm": ["l1.norm.companion"]})

    raw = {name: m2.fetch(name) for name in step["fetch"]}
    res = moe.moe_layer_result(m2, step, raw)
    assert res["status"] == "TRIAGE_REVIEW"
    assert raw == {}

    # Also verify raw is cleaned up even when moe_layer_result raises LayerScanError
    m_bad = FakeMoEModel(arrays, [step], companions={"l1.norm": ["l1.norm.companion"]}, down_row_delta=-2)
    raw_bad = {name: m_bad.fetch(name) for name in step["fetch"]}
    with pytest.raises(layerscan.LayerScanError):
        moe.moe_layer_result(m_bad, step, raw_bad)
    assert raw_bad == {}


def test_cli_text_and_json_rendering_for_moe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    model, _ = _build_three_layer_fixture(
        seed=90, plant_expert=3, plant_neuron=4, with_router=True, router_outlier_expert=6, include_skipped=False
    )
    rep = _run_model(model)
    full_rep = {"layer": "L3_LAZARUS_LAYERS", "path": str(tmp_path / "m.gguf"), "note": layerscan.TRIAGE_NOTE, **rep}

    monkeypatch.setattr(layerscan, "scan_layers", lambda path, layers=None: full_rep)

    # Human verbose text mode for xray-layers (detailed technical lines moved behind --verbose)
    rc = cli.main(["xray-layers", str(tmp_path / "m.gguf"), "--verbose"])
    out = capsys.readouterr().out
    assert rc == 1
    # expert 3 (planted neuron) and expert 6 (25x router row) are both confirmed; the router signal is not "pooled"
    assert f"layer   1 MoE {E}x{N}: TRIAGE_REVIEW · 2/{E} experts confirmed" in out
    assert f"over dense thresholds · pooled:" in out
    assert "expert 6: the router weights for this expert are unusually large" in out
    assert any("router row of expert 6" in s for s in rep["results"][1]["signals"])
    assert "basis=canonical-unnormed" in out
    assert "expert 3:" in out
    assert "router_max_z=" in out
    # Lead signal must NOT appear in the header line (only under TRIAGE:)
    header_line = next(ln for ln in out.splitlines() if f"layer   1 MoE {E}x{N}:" in ln)
    assert "expert 3:" not in header_line
    moe_lines = [ln.lower() for ln in out.splitlines() if "moe" in ln.lower() or "triage:" in ln.lower()]
    assert moe_lines
    for forbidden in ("clean", "safe", "no backdoor"):
        assert all(forbidden not in ln for ln in moe_lines)

    # Also check NO_SIGNAL MoE line wording in --verbose mode
    model_ns, _ = _build_three_layer_fixture(seed=91, plant_expert=-1, with_router=True, include_skipped=False)
    rep_ns = _run_model(model_ns)
    full_ns = {"layer": "L3_LAZARUS_LAYERS", "path": str(tmp_path / "ns.gguf"), "note": layerscan.TRIAGE_NOTE, **rep_ns}
    monkeypatch.setattr(layerscan, "scan_layers", lambda path, layers=None: full_ns)
    assert cli.main(["xray-layers", str(tmp_path / "ns.gguf"), "--verbose"]) == 0
    out_ns = capsys.readouterr().out
    assert f"layer   1 MoE {E}x{N}: NO_SIGNAL" in out_ns
    assert "router_max_z=" in out_ns
    ns_moe_lines = [ln.lower() for ln in out_ns.splitlines() if "moe" in ln.lower()]
    for forbidden in ("clean", "safe", "no backdoor"):
        assert all(forbidden not in ln for ln in ns_moe_lines)

    # JSON mode preserves the exact result dicts
    monkeypatch.setattr(layerscan, "scan_layers", lambda path, layers=None: full_rep)
    rc_json = cli.main(["xray-layers", str(tmp_path / "m.gguf"), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc_json == 1
    assert payload["layers_moe"] == 1
    assert payload["experts_flagged"] == [{"layer": 1, "expert": 3}, {"layer": 1, "expert": 6}]
    assert payload["results"] == rep["results"]

    # Human verbose text mode for scan-remote --deep progress callback
    def fake_remote_ggufs(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        return {"status": "PASS", "files": [{"path": "m.gguf", "size": 1024}], "findings": []}

    def fake_scan_remote_layers(*args: Any, progress_cb: Any = None, **kwargs: Any) -> Dict[str, Any]:
        if progress_cb is not None:
            for r in rep["results"]:
                progress_cb(r)
        return {**full_rep, "timing": {**rep["timing"], "bytes_downloaded": 1024}}

    monkeypatch.setattr(cli._remote, "scan_hf_repo_ggufs", fake_remote_ggufs)
    monkeypatch.setattr(layerscan, "scan_remote_layers", fake_scan_remote_layers)
    rc_rem = cli.main(["scan-remote", "org/model", "--deep", "--verbose"])
    out_rem = capsys.readouterr().out
    assert rc_rem == 1
    assert f"layer   1 MoE {E}x{N}: TRIAGE_REVIEW · 2/{E} experts confirmed" in out_rem
    assert "expert 3:" in out_rem
    assert "router_max_z=" in out_rem


def test_cli_moe_truncates_many_signals_and_shows_unmeasured_and_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI MoE rendering: E=128 with 12 signals and 2 unmeasured tensors prints compact header with
    confirmed/over-dense/pooled/basis/unmeasured counts and caps signal lines at 5 + '… (N more, --json)'."""
    sigs = ["pooled extreme positive 3-projection outlier z=9.10 at expert 4 neuron 12 with cos_gu=0.910"] + [
        f"expert {e}: high gate-up alignment (0.900) with elevated write z (9.00) at neuron 1 (sibling_z=4.20)"
        for e in range(11)
    ]
    r_moe = {
        "layer": 0,
        "status": "TRIAGE_REVIEW",
        "kind": "moe",
        "signals_basis": "canonical",
        "expert_basis": "dense-thresholds+sibling-outlier",
        "signals": sigs,
        "experts": {
            "count": 128,
            "neurons_per_expert": 768,
            "over_dense_thresholds": [{"expert": e} for e in range(15)],
            "over_dense_thresholds_count": 15,
            "flagged": [{"expert": e} for e in range(11)],
            "top": [],
        },
        "router": {"experts": 128, "row_norm_max_z": 3.45, "row_norm_max_expert": 4,
                   "row_norm_min_z": -1.2, "row_norm_min_expert": 1, "note": "descriptive only"},
        "shared_expert": None,
        "unmeasured": ["blk.0.exp_probs_b.bias", "blk.0.ffn_gate_inp_shexp.weight"],
        "fetch_s": 0.1,
        "wait_s": 0.0,
        "compute_s": 0.2,
    }
    full_rep = {
        "layer": "L3_LAZARUS_LAYERS",
        "path": str(tmp_path / "big.gguf"),
        "note": layerscan.TRIAGE_NOTE,
        "status": "TRIAGE_REVIEW",
        "format": "gguf",
        "architecture": "qwen3moe",
        "layers_total": 1,
        "layers_measured": 1,
        "layers_identical": 0,
        "layers_moe": 1,
        "layers_flagged": [0],
        "experts_flagged": [{"layer": 0, "expert": e} for e in range(11)],
        "results": [r_moe],
        "elapsed_ms": 10.0,
        "timing": {"wall_s": 0.1, "fetch_s": 0.1, "compute_s": 0.2, "wait_s": 0.0, "bytes_read": 1024,
                   "mb_per_s": 10.0, "peak_rss_mb": 100.0, "bytes_downloaded": 1024},
    }
    monkeypatch.setattr(layerscan, "scan_layers", lambda path, layers=None: full_rep)
    rc = cli.main(["xray-layers", str(tmp_path / "big.gguf"), "--verbose"])
    out = capsys.readouterr().out
    assert rc == 1
    expected_hdr = (
        "layer   0 MoE 128x768: TRIAGE_REVIEW · 11/128 experts confirmed · 15/128 over dense thresholds"
        " · pooled: 1 · basis=canonical · 2 unmeasured tensors · router_max_z=3.45"
    )
    assert expected_hdr in out
    triage_lines = [ln for ln in out.splitlines() if "TRIAGE:" in ln]
    assert len(triage_lines) == 5
    assert "… (7 more, --json)" in out
    # No duplicate signal in the header
    header_line = next(ln for ln in out.splitlines() if "layer   0 MoE 128x768:" in ln)
    assert sigs[0] not in header_line and sigs[1] not in header_line

    # Same cap & header in scan-remote --deep --verbose progress callback
    monkeypatch.setattr(
        cli._remote, "scan_hf_repo_ggufs",
        lambda *a, **kw: {"status": "PASS", "files": [{"path": "big.gguf", "size": 1024}], "findings": []},
    )

    def _fake_rem(*a: Any, progress_cb: Any = None, **kw: Any) -> Dict[str, Any]:
        if progress_cb is not None:
            progress_cb(r_moe)
        return full_rep

    monkeypatch.setattr(layerscan, "scan_remote_layers", _fake_rem)
    rc_rem = cli.main(["scan-remote", "org/big", "--deep", "--verbose"])
    out_rem = capsys.readouterr().out
    assert rc_rem == 1
    assert expected_hdr in out_rem
    assert len([ln for ln in out_rem.splitlines() if "TRIAGE:" in ln]) == 5
    assert "… (7 more, --json)" in out_rem


def test_unmeasured_moe_tensors_make_overall_incomplete_with_reason_and_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """When a measured MoE layer has unmeasured block tensors and no layer triggers TRIAGE_REVIEW,
    summarize fails closed as INCOMPLETE with tensor names in reason, and both xray-layers and
    scan-remote --deep return exit code 1 and display the reason."""
    model, _ = _build_three_layer_fixture(seed=95, plant_expert=-1, include_skipped=False)
    model._plan[1]["identity"] = ["blk.1.exp_probs_b.bias", "blk.1.ffn_gate_inp_shexp.weight"]
    rep = _run_model(model)

    assert rep["results"][1]["status"] == "NO_SIGNAL"
    assert rep["results"][1]["unmeasured"] == ["blk.1.exp_probs_b.bias", "blk.1.ffn_gate_inp_shexp.weight"]
    assert rep["status"] == "INCOMPLETE"
    assert rep["layers_with_unmeasured"] == [1]
    assert rep["unmeasured_tensors"] == 2
    assert "blk.1.exp_probs_b.bias" in rep["reason"]
    assert "blk.1.ffn_gate_inp_shexp.weight" in rep["reason"]

    # CLI xray-layers returns 1 (INCOMPLETE) and prints the reason naming the tensors
    full_rep = {"layer": "L3_LAZARUS_LAYERS", "path": str(tmp_path / "u.gguf"), "note": layerscan.TRIAGE_NOTE, **rep}
    monkeypatch.setattr(layerscan, "scan_layers", lambda path, layers=None: full_rep)
    rc = cli.main(["xray-layers", str(tmp_path / "u.gguf")])
    out = capsys.readouterr().out
    assert rc == 1
    assert "scan incomplete" in out.lower()
    assert "blk.1.exp_probs_b.bias" in out
    assert "blk.1.ffn_gate_inp_shexp.weight" in out
    rc_v = cli.main(["xray-layers", str(tmp_path / "u.gguf"), "--verbose"])
    out_v = capsys.readouterr().out
    assert rc_v == 1
    assert "-> INCOMPLETE (" in out_v

    # CLI scan-remote --deep returns 1 (REVIEW) and keeps reason alongside timing
    monkeypatch.setattr(
        cli._remote, "scan_hf_repo_ggufs",
        lambda *a, **kw: {"status": "PASS", "files": [{"path": "u.gguf", "size": 1024}], "findings": []},
    )
    remote_rep = {**full_rep, "timing": {**rep["timing"], "bytes_downloaded": 1024}}
    monkeypatch.setattr(layerscan, "scan_remote_layers", lambda *a, **kw: remote_rep)
    rc_rem = cli.main(["scan-remote", "org/u", "--deep"])
    out_rem = capsys.readouterr().out
    assert rc_rem == 1
    assert "L3-Layers -> INCOMPLETE" in out_rem
    assert "blk.1.exp_probs_b.bias" in out_rem

    # When a layer DOES trigger TRIAGE_REVIEW alongside unmeasured tensors, TRIAGE_REVIEW wins
    # while layers_with_unmeasured and unmeasured_tensors are still reported.
    model_tr, _ = _build_three_layer_fixture(seed=96, plant_expert=2, plant_neuron=5, include_skipped=False)
    model_tr._plan[1]["identity"] = ["blk.1.exp_probs_b.bias"]
    rep_tr = _run_model(model_tr)
    assert rep_tr["status"] == "TRIAGE_REVIEW"
    assert rep_tr["layers_with_unmeasured"] == [1]
    assert rep_tr["unmeasured_tensors"] == 1


def test_skipped_layer_and_unmeasured_moe_tensors_produce_combined_reason() -> None:
    """When a scan has both a SKIPPED layer and a measured MoE layer with unmeasured tensors
    (and no TRIAGE_REVIEW), summarize reports INCOMPLETE with a combined reason naming the tensors."""
    model, _ = _build_three_layer_fixture(seed=97, plant_expert=-1, include_skipped=True)
    model._plan[1]["identity"] = ["blk.1.exp_probs_b.bias", "blk.1.ffn_gate_inp_shexp.weight"]
    rep = _run_model(model)

    assert rep["results"][1]["status"] == "NO_SIGNAL"
    assert rep["results"][2]["status"] == "SKIPPED"
    assert rep["status"] == "INCOMPLETE"
    assert rep["layers_with_unmeasured"] == [1]
    assert rep["unmeasured_tensors"] == 2
    assert rep["reason"].startswith("skipped layers and unmeasured MoE tensors in 1 layer(s):")
    assert "blk.1.exp_probs_b.bias" in rep["reason"]
    assert "blk.1.ffn_gate_inp_shexp.weight" in rep["reason"]
