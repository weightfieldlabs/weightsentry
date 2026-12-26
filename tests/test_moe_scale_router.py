#!/usr/bin/env python3
"""
test_moe_scale_router.py – Tests for calibrated MoE router row-norm and per-expert weight-scale signals.

Covers:
- Whole-expert rescale (x2, x4) fires TRIAGE_REVIEW, localizes the expert in experts_flagged,
  and emits plain-English signal text (and fails if the scale check is disabled)
- Router row bias (x4) fires TRIAGE_REVIEW, localizes the expert in experts_flagged,
  and emits plain-English signal text (and fails if the router check is disabled)
- Null-like synthetic layers (router z below 22.0, expert ratio 1.25x with high z, wide-MAD
  expert ratio 1.8x with low z, small E < 8) stay NO_SIGNAL with descriptive reporting
- Additive & deduplicated flagging when router, expert-scale, and Lazarus signals fire together
- Fail-closed INCOMPLETE preserved when unmeasured tensors are present

Created: 2026-12-25
Last updated: 2026-12-25
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

np = pytest.importorskip("numpy")

from weightsentry import layerscan, moe  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from test_moe_core import FakeMoEModel  # noqa: E402


def _build_and_run(
    mg: "np.ndarray",
    mu: "np.ndarray",
    md: "np.ndarray",
    *,
    router: Optional["np.ndarray"] = None,
    identity: Optional[List[str]] = None,
) -> Dict[str, Any]:
    e_cnt, n_cnt, d_cnt = mg.shape
    arrays: Dict[str, np.ndarray] = {"g": mg, "u": mu, "d": md}
    fetch = ["g", "u", "d"]
    router_name = None
    if router is not None:
        router_name = "router"
        arrays[router_name] = router
        fetch.append(router_name)
    step: Dict[str, Any] = {
        "layer": 0,
        "kind": "moe",
        "experts": e_cnt,
        "neurons": n_cnt,
        "hidden": d_cnt,
        "norm": None,
        "router": router_name,
        "shared": None,
        "fetch": fetch,
        "identity": list(identity or []),
        "spec": {"gate": "g", "up": "u", "down": "d"},
    }
    model = FakeMoEModel(arrays, [step])
    t0 = time.perf_counter()
    stats: Dict[str, Any] = {}
    results = list(layerscan.iter_layers(model, stats=stats))
    return layerscan.summarize(model, results, stats, t0)


def _baseline_moe(
    seed: int, *, experts: int = 32, neurons: int = 64, hidden: int = 64
) -> tuple["np.ndarray", "np.ndarray", "np.ndarray", "np.ndarray"]:
    rng = np.random.default_rng(seed)
    mg = rng.normal(0.0, 0.02, (experts, neurons, hidden)).astype(np.float32)
    mu = rng.normal(0.0, 0.02, (experts, neurons, hidden)).astype(np.float32)
    md = rng.normal(0.0, 0.02, (experts, hidden, neurons)).astype(np.float32)
    rtr = rng.normal(0.0, 0.05, (experts, hidden)).astype(np.float32)
    return mg, mu, md, rtr


@pytest.mark.parametrize("factor", [2.0, 4.0])
def test_whole_expert_rescale_fires_and_localizes(
    factor: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = 7
    mg, mu, md, rtr = _baseline_moe(seed=100 + int(factor))
    mg[target] *= factor
    mu[target] *= factor
    md[target] *= factor

    rep = _build_and_run(mg, mu, md, router=rtr)
    r0 = rep["results"][0]
    assert rep["status"] == "TRIAGE_REVIEW"
    assert r0["status"] == "TRIAGE_REVIEW"
    assert rep["experts_flagged"] == [{"layer": 0, "expert": target}]
    assert [ef["expert"] for ef in r0["experts"]["flagged"]] == [target]
    assert r0["experts"]["scale"]["max_expert"] == target
    assert r0["experts"]["scale"]["max_ratio"] >= factor * 0.95
    assert any(
        f"expert {target} weights are " in s and "larger than its siblings (scale z " in s
        for s in r0["signals"]
    )
    # Without the expert-scale check, whole-expert rescaling is invisible
    monkeypatch.setattr(moe, "EXPERT_SCALE_RATIO", 1e9)
    rep_off = _build_and_run(mg, mu, md, router=rtr)
    assert rep_off["status"] == "NO_SIGNAL"
    assert rep_off["experts_flagged"] == []


def test_router_row_bias_x4_fires_and_localizes(monkeypatch: pytest.MonkeyPatch) -> None:
    target = 11
    mg, mu, md, rtr = _baseline_moe(seed=201)
    rtr[target] *= 4.0

    rep = _build_and_run(mg, mu, md, router=rtr)
    r0 = rep["results"][0]
    assert rep["status"] == "TRIAGE_REVIEW"
    assert r0["status"] == "TRIAGE_REVIEW"
    assert rep["experts_flagged"] == [{"layer": 0, "expert": target}]
    assert [ef["expert"] for ef in r0["experts"]["flagged"]] == [target]
    assert r0["router"]["row_norm_max_expert"] == target
    assert r0["router"]["row_norm_max_z"] >= moe.ROUTER_OUTLIER_Z
    assert r0["router"]["flagged_experts"] == [target]
    assert any(
        f"router row of expert {target} is " in s and "longer than its siblings (router z " in s
        for s in r0["signals"]
    )
    # Without the router check, router row bias is invisible
    monkeypatch.setattr(moe, "ROUTER_OUTLIER_Z", 1e9)
    rep_off = _build_and_run(mg, mu, md, router=rtr)
    assert rep_off["status"] == "NO_SIGNAL"
    assert rep_off["experts_flagged"] == []


def test_null_like_router_and_scale_variations_stay_no_signal() -> None:
    # 1. Sub-threshold router row norm (~1.35x, z < 22.0) stays descriptive only
    mg, mu, md, rtr = _baseline_moe(seed=301, experts=32)
    rtr[3] *= 1.35
    rep1 = _build_and_run(mg, mu, md, router=rtr)
    r1 = rep1["results"][0]
    assert rep1["status"] == "NO_SIGNAL"
    assert r1["signals"] == []
    assert r1["router"]["signals"] == []
    assert r1["router"]["flagged_experts"] == []
    assert "descriptive only" in r1["router"]["note"]

    # 2. High sibling z (~15) at modest 1.25x ratio (Qwen3.5 L6 pattern) stays NO_SIGNAL
    mg2, mu2, md2, rtr2 = _baseline_moe(seed=302, experts=64)
    mg2[5] *= 1.25
    mu2[5] *= 1.25
    md2[5] *= 1.25
    rep2 = _build_and_run(mg2, mu2, md2, router=rtr2)
    r2 = rep2["results"][0]
    assert r2["experts"]["scale"]["max_z"] > moe.EXPERT_SCALE_Z
    assert r2["experts"]["scale"]["max_ratio"] < moe.EXPERT_SCALE_RATIO
    assert rep2["status"] == "NO_SIGNAL"
    assert rep2["experts_flagged"] == []

    # 3. Ratio >= 1.75 with wide sibling spread (z < 10.0) stays NO_SIGNAL
    rng = np.random.default_rng(303)
    mg3, mu3, md3, rtr3 = _baseline_moe(seed=304, experts=32)
    wide = np.exp(rng.normal(0.0, 0.25, (32, 1, 1))).astype(np.float32)
    mg3 *= wide
    mu3 *= wide
    md3 *= wide
    # Scale expert 0 to ~1.8x median while sibling spread keeps z < 10
    cur_frob = np.sqrt(
        (mg3**2).sum(axis=(1, 2)) + (mu3**2).sum(axis=(1, 2)) + (md3**2).sum(axis=(1, 2))
    )
    scale_0 = float(1.8 * np.median(cur_frob) / cur_frob[0])
    mg3[0] *= scale_0
    mu3[0] *= scale_0
    md3[0] *= scale_0
    rep3 = _build_and_run(mg3, mu3, md3, router=rtr3)
    r3 = rep3["results"][0]
    assert r3["experts"]["scale"]["max_ratio"] >= moe.EXPERT_SCALE_RATIO
    assert r3["experts"]["scale"]["max_z"] < moe.EXPERT_SCALE_Z
    assert rep3["status"] == "NO_SIGNAL"

    # 4. Small E < SIBLING_MIN_EXPERTS (E = 4) does not run sibling router/scale gates
    mg4, mu4, md4, rtr4 = _baseline_moe(seed=305, experts=4)
    mg4[0] *= 3.0
    mu4[0] *= 3.0
    md4[0] *= 3.0
    rtr4[1] *= 5.0
    rep4 = _build_and_run(mg4, mu4, md4, router=rtr4)
    assert rep4["status"] == "NO_SIGNAL"
    assert rep4["results"][0]["experts"]["scale"] is None


def test_signals_are_additive_and_deduplicate_experts_flagged() -> None:
    """When Lazarus, expert-scale, and router signals all fire (including two signals on the
    same expert), all signals are emitted and each expert appears once in experts_flagged."""
    mg, mu, md, rtr = _baseline_moe(seed=401, experts=32, hidden=64)
    rng = np.random.default_rng(402)
    direction = rng.normal(0.0, 1.0, 64).astype(np.float32)
    direction /= np.linalg.norm(direction)

    # Expert 5: Lazarus single-neuron plant + 4x router bias
    mg[5, 9] = 0.6 * direction
    mu[5, 9] = 0.6 * direction + rng.normal(0.0, 0.01, 64).astype(np.float32)
    md[5, :, 9] *= 40.0
    rtr[5] *= 4.0

    # Expert 14: 2.5x whole-expert rescale
    mg[14] *= 2.5
    mu[14] *= 2.5
    md[14] *= 2.5

    rep = _build_and_run(mg, mu, md, router=rtr)
    r0 = rep["results"][0]
    assert rep["status"] == "TRIAGE_REVIEW"
    assert rep["experts_flagged"] == [{"layer": 0, "expert": 5}, {"layer": 0, "expert": 14}]
    assert any("expert 5:" in s for s in r0["signals"])
    assert any("router row of expert 5" in s for s in r0["signals"])
    assert any("expert 14 weights are" in s for s in r0["signals"])
    by_id = {ef["expert"]: ef for ef in r0["experts"]["flagged"]}
    assert len(by_id[5]["signals"]) >= 2


def test_fail_closed_unmeasured_preserved_with_new_signals() -> None:
    mg, mu, md, rtr = _baseline_moe(seed=501, experts=16)
    rep = _build_and_run(mg, mu, md, router=rtr, identity=["blk.0.exp_probs_b.bias"])
    assert rep["results"][0]["status"] == "NO_SIGNAL"
    assert rep["status"] == "INCOMPLETE"
    assert rep["unmeasured_tensors"] == 1
