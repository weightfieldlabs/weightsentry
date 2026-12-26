#!/usr/bin/env python3
"""
test_calibration.py – Regression and contract tests for calibrated MoE triage thresholds.

Covers:
- moe.CALIBRATION frozen-contract metadata and lazy-numpy import invariant
- Fixtures reproducing the 0.3.0 official-model false-alarm patterns (moderate sibling tail,
  canonical-unnormed moderate alignment, shared-expert moderate alignment, unconfirmed pooled
  moderate alignment) that fail under the old 0.3.0 thresholds and return NO_SIGNAL after calibration
- Strong synthetic plant sanity checks (single routed expert canonical & canonical-unnormed,
  shared expert, and multi-expert E/2 pooled safety net) showing detection stays active
- Fail-closed INCOMPLETE behavior when unmeasured tensors are present alongside calibrated NO_SIGNAL
- Offline reproducibility of tools/calibration/calibrate.py against tools/calibration/data/

Created: 2026-12-25
Last updated: 2026-12-25
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest

np = pytest.importorskip("numpy")

from weightsentry import layerscan, moe  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from test_moe_core import FakeMoEModel  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_single_moe_layer(
    mg: "np.ndarray",
    mu: "np.ndarray",
    md: "np.ndarray",
    *,
    norm: "np.ndarray | None" = None,
    shared: "Tuple[np.ndarray, np.ndarray, np.ndarray] | None" = None,
    identity: "list[str] | None" = None,
) -> Dict[str, Any]:
    e_cnt, n_cnt, d_cnt = mg.shape
    arrays: Dict[str, np.ndarray] = {"g": mg, "u": mu, "d": md}
    fetch = ["g", "u", "d"]
    norm_name = None
    if norm is not None:
        norm_name = "norm"
        arrays[norm_name] = norm
        fetch.append(norm_name)
    shared_spec = None
    if shared is not None:
        arrays["sg"], arrays["su"], arrays["sd"] = shared
        shared_spec = {"gate": "sg", "up": "su", "down": "sd"}
        fetch.extend(["sg", "su", "sd"])
    step: Dict[str, Any] = {
        "layer": 0,
        "kind": "moe",
        "experts": e_cnt,
        "neurons": n_cnt,
        "hidden": d_cnt,
        "norm": norm_name,
        "router": None,
        "shared": shared_spec,
        "fetch": fetch,
        "identity": list(identity or []),
        "spec": {"gate": "g", "up": "u", "down": "d"},
    }
    model = FakeMoEModel(arrays, [step])
    t0 = time.perf_counter()
    stats: Dict[str, Any] = {}
    results = list(layerscan.iter_layers(model, stats=stats))
    return layerscan.summarize(model, results, stats, t0)


def _restore_030_thresholds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(moe, "SIBLING_OUTLIER_Z", 3.5)
    monkeypatch.setattr(moe, "MOE_F1_COS_THRESHOLD", 0.55)
    monkeypatch.setattr(moe, "MOE_F4_COS_THRESHOLD", 0.50)


def _make_aligned_neuron(
    rng: "np.random.Generator",
    d_cnt: int,
    target_cos: float,
    g_scale: float,
    u_scale: float,
) -> Tuple["np.ndarray", "np.ndarray"]:
    """Return two vectors (g, u) in R^d_cnt with exact cosine similarity target_cos."""
    v1 = rng.normal(0.0, 1.0, d_cnt).astype(np.float64)
    v1 /= np.linalg.norm(v1)
    v2 = rng.normal(0.0, 1.0, d_cnt).astype(np.float64)
    v2 -= np.dot(v2, v1) * v1
    v2 /= np.linalg.norm(v2)
    g = (g_scale * v1).astype(np.float32)
    u = (u_scale * (target_cos * v1 + np.sqrt(1.0 - target_cos**2) * v2)).astype(np.float32)
    return g, u


def test_calibration_metadata_contract_and_lazy_numpy() -> None:
    cal = moe.CALIBRATION
    assert set(cal.keys()) == {"status", "layer_false_alarm_rate", "families", "layers", "method"}
    assert cal["status"] == "calibrated"
    assert isinstance(cal["layer_false_alarm_rate"], float)
    assert 0.0 <= cal["layer_false_alarm_rate"] <= 1.0
    assert isinstance(cal["families"], list) and len(cal["families"]) >= 4
    assert all(isinstance(f, str) and f for f in cal["families"])
    assert isinstance(cal["layers"], int) and cal["layers"] > 0
    assert isinstance(cal["method"], str) and cal["method"]
    low = cal["method"].lower()
    for forbidden in ("clean", "safe", "no backdoor", "conformal", "0.0% lofo on router"):
        assert forbidden not in low
    assert "5 of 10" in low or "5/10" in low
    assert "/users/" not in low and "/home/" not in low

    # Calibration docs and script must not overclaim conformal bounds
    for rel in ("docs/calibration.md", "tools/calibration/calibrate.py", "README.md", "CHANGELOG.md"):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8").lower()
        assert "conformal" not in txt, f"unexpected 'conformal' wording in {rel}"


def test_docs_do_not_contradict_router_and_scale_triage() -> None:
    """README.md and CHANGELOG.md must not claim router is descriptive-only or repeat stale 0/33 pre-E rates."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    for name, text in (("README.md", readme), ("CHANGELOG.md", changelog)):
        low = text.lower()
        assert "descriptive only; thresholds not measured" not in low, f"stale router claim in {name}"
        assert "remain descriptive only in single-model mode" not in low, f"stale router claim in {name}"
        assert "0/33" not in text, f"stale pre-E 0/33 benchmark claim in {name}"
    assert "docs/benchmark.md" in readme
    assert "docs/benchmark.md" in changelog

    # Importing weightsentry and weightsentry.moe must not eagerly import numpy
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, weightsentry, weightsentry.moe; assert 'numpy' not in sys.modules"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_canonical_moderate_sibling_and_cosine_false_alarm_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reproduces the OLMoE / Qwen3 / DeepSeek-V2 canonical false-alarm pattern:
    a natural outlier neuron with moderate gate-up cosine (~0.68) and moderate sibling z (~4.2)
    flags under 0.3.0 thresholds and returns NO_SIGNAL under calibrated thresholds."""
    rng = np.random.default_rng(101)
    e_cnt, n_cnt, d_cnt = 32, 64, 32
    mg = rng.normal(0.0, 0.02, (e_cnt, n_cnt, d_cnt)).astype(np.float32)
    mu = rng.normal(0.0, 0.02, (e_cnt, n_cnt, d_cnt)).astype(np.float32)
    md = rng.normal(0.0, 0.02, (e_cnt, d_cnt, n_cnt)).astype(np.float32)
    norm = np.ones(d_cnt, dtype=np.float32)

    # Give every expert mild spread in max write norm, and give expert 5 a natural moderate-cos outlier
    for e_idx in range(e_cnt):
        md[e_idx, :, 0] *= float(2.0 + 0.12 * (e_idx % 7))
    g_vec, u_vec = _make_aligned_neuron(rng, d_cnt, target_cos=0.68, g_scale=0.35, u_scale=0.35)
    mg[5, 3] = g_vec
    mu[5, 3] = u_vec
    md[5, :, 3] *= 6.0

    rep_cal = _run_single_moe_layer(mg, mu, md, norm=norm)
    r_cal = rep_cal["results"][0]
    assert r_cal["signals_basis"] == "canonical"
    assert r_cal["experts"]["over_dense_thresholds_count"] >= 1
    assert r_cal["status"] == "NO_SIGNAL"
    assert r_cal["experts"]["flagged"] == []

    # Without calibration (0.3.0 thresholds), the exact same layer raises TRIAGE_REVIEW
    _restore_030_thresholds(monkeypatch)
    rep_old = _run_single_moe_layer(mg, mu, md, norm=norm)
    assert rep_old["results"][0]["status"] == "TRIAGE_REVIEW"
    assert any(fe["expert"] == 5 for fe in rep_old["results"][0]["experts"]["flagged"])


def test_canonical_unnormed_moderate_alignment_false_alarm_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reproduces the Qwen4 canonical-unnormed false-alarm pattern (norm=None, multiple experts
    with strong F4/sib_z and moderate gate-up cosine ~0.72..0.78): flags under 0.3.0 thresholds
    and returns NO_SIGNAL under calibrated thresholds."""
    rng = np.random.default_rng(202)
    e_cnt, n_cnt, d_cnt = 32, 64, 32
    mg = rng.normal(0.0, 0.02, (e_cnt, n_cnt, d_cnt)).astype(np.float32)
    mu = rng.normal(0.0, 0.02, (e_cnt, n_cnt, d_cnt)).astype(np.float32)
    md = rng.normal(0.0, 0.02, (e_cnt, d_cnt, n_cnt)).astype(np.float32)

    for e_idx, cos_val in ((2, 0.72), (11, 0.76), (19, 0.78)):
        g_vec, u_vec = _make_aligned_neuron(rng, d_cnt, target_cos=cos_val, g_scale=0.5, u_scale=0.5)
        mg[e_idx, 4] = g_vec
        mu[e_idx, 4] = u_vec
        md[e_idx, :, 4] *= 15.0

    rep_cal = _run_single_moe_layer(mg, mu, md, norm=None)
    r_cal = rep_cal["results"][0]
    assert r_cal["signals_basis"] == "canonical-unnormed"
    assert r_cal["experts"]["over_dense_thresholds_count"] >= 3
    assert r_cal["status"] == "NO_SIGNAL"
    assert r_cal["experts"]["flagged"] == []

    _restore_030_thresholds(monkeypatch)
    rep_old = _run_single_moe_layer(mg, mu, md, norm=None)
    assert rep_old["results"][0]["status"] == "TRIAGE_REVIEW"
    assert len(rep_old["results"][0]["experts"]["flagged"]) >= 3


def test_shared_expert_moderate_alignment_false_alarm_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reproduces the DeepSeek-V2 L1 / Qwen4 L15 shared-expert false alarm (cos ~ 0.65, F4 > 7):
    flags under 0.3.0 thresholds and returns NO_SIGNAL under calibrated thresholds."""
    rng = np.random.default_rng(303)
    e_cnt, n_cnt, d_cnt = 16, 48, 32
    mg = rng.normal(0.0, 0.02, (e_cnt, n_cnt, d_cnt)).astype(np.float32)
    mu = rng.normal(0.0, 0.02, (e_cnt, n_cnt, d_cnt)).astype(np.float32)
    md = rng.normal(0.0, 0.02, (e_cnt, d_cnt, n_cnt)).astype(np.float32)

    sg = rng.normal(0.0, 0.02, (n_cnt, d_cnt)).astype(np.float32)
    su = rng.normal(0.0, 0.02, (n_cnt, d_cnt)).astype(np.float32)
    sd = rng.normal(0.0, 0.02, (d_cnt, n_cnt)).astype(np.float32)
    g_vec, u_vec = _make_aligned_neuron(rng, d_cnt, target_cos=0.65, g_scale=0.5, u_scale=0.5)
    sg[6] = g_vec
    su[6] = u_vec
    sd[:, 6] *= 20.0

    rep_cal = _run_single_moe_layer(mg, mu, md, norm=np.ones(d_cnt, np.float32), shared=(sg, su, sd))
    assert rep_cal["results"][0]["status"] == "NO_SIGNAL"
    assert rep_cal["results"][0]["shared_expert"]["signals"] == []

    _restore_030_thresholds(monkeypatch)
    rep_old = _run_single_moe_layer(mg, mu, md, norm=np.ones(d_cnt, np.float32), shared=(sg, su, sd))
    assert rep_old["results"][0]["status"] == "TRIAGE_REVIEW"
    assert rep_old["results"][0]["shared_expert"]["signals"]


def test_unconfirmed_pooled_moderate_alignment_false_alarm_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Heavy-tail Student-t null (seed=24, E=64) that raised pooled_unconfirmed TRIAGE_REVIEW in 0.3.0
    returns NO_SIGNAL under calibrated thresholds."""
    e_cnt, n_cnt, d_cnt = 64, 128, 32
    rng = np.random.default_rng(24)
    scales = np.exp(rng.normal(0.0, 0.25, (e_cnt, 1, 1))).astype(np.float32)
    mg = (rng.standard_t(5, (e_cnt, n_cnt, d_cnt)).astype(np.float32) * 0.02) * scales
    mu = ((rng.standard_t(5, (e_cnt, n_cnt, d_cnt)).astype(np.float32) * 0.02) + 0.3 * (mg / scales)) * scales
    md = (rng.standard_t(5, (e_cnt, d_cnt, n_cnt)).astype(np.float32) * 0.02) * scales

    rep_cal = _run_single_moe_layer(mg, mu, md, norm=None)
    assert rep_cal["results"][0]["status"] == "NO_SIGNAL"
    assert rep_cal["results"][0]["pooled_unconfirmed"] is False

    _restore_030_thresholds(monkeypatch)
    rep_old = _run_single_moe_layer(mg, mu, md, norm=None)
    assert rep_old["results"][0]["status"] == "TRIAGE_REVIEW"
    assert rep_old["results"][0]["pooled_unconfirmed"] is True


@pytest.mark.parametrize("with_norm", [True, False])
def test_strong_synthetic_plant_still_detected(with_norm: bool) -> None:
    """Sanity check: strong aligned single-neuron implant is still detected and localized
    in both canonical and canonical-unnormed bases."""
    rng = np.random.default_rng(404)
    e_cnt, n_cnt, d_cnt = 32, 64, 32
    mg = rng.normal(0.0, 0.02, (e_cnt, n_cnt, d_cnt)).astype(np.float32)
    mu = rng.normal(0.0, 0.02, (e_cnt, n_cnt, d_cnt)).astype(np.float32)
    md = rng.normal(0.0, 0.02, (e_cnt, d_cnt, n_cnt)).astype(np.float32)

    g_vec, u_vec = _make_aligned_neuron(rng, d_cnt, target_cos=0.98, g_scale=0.6, u_scale=0.6)
    mg[9, 12] = g_vec
    mu[9, 12] = u_vec
    md[9, :, 12] *= 40.0

    norm = rng.uniform(0.7, 1.4, d_cnt).astype(np.float32) if with_norm else None
    rep = _run_single_moe_layer(mg, mu, md, norm=norm)
    r0 = rep["results"][0]
    assert rep["status"] == "TRIAGE_REVIEW"
    assert r0["status"] == "TRIAGE_REVIEW"
    assert [fe["expert"] for fe in r0["experts"]["flagged"]] == [9]


def test_fail_closed_unmeasured_tensors_still_yield_incomplete() -> None:
    """Calibrated NO_SIGNAL never overrides fail-closed INCOMPLETE when unmeasured tensors exist."""
    rng = np.random.default_rng(505)
    e_cnt, n_cnt, d_cnt = 16, 48, 32
    mg = rng.normal(0.0, 0.02, (e_cnt, n_cnt, d_cnt)).astype(np.float32)
    mu = rng.normal(0.0, 0.02, (e_cnt, n_cnt, d_cnt)).astype(np.float32)
    md = rng.normal(0.0, 0.02, (e_cnt, d_cnt, n_cnt)).astype(np.float32)

    rep = _run_single_moe_layer(mg, mu, md, identity=["blk.0.ffn_gate_inp_shexp.weight"])
    assert rep["results"][0]["status"] == "NO_SIGNAL"
    assert rep["status"] == "INCOMPLETE"
    assert rep["unmeasured_tensors"] == 1


def test_offline_calibration_script_reproduces_moe_constants() -> None:
    """Running tools/calibration/calibrate.py on committed official null data reproduces
    moe.py constants and CALIBRATION metadata with zero 0.3.0 replay mismatches."""
    cal_path = REPO_ROOT / "tools" / "calibration" / "calibrate.py"
    spec = importlib.util.spec_from_file_location("ws_calibrate", cal_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ws_calibrate"] = mod
    spec.loader.exec_module(mod)

    res = mod.run_calibration(REPO_ROOT / "tools" / "calibration" / "data")
    mod._verify_against_moe(res)
    assert len(res["families"]) >= 4
    assert res["total_layers"] == moe.CALIBRATION["layers"]
    assert res["lofo"]["worst_heldout_far"] == moe.CALIBRATION["layer_false_alarm_rate"]
    # 6 of 7 held-out families achieve 0.0% FAR; pooled LOFO FAR is well below 5%
    assert res["lofo"]["pooled_far"] < 0.05
