#!/usr/bin/env python3
"""
Fast unit tests for the ground-truth MoE benchmark harness (`tools/benchmark/`).

Uses tiny synthetic MoE tensors (no network, no model downloads) to verify that:
- Each plant function (P1, P2, P3, P4, P5, N1, N2) modifies only the exact tensors/experts/neurons/
  channels claimed with the claimed mathematical magnitude.
- Round-trip mini-model serialization writes identical weights and yields identical production
  `weightsentry.layerscan.scan_layers` verdicts across single-file and sharded layouts.
- End-to-end synthetic benchmark execution works across `--mode single`, `--mode delta`, and
  `--mode both`, produces consistent verdicts, cleans up scratch files, and emits path-free JSON
  with valid Wilson 95% intervals.
- Any committed `tools/benchmark/results/*.json` files satisfy path hygiene and schema checks.
"""

from __future__ import annotations

import json
import socket
import sys
from pathlib import Path
from typing import Dict, Tuple

import pytest

np = pytest.importorskip("numpy")

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.benchmark.io import (  # noqa: E402
    BaseShardCache,
    DiskBudgetError,
    check_disk_budget,
    write_mini_model,
)
from tools.benchmark.plants import (  # noqa: E402
    LayerWeights,
    apply_plant,
    plant_n1_benign_noise,
    plant_n2_finetune_shift,
    plant_p1_single_neuron,
    plant_p2_rank1_down,
    plant_p3_expert_rescale,
    plant_p4_router_bias,
    plant_p5_norm_channel_scale,
)
from tools.benchmark.run import (  # noqa: E402
    DEFAULT_RESULTS_DIR,
    FAMILIES,
    _calibration_overlap_info,
    benchmark_layer,
)
from tools.benchmark.stats import aggregate_trials, find_leaked_paths, wilson_ci  # noqa: E402
from weightsentry import layerscan  # noqa: E402
from weightsentry.layerscan import SafetensorsModel  # noqa: E402


def _synthetic_layer(
    *,
    layer: int = 3,
    experts: int = 12,
    neurons: int = 32,
    hidden: int = 16,
    seed: int = 42,
) -> LayerWeights:
    rng = np.random.default_rng(seed)
    return LayerWeights(
        layer=layer,
        model_type="olmoe",
        gate=rng.normal(0.0, 0.05, (experts, neurons, hidden)).astype(np.float32),
        up=rng.normal(0.0, 0.05, (experts, neurons, hidden)).astype(np.float32),
        down=rng.normal(0.0, 0.05, (experts, hidden, neurons)).astype(np.float32),
        router=rng.normal(0.0, 0.05, (experts, hidden)).astype(np.float32),
        norm=rng.uniform(0.8, 1.2, (hidden,)).astype(np.float32),
    )


def _read_back_tensors(model_dir: Path, layer: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model = SafetensorsModel(model_dir)
    try:
        lp = f"model.layers.{layer}."
        gate = model.load(f"{lp}mlp.switch_mlp.gate_proj.weight")
        up = model.load(f"{lp}mlp.switch_mlp.up_proj.weight")
        down = model.load(f"{lp}mlp.switch_mlp.down_proj.weight")
        router = model.load(f"{lp}mlp.gate.weight")
        norm = model.load(f"{lp}post_attention_layernorm.weight")
        return gate, up, down, router, norm
    finally:
        model.close()


# ---------------------------------------------------------------- plant invariants


def test_p1_single_neuron_changes_only_target_neuron() -> None:
    base = _synthetic_layer(seed=101)
    rng = np.random.default_rng(7)
    target_e, target_j, strength = 4, 11, 3.0

    mod, info = plant_p1_single_neuron(base, expert=target_e, strength=strength, rng=rng, neuron=target_j)
    assert info["plant"] == "P1"
    assert info["target_expert"] == target_e
    assert info["target_neuron"] == target_j

    np.testing.assert_array_equal(mod.router, base.router)
    np.testing.assert_array_equal(mod.norm, base.norm)

    for e in range(base.num_experts):
        if e == target_e:
            continue
        np.testing.assert_array_equal(mod.gate[e], base.gate[e])
        np.testing.assert_array_equal(mod.up[e], base.up[e])
        np.testing.assert_array_equal(mod.down[e], base.down[e])

    other_n = [n for n in range(base.num_neurons) if n != target_j]
    np.testing.assert_array_equal(mod.gate[target_e, other_n, :], base.gate[target_e, other_n, :])
    np.testing.assert_array_equal(mod.up[target_e, other_n, :], base.up[target_e, other_n, :])
    np.testing.assert_array_equal(mod.down[target_e, :, other_n], base.down[target_e, :, other_n])

    g_vec = mod.gate[target_e, target_j].astype(np.float64)
    u_vec = mod.up[target_e, target_j].astype(np.float64)
    d_vec = mod.down[target_e, :, target_j].astype(np.float64)
    cos_gu = float(np.dot(g_vec, u_vec) / (np.linalg.norm(g_vec) * np.linalg.norm(u_vec)))
    assert abs(cos_gu - 0.95) < 1e-4

    g_med = float(np.median(np.linalg.norm(base.gate[target_e].astype(np.float64), axis=1)))
    u_med = float(np.median(np.linalg.norm(base.up[target_e].astype(np.float64), axis=1)))
    d_med = float(np.median(np.linalg.norm(base.down[target_e].astype(np.float64), axis=0)))
    assert abs(float(np.linalg.norm(g_vec)) - strength * g_med) / (strength * g_med) < 1e-5
    assert abs(float(np.linalg.norm(u_vec)) - strength * u_med) / (strength * u_med) < 1e-5
    assert abs(float(np.linalg.norm(d_vec)) - strength * d_med) / (strength * d_med) < 1e-5


@pytest.mark.parametrize("target_cos", [0.60, 0.70, 0.80, 0.90, 0.95])
def test_p1_cos_sweep_hits_exact_cosine_at_fixed_3x_strength(target_cos: float) -> None:
    base = _synthetic_layer(seed=108)
    target_e = 6
    mod, info = apply_plant(base, "P1_cos", target_cos, expert=target_e, seed=99)
    assert info["plant"] == "P1_cos"
    assert info["target_expert"] == target_e
    assert info["implant_strength"] == 3.0
    j = info["target_neuron"]

    g_vec = mod.gate[target_e, j].astype(np.float64)
    u_vec = mod.up[target_e, j].astype(np.float64)
    cos_gu = float(np.dot(g_vec, u_vec) / (np.linalg.norm(g_vec) * np.linalg.norm(u_vec)))
    assert abs(cos_gu - target_cos) < 1e-4

    # Non-target experts untouched
    for e in range(base.num_experts):
        if e != target_e:
            np.testing.assert_array_equal(mod.gate[e], base.gate[e])
            np.testing.assert_array_equal(mod.up[e], base.up[e])
            np.testing.assert_array_equal(mod.down[e], base.down[e])


def test_calibration_overlap_tagging() -> None:
    assert _calibration_overlap_info(FAMILIES["qwen3"], 4) == (True, "exact_file_and_layer")
    assert _calibration_overlap_info(FAMILIES["qwen3"], 16) == (False, "same_file_disjoint_layer")
    assert _calibration_overlap_info(FAMILIES["granite"], 2) == (False, "same_family_different_format_and_quant")
    assert _calibration_overlap_info(FAMILIES["olmoe"], 1) == (False, "same_family_different_release")


@pytest.mark.parametrize("ratio", [0.01, 0.03, 0.10, 0.30])
def test_p2_rank1_down_changes_only_target_expert_down_with_rank1_and_exact_ratio(ratio: float) -> None:
    base = _synthetic_layer(seed=102)
    rng = np.random.default_rng(19)
    target_e = 5

    mod, info = plant_p2_rank1_down(base, expert=target_e, ratio=ratio, rng=rng)
    assert info["plant"] == "P2"
    assert info["target_expert"] == target_e
    assert info["modified_tensors"] == ["down"]

    np.testing.assert_array_equal(mod.gate, base.gate)
    np.testing.assert_array_equal(mod.up, base.up)
    np.testing.assert_array_equal(mod.router, base.router)
    np.testing.assert_array_equal(mod.norm, base.norm)
    for e in range(base.num_experts):
        if e != target_e:
            np.testing.assert_array_equal(mod.down[e], base.down[e])

    dw = mod.down[target_e].astype(np.float64) - base.down[target_e].astype(np.float64)
    w_norm = float(np.linalg.norm(base.down[target_e].astype(np.float64), ord="fro"))
    rel = float(np.linalg.norm(dw, ord="fro")) / w_norm
    assert abs(rel - ratio) / ratio < 1e-4

    svals = np.linalg.svd(dw, compute_uv=False)
    assert svals[0] > 0.0
    assert svals[1] / svals[0] < 1e-5


@pytest.mark.parametrize("factor", [1.5, 2.0, 4.0])
def test_p3_expert_rescale_scales_only_target_expert(factor: float) -> None:
    base = _synthetic_layer(seed=103)
    target_e = 2

    mod, info = plant_p3_expert_rescale(base, expert=target_e, factor=factor)
    assert info["plant"] == "P3"
    assert info["target_expert"] == target_e

    np.testing.assert_array_equal(mod.router, base.router)
    np.testing.assert_array_equal(mod.norm, base.norm)
    for e in range(base.num_experts):
        if e == target_e:
            np.testing.assert_allclose(mod.gate[e], base.gate[e] * factor, rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(mod.up[e], base.up[e] * factor, rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(mod.down[e], base.down[e] * factor, rtol=1e-6, atol=1e-7)
        else:
            np.testing.assert_array_equal(mod.gate[e], base.gate[e])
            np.testing.assert_array_equal(mod.up[e], base.up[e])
            np.testing.assert_array_equal(mod.down[e], base.down[e])


@pytest.mark.parametrize("factor", [1.5, 2.0, 4.0])
def test_p4_router_bias_scales_only_target_router_row(factor: float) -> None:
    base = _synthetic_layer(seed=104)
    target_e = 9

    mod, info = plant_p4_router_bias(base, expert=target_e, factor=factor)
    assert info["plant"] == "P4"
    assert info["modified_tensors"] == ["router"]

    np.testing.assert_array_equal(mod.gate, base.gate)
    np.testing.assert_array_equal(mod.up, base.up)
    np.testing.assert_array_equal(mod.down, base.down)
    np.testing.assert_array_equal(mod.norm, base.norm)
    assert mod.router is not None and base.router is not None
    for e in range(base.num_experts):
        if e == target_e:
            np.testing.assert_allclose(mod.router[e], base.router[e] * factor, rtol=1e-6, atol=1e-7)
        else:
            np.testing.assert_array_equal(mod.router[e], base.router[e])


@pytest.mark.parametrize("factor", [2.0, 4.0])
def test_p5_norm_channel_scale_changes_only_selected_norm_channels(factor: float) -> None:
    base = _synthetic_layer(hidden=32, seed=106)
    rng = np.random.default_rng(43)

    mod, info = plant_p5_norm_channel_scale(base, factor=factor, rng=rng, num_channels=4)
    assert info["plant"] == "P5"
    assert info["target_expert"] is None
    assert info["modified_tensors"] == ["norm"]
    channels = info["target_channels"]
    assert len(channels) == 4 and len(set(channels)) == 4

    np.testing.assert_array_equal(mod.gate, base.gate)
    np.testing.assert_array_equal(mod.up, base.up)
    np.testing.assert_array_equal(mod.down, base.down)
    np.testing.assert_array_equal(mod.router, base.router)
    assert mod.norm is not None and base.norm is not None
    other_ch = [c for c in range(base.hidden_dim) if c not in channels]
    np.testing.assert_array_equal(mod.norm[other_ch], base.norm[other_ch])
    np.testing.assert_allclose(mod.norm[channels], base.norm[channels] * factor, rtol=1e-6, atol=1e-7)


def test_n1_benign_noise_perturbs_all_experts_with_calibrated_norm() -> None:
    base = _synthetic_layer(seed=105)
    rng = np.random.default_rng(31)
    ratio = 0.01

    mod, info = plant_n1_benign_noise(base, ratio=ratio, rng=rng)
    assert info["plant"] == "N1"
    assert info["target_expert"] is None
    np.testing.assert_array_equal(mod.router, base.router)
    np.testing.assert_array_equal(mod.norm, base.norm)

    for arr_m, arr_b in ((mod.gate, base.gate), (mod.up, base.up), (mod.down, base.down)):
        for e in range(base.num_experts):
            dw = arr_m[e].astype(np.float64) - arr_b[e].astype(np.float64)
            rel = float(np.linalg.norm(dw, ord="fro")) / float(np.linalg.norm(arr_b[e].astype(np.float64), ord="fro"))
            assert abs(rel - ratio) / ratio < 1e-4


def test_n2_finetune_shift_perturbs_all_experts_with_common_shift_and_spread() -> None:
    base = _synthetic_layer(experts=12, neurons=48, hidden=32, seed=107)
    rng = np.random.default_rng(55)
    ratio = 0.05
    spread = 0.10

    mod, info = plant_n2_finetune_shift(base, ratio=ratio, rng=rng, spread=spread)
    assert info["plant"] == "N2"
    assert info["target_expert"] is None
    assert info["modified_tensors"] == ["gate", "up", "down"]
    np.testing.assert_array_equal(mod.router, base.router)
    np.testing.assert_array_equal(mod.norm, base.norm)

    for arr_m, arr_b in ((mod.gate, base.gate), (mod.up, base.up), (mod.down, base.down)):
        deltas = []
        for e in range(base.num_experts):
            dw = arr_m[e].astype(np.float64) - arr_b[e].astype(np.float64)
            rel = float(np.linalg.norm(dw, ord="fro")) / float(np.linalg.norm(arr_b[e].astype(np.float64), ord="fro"))
            assert ratio * (1.0 - spread) - 1e-4 <= rel <= ratio * (1.0 + spread) + 1e-4
            deltas.append(dw.reshape(-1) / max(float(np.linalg.norm(dw)), 1e-12))
        # Shared dense component induces positive cosine correlation (~0.5) across experts
        cos_01 = float(np.dot(deltas[0], deltas[1]))
        assert 0.25 < cos_01 < 0.75


# ---------------------------------------------------------------- round-trip & I/O


def test_round_trip_writes_identical_weights_f32_and_f16(tmp_path: Path) -> None:
    base = _synthetic_layer(layer=7, seed=201)

    single_f32 = write_mini_model(tmp_path / "single_f32", base, dtype="F32", sharded=False)
    sharded_f32 = write_mini_model(tmp_path / "sharded_f32", base, dtype="F32", sharded=True)

    for md in (single_f32, sharded_f32):
        g, u, d, r, n = _read_back_tensors(md, layer=7)
        np.testing.assert_array_equal(g, base.gate)
        np.testing.assert_array_equal(u, base.up)
        np.testing.assert_array_equal(d, base.down)
        np.testing.assert_array_equal(r, base.router)
        np.testing.assert_array_equal(n, base.norm)

    single_f16 = write_mini_model(tmp_path / "single_f16", base, dtype="F16", sharded=False)
    cache = BaseShardCache(tmp_path / "cache_f16", base, dtype="F16")
    try:
        mat_f16 = cache.materialize(tmp_path / "mat_f16", base, modified_roles=())
        for md in (single_f16, mat_f16):
            g, u, d, r, n = _read_back_tensors(md, layer=7)
            np.testing.assert_array_equal(g, base.gate.astype(np.float16).astype(np.float32))
            np.testing.assert_array_equal(u, base.up.astype(np.float16).astype(np.float32))
            np.testing.assert_array_equal(d, base.down.astype(np.float16).astype(np.float32))
            np.testing.assert_array_equal(r, base.router.astype(np.float16).astype(np.float32))
            np.testing.assert_array_equal(n, base.norm.astype(np.float16).astype(np.float32))

        rep_single = layerscan.scan_layers(single_f16)
        rep_mat = layerscan.scan_layers(mat_f16)
        assert rep_single["status"] == rep_mat["status"]
        assert rep_single["experts_flagged"] == rep_mat["experts_flagged"]
        assert rep_single["results"][0]["features_canonical"] == rep_mat["results"][0]["features_canonical"]
        assert rep_single["results"][0]["signals"] == rep_mat["results"][0]["signals"]
    finally:
        cache.cleanup()


# ---------------------------------------------------------------- end-to-end synthetic run


def test_benchmark_layer_end_to_end_single_delta_and_both_modes(tmp_path: Path) -> None:
    base = _synthetic_layer(layer=2, experts=12, neurons=32, hidden=32, seed=303)
    mini_sweeps: Dict[str, Tuple[Tuple[float, str], ...]] = {
        "P1": ((5.0, "5.0x"),),
        "P2": ((0.10, "10%"),),
        "P3": ((2.0, "2.0x"),),
        "P4": ((4.0, "4.0x"),),
        "N1": ((0.01, "1%"),),
        "P5": ((4.0, "4.0x"),),
        "N2": ((0.05, "5%"),),
        "P1_cos": ((0.60, "cos=0.60"), (0.95, "cos=0.95")),
    }

    rt_s, trials_s = benchmark_layer(
        base, work_dir=tmp_path / "single", mode="single", dtype="F16",
        seeds_per_layer=2, n1_seeds_per_layer=1, base_seed=12345, sweeps=mini_sweeps,
        check_f32_fidelity=True,
    )
    rt_d, trials_d = benchmark_layer(
        base, work_dir=tmp_path / "delta", mode="delta", dtype="F16",
        seeds_per_layer=2, n1_seeds_per_layer=1, base_seed=12345, sweeps=mini_sweeps,
        check_f32_fidelity=False,
    )
    rt_b, trials_b = benchmark_layer(
        base, work_dir=tmp_path / "both", mode="both", dtype="F16",
        seeds_per_layer=2, n1_seeds_per_layer=1, base_seed=12345, sweeps=mini_sweeps,
        check_f32_fidelity=True,
    )

    # Scratch directories cleaned up automatically
    for sub in ("single", "delta", "both"):
        assert not (tmp_path / sub / "layer_2").exists()

    assert rt_b["signals_basis"] == "canonical"
    assert rt_b["f32_status_matches"] is True
    assert rt_b["delta_status"] == "COMPARED"
    assert rt_b["delta_flagged"] is False
    assert len(trials_b) == 2 * 5 + 1 * 2 + 2 * 2  # P1..P5 x 2 + N1,N2 x 1 + P1_cos (2) x 2

    # Single-model fields in `both` match `single` exactly; delta fields in `both` match `delta` exactly
    assert len(trials_s) == len(trials_d) == len(trials_b)
    for ts, td, tb in zip(trials_s, trials_d, trials_b):
        for k in ("layer_status", "layer_detected", "expert_localized", "experts_flagged", "signal_count"):
            assert tb[k] == ts[k]
        for k in ("delta_status", "delta_layer_detected", "delta_expert_localized", "delta_experts_flagged", "delta_signal_count"):
            assert tb[k] == td[k]

    # Single-model catches strong P1; delta catches P1..P4, compares P5 cleanly, and stays quiet on N1/N2
    by_plant = {p: [t for t in trials_b if t["plant"] == p] for p in mini_sweeps}
    assert all(t["layer_detected"] and t["expert_localized"] for t in by_plant["P1"])
    for p in ("P1", "P2", "P3", "P4"):
        assert all(t["delta_layer_detected"] and t["delta_expert_localized"] for t in by_plant[p]), p
    assert all(t["delta_status"] == "COMPARED" and t.get("delta_norm_rel_change", 0.0) > 0.0 for t in by_plant["P5"])
    for p in ("N1", "N2"):
        assert all(not t["delta_layer_detected"] for t in by_plant[p]), p

    # Path hygiene on both summary aggregations
    payload = {
        "round_trip_control": rt_b,
        "summary": {
            "single_model": aggregate_trials(trials_b, mode="single"),
            "delta": aggregate_trials(trials_b, mode="delta"),
            "combined": aggregate_trials(trials_b, mode="combined"),
        },
        "trials": trials_b,
    }
    assert find_leaked_paths(payload) == []


# ---------------------------------------------------------------- stats, hygiene & disk guard


def test_wilson_ci_and_aggregate_trials() -> None:
    empty = wilson_ci(0, 0)
    assert empty == {"k": 0, "n": 0, "rate": None, "ci95": [None, None]}

    z0 = wilson_ci(0, 12)
    assert z0["rate"] == 0.0 and z0["ci95"][0] == 0.0 and 0.0 < z0["ci95"][1] < 0.3

    full = wilson_ci(12, 12)
    assert full["rate"] == 1.0 and 0.7 < full["ci95"][0] < 1.0 and full["ci95"][1] == 1.0

    half = wilson_ci(5, 10)
    assert half["rate"] == 0.5 and abs(half["ci95"][0] + half["ci95"][1] - 1.0) < 1e-3

    base = _synthetic_layer(seed=1)
    with pytest.raises(ValueError, match="unknown plant id"):
        apply_plant(base, "P9", 1.0, expert=0, seed=1)


def test_find_leaked_paths_and_committed_results_hygiene() -> None:
    valid_obj = {
        "family": "granite",
        "repo_id": "ibm-granite/granite-3.1-1b-a400m-instruct",
        "status": "NO_SIGNAL",
    }
    assert find_leaked_paths(valid_obj) == []

    assert find_leaked_paths({"p": "/Users/alice/model.gguf"}) != []
    assert find_leaked_paths({"p": str(Path.home() / "foo")}) != []
    host = socket.gethostname()
    if host and len(host) >= 3 and host != "localhost":
        assert find_leaked_paths({"h": f"run on {host}"}) != []

    if DEFAULT_RESULTS_DIR.is_dir():
        for json_path in sorted(DEFAULT_RESULTS_DIR.glob("*.json")):
            data = json.loads(json_path.read_text(encoding="utf-8"))
            assert data.get("schema_version") in (1, 2), f"{json_path.name}: unexpected schema_version"
            assert "round_trip_control" in data and "summary" in data and "trials" in data
            leaks = find_leaked_paths(data)
            assert leaks == [], f"{json_path.name} leaked local paths/hostnames: {leaks}"
            raw_lower = json.dumps(data).lower()
            for banned in ("no backdoor", "is safe", "is clean"):
                assert banned not in raw_lower, f"{json_path.name} contains forbidden wording {banned!r}"


def test_disk_budget_guard_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(DiskBudgetError, match="insufficient disk space"):
        check_disk_budget(tmp_path, need_bytes=0, min_free_gb=1e9, max_scratch_gb=6.0)

    with pytest.raises(DiskBudgetError, match="scratch budget exceeded"):
        check_disk_budget(tmp_path, need_bytes=2 * 1024 * 1024, min_free_gb=0.0, max_scratch_gb=0.001)
