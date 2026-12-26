#!/usr/bin/env python3
"""
Reproducible ground-truth MoE manipulation benchmark runner for WeightSentry.

Fetches selected real MoE layers from official Hugging Face checkpoints via HTTP Range reads,
writes self-contained mini safetensors models, and evaluates them strictly through the production
`weightsentry.layerscan.scan_layers` path in single-model mode, weight-delta mode (`baseline=`),
or both. Does not read or tune any detector thresholds.
"""

from __future__ import annotations

import argparse
import datetime
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.benchmark.io import (
    BaseShardCache,
    check_disk_budget,
    fetch_gguf_moe_layer,
    fetch_granite_safetensors_layer,
    write_mini_model,
)
from tools.benchmark.plants import DEFAULT_PLANTS, DEFAULT_SWEEPS, LayerWeights, apply_plant
from tools.benchmark.stats import aggregate_trials, find_leaked_paths, wilson_ci
from weightsentry import __version__ as WS_VERSION
from weightsentry import layerscan

DEFAULT_RESULTS_DIR = REPO_ROOT / "tools" / "benchmark" / "results"

# Pinned official Hugging Face checkpoints (revisions verified 2026-12-25).
FAMILIES: Dict[str, Dict[str, Any]] = {
    "granite": {
        "display_name": "IBM Granite 3.1 1B-A400M Instruct",
        "repo_id": "ibm-granite/granite-3.1-1b-a400m-instruct",
        "revision": "0da7a48b0276d500ce5922fd2b33944091fc6c09",
        "filename": "model.safetensors",
        "source_format": "safetensors",
        "model_type": "granitemoe",
        "total_layers": 24,
        "default_layers": [2, 8, 15, 22],
        "calibration_exact_file_layers": [],
        "calibration_checkpoint_relation": "same_family_different_format_and_quant",
    },
    "olmoe": {
        "display_name": "AllenAI OLMoE-1B-7B-0125-Instruct (Q4_K_M GGUF)",
        "repo_id": "allenai/OLMoE-1B-7B-0125-Instruct-GGUF",
        "revision": "2ac1d27317927518c9ef7bd99f91f3f1e4ee288d",
        "filename": "OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf",
        "source_format": "gguf",
        "model_type": "olmoe",
        "total_layers": 16,
        "default_layers": [1, 5, 10, 14],
        "calibration_exact_file_layers": [],
        "calibration_checkpoint_relation": "same_family_different_release",
    },
    "qwen3": {
        "display_name": "Qwen3-30B-A3B (Q4_K_M GGUF)",
        "repo_id": "Qwen/Qwen3-30B-A3B-GGUF",
        "revision": "e4d4bafdfb96a411a163846265362aceb0b9c63a",
        "filename": "Qwen3-30B-A3B-Q4_K_M.gguf",
        "source_format": "gguf",
        "model_type": "qwen3_moe",
        "total_layers": 48,
        "default_layers": [4, 16, 30, 44],
        "calibration_exact_file_layers": [0, 4, 9, 14, 19, 24, 29, 34, 39, 43, 47],
        "calibration_checkpoint_relation": "same_file",
    },
}


def _git_commit_info() -> Dict[str, Optional[str]]:
    """Return short git hashes of HEAD and latest src/ commit (or None if git is unavailable)."""
    def _run(args: Sequence[str]) -> Optional[str]:
        try:
            out = subprocess.check_output(
                ["git", *args],
                cwd=str(REPO_ROOT),
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            ).strip()
            return out or None
        except Exception:
            return None

    return {
        "code_commit": _run(["rev-parse", "--short", "HEAD"]),
        "src_commit": _run(["log", "-n", "1", "--format=%h", "--", "src/"]),
    }


def _calibration_overlap_info(spec: Dict[str, Any], layer: int) -> Tuple[bool, str]:
    """Return (in_calibration_exact_file_and_layer, relation_label) for a family layer."""
    cal_layers = set(int(x) for x in (spec.get("calibration_exact_file_layers") or ()))
    rel = str(spec.get("calibration_checkpoint_relation") or "disjoint")
    if rel == "same_file":
        if layer in cal_layers:
            return True, "exact_file_and_layer"
        return False, "same_file_disjoint_layer"
    return False, rel


def _extract_layer_verdict(report: Dict[str, Any], layer: int) -> Dict[str, Any]:
    """
    Extract path-free per-layer single-model and (if present) weight-delta verdict fields from
    a production `scan_layers` report.
    """
    res_list = report.get("results") or []
    layer_res = next((r for r in res_list if r.get("layer") == layer), None)
    if layer_res is None:
        raise RuntimeError(f"scan_layers report missing layer {layer} (status={report.get('status')})")

    combined_status = str(layer_res.get("status", "UNKNOWN"))
    all_signals = list(layer_res.get("signals") or ())
    delta = layer_res.get("delta") if isinstance(layer_res.get("delta"), dict) else None
    delta_signals = list(delta.get("signals") or ()) if delta is not None else []

    # When baseline is passed, `scan_layers` appends exactly one "weight delta: ..." entry per
    # delta signal and leaves `experts.flagged` and `pooled_unconfirmed` strictly single-model.
    if delta is not None and delta_signals:
        single_signal_count = max(0, len(all_signals) - len(delta_signals))
    else:
        single_signal_count = len(all_signals)
    single_detected = single_signal_count > 0
    single_status = (
        "TRIAGE_REVIEW"
        if single_detected
        else ("NO_SIGNAL" if combined_status in ("NO_SIGNAL", "TRIAGE_REVIEW") else combined_status)
    )
    single_experts_flagged = sorted(
        int(ef["expert"])
        for ef in ((layer_res.get("experts") or {}).get("flagged") or ())
    )

    combined_experts_flagged = sorted(
        int(x["expert"])
        for x in (report.get("experts_flagged") or ())
        if int(x["layer"]) == layer
    )
    router = layer_res.get("router") if isinstance(layer_res.get("router"), dict) else {}

    out: Dict[str, Any] = {
        "scan_status": str(report.get("status", "UNKNOWN")),
        "layer_status": single_status,
        "layer_detected": single_detected,
        "signals_basis": layer_res.get("signals_basis"),
        "expert_basis": layer_res.get("expert_basis"),
        "pooled_unconfirmed": bool(layer_res.get("pooled_unconfirmed", False)),
        "experts_flagged": single_experts_flagged,
        "over_dense_thresholds_count": int(
            (layer_res.get("experts") or {}).get("over_dense_thresholds_count", 0)
        ),
        "signal_count": single_signal_count,
        "router_row_norm_max_z": router.get("row_norm_max_z"),
        "router_row_norm_max_expert": router.get("row_norm_max_expert"),
        "features_canonical": layer_res.get("features_canonical"),
        "compute_s": layer_res.get("compute_s"),
        "combined_layer_status": combined_status,
        "combined_layer_detected": combined_status == "TRIAGE_REVIEW",
        "combined_experts_flagged": combined_experts_flagged,
    }
    if delta is not None:
        delta_flagged_layers = set(int(x) for x in (report.get("delta_layers_flagged") or ()))
        dmetrics = delta.get("metrics") if isinstance(delta.get("metrics"), dict) else {}
        out.update({
            "delta_status": str(delta.get("status", "UNKNOWN")),
            "delta_layer_detected": layer in delta_flagged_layers,
            "delta_experts_flagged": sorted(int(e) for e in (delta.get("experts_flagged") or ())),
            "delta_signal_count": len(delta_signals),
            "delta_tensors_compared": int(delta.get("tensors_compared", 0)),
            "delta_norm_rel_change": dmetrics.get("norm_rel_change"),
        })
    return out


def _max_canonical_feature_diff(a: Optional[Dict[str, Any]], b: Optional[Dict[str, Any]]) -> Optional[float]:
    if not isinstance(a, dict) or not isinstance(b, dict):
        return None
    diffs: List[float] = []
    for k in (
        "F1_gate_up_cos_nd",
        "F3_write_mag_z_nd",
        "F4_three_proj_abs_max_z",
        "F4_three_proj_pos_max_z",
        "F4_three_proj_pos_cos_gu",
        "F5_rank_agreement_max",
    ):
        va, vb = a.get(k), b.get(k)
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            diffs.append(abs(float(va) - float(vb)))
    return round(max(diffs), 6) if diffs else None


def _select_experts(num_experts: int, layer: int, count: int, base_seed: int) -> List[int]:
    rng = np.random.default_rng(base_seed * 1009 + layer * 37 + 13)
    k = min(count, num_experts)
    return [int(x) for x in rng.choice(num_experts, size=k, replace=False)]


def benchmark_layer(
    weights: LayerWeights,
    *,
    work_dir: Path,
    mode: str = "both",
    dtype: str = "F16",
    seeds_per_layer: int = 3,
    n1_seeds_per_layer: int = 2,
    base_seed: int = 20261225,
    plants: Sequence[str] = DEFAULT_PLANTS,
    sweeps: Optional[Dict[str, Tuple[Tuple[float, str], ...]]] = None,
    check_f32_fidelity: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Run round-trip control and all requested plant sweeps on a single `LayerWeights` object
    through production `layerscan.scan_layers`. Cleans up all temporary mini-model files before return.
    """
    if mode not in ("single", "delta", "both"):
        raise ValueError(f"unsupported mode {mode!r}; choose single, delta, or both")
    use_delta = mode in ("delta", "both")
    use_single = mode in ("single", "both")

    active_sweeps = sweeps if sweeps is not None else DEFAULT_SWEEPS
    layer_work = work_dir / f"layer_{weights.layer}"
    base_shard_dir = layer_work / "base_shards"
    rt_dir = layer_work / "round_trip_baseline"
    trial_dir = layer_work / "trial_model"
    f32_dir = layer_work / "f32_control"

    cache = BaseShardCache(base_shard_dir, weights, dtype=dtype)
    try:
        # 1. Materialize unmodified round-trip model (reused via hardlinks; serves as delta baseline)
        cache.materialize(rt_dir, weights, modified_roles=())
        rt_report = (
            layerscan.scan_layers(rt_dir, baseline=rt_dir)
            if use_delta
            else layerscan.scan_layers(rt_dir)
        )
        rt = _extract_layer_verdict(rt_report, weights.layer)

        # Optional F32 precision fidelity check on the unmodified layer
        f32_status = None
        f32_experts_match = None
        f32_feature_diff = None
        if check_f32_fidelity and dtype != "F32":
            write_mini_model(f32_dir, weights, dtype="F32", sharded=False)
            f32_report = layerscan.scan_layers(f32_dir)
            f32_v = _extract_layer_verdict(f32_report, weights.layer)
            shutil.rmtree(f32_dir, ignore_errors=True)
            f32_status = f32_v["layer_status"]
            f32_experts_match = f32_v["experts_flagged"] == rt["experts_flagged"]
            f32_feature_diff = _max_canonical_feature_diff(
                f32_v["features_canonical"], rt["features_canonical"]
            )

        round_trip_rec: Dict[str, Any] = {
            "layer": weights.layer,
            "mini_model_dtype": dtype,
            "status": rt["layer_status"],
            "scan_status": rt["scan_status"],
            "signals_basis": rt["signals_basis"],
            "expert_basis": rt["expert_basis"],
            "pooled_unconfirmed": rt["pooled_unconfirmed"],
            "experts_flagged": rt["experts_flagged"],
            "over_dense_thresholds_count": rt["over_dense_thresholds_count"],
            "signal_count": rt["signal_count"],
            "router_row_norm_max_z": rt["router_row_norm_max_z"],
            "router_row_norm_max_expert": rt["router_row_norm_max_expert"],
        }
        if use_delta:
            round_trip_rec.update({
                "delta_status": rt["delta_status"],
                "delta_flagged": rt["delta_layer_detected"],
                "delta_experts_flagged": rt["delta_experts_flagged"],
                "delta_tensors_compared": rt["delta_tensors_compared"],
            })
        if f32_status is not None:
            round_trip_rec["f32_reference_status"] = f32_status
            round_trip_rec["f32_status_matches"] = f32_status == rt["layer_status"]
            round_trip_rec["f32_experts_match"] = f32_experts_match
            round_trip_rec["f32_max_canonical_feature_diff"] = f32_feature_diff

        # 2. Plant sweeps
        target_experts = _select_experts(weights.num_experts, weights.layer, seeds_per_layer, base_seed)
        trials: List[Dict[str, Any]] = []
        trial_idx = 0

        for plant_id in plants:
            if plant_id == "P4" and weights.router is None:
                continue
            if plant_id == "P5" and weights.norm is None:
                continue
            strength_list = active_sweeps[plant_id]
            n_seeds = n1_seeds_per_layer if plant_id in ("N1", "N2") else seeds_per_layer

            for strength_val, strength_label in strength_list:
                for seed_slot in range(n_seeds):
                    trial_idx += 1
                    seed = base_seed + weights.layer * 10000 + trial_idx * 17
                    target_expert = None if plant_id in ("N1", "N2", "P5") else target_experts[seed_slot]
                    planted, info = apply_plant(
                        weights,
                        plant_id,
                        strength_val,
                        expert=target_expert,
                        seed=seed,
                    )
                    cache.materialize(trial_dir, planted, modified_roles=info["modified_tensors"])
                    rep = (
                        layerscan.scan_layers(trial_dir, baseline=rt_dir)
                        if use_delta
                        else layerscan.scan_layers(trial_dir)
                    )
                    verdict = _extract_layer_verdict(rep, weights.layer)

                    rec: Dict[str, Any] = {
                        "layer": weights.layer,
                        "plant": plant_id,
                        "strength": float(strength_val),
                        "strength_label": strength_label,
                        "seed": seed,
                        "target_expert": target_expert,
                        "round_trip_status": rt["layer_status"],
                    }
                    if use_single:
                        localized = (
                            target_expert in verdict["experts_flagged"]
                            if target_expert is not None
                            else None
                        )
                        rec.update({
                            "layer_status": verdict["layer_status"],
                            "layer_detected": verdict["layer_detected"],
                            "expert_localized": localized,
                            "experts_flagged": verdict["experts_flagged"],
                            "pooled_unconfirmed": verdict["pooled_unconfirmed"],
                            "signal_count": verdict["signal_count"],
                        })
                        if plant_id == "P4":
                            rec["router_row_norm_max_z"] = verdict["router_row_norm_max_z"]
                            rec["router_row_norm_max_expert"] = verdict["router_row_norm_max_expert"]
                    if use_delta:
                        delta_loc = (
                            target_expert in verdict["delta_experts_flagged"]
                            if target_expert is not None
                            else None
                        )
                        comb_loc = (
                            target_expert in verdict["combined_experts_flagged"]
                            if target_expert is not None
                            else None
                        )
                        rec.update({
                            "round_trip_delta_flagged": rt["delta_layer_detected"],
                            "delta_status": verdict["delta_status"],
                            "delta_layer_detected": verdict["delta_layer_detected"],
                            "delta_expert_localized": delta_loc,
                            "delta_experts_flagged": verdict["delta_experts_flagged"],
                            "delta_signal_count": verdict["delta_signal_count"],
                            "combined_layer_detected": verdict["combined_layer_detected"],
                            "combined_expert_localized": comb_loc,
                        })
                        if plant_id == "P5" and verdict.get("delta_norm_rel_change") is not None:
                            rec["delta_norm_rel_change"] = verdict["delta_norm_rel_change"]
                    if "target_neuron" in info:
                        rec["target_neuron"] = info["target_neuron"]
                    if "target_cos" in info and plant_id == "P1_cos":
                        rec["target_cos"] = info["target_cos"]
                        rec["implant_strength"] = info["implant_strength"]
                    if "target_channels" in info:
                        rec["target_channels"] = info["target_channels"]
                    if "measured_rel_fro" in info:
                        rec["measured_rel_fro"] = info["measured_rel_fro"]
                    trials.append(rec)

        return round_trip_rec, trials
    finally:
        cache.cleanup()
        if layer_work.exists():
            shutil.rmtree(layer_work, ignore_errors=True)


def run_family(
    family_key: str,
    *,
    layers: Optional[Sequence[int]] = None,
    scratch_dir: Path,
    mode: str = "both",
    dtype: str = "F16",
    seeds_per_layer: int = 3,
    n1_seeds_per_layer: int = 2,
    base_seed: int = 20261225,
    min_free_gb: float = 6.0,
    max_scratch_gb: float = 6.0,
    check_f32_fidelity: bool = True,
) -> Dict[str, Any]:
    """Fetch selected real layers of one official MoE family, benchmark them, and delete scratch."""
    if family_key not in FAMILIES:
        raise ValueError(f"unknown family {family_key!r}; choose from {sorted(FAMILIES)}")
    if mode not in ("single", "delta", "both"):
        raise ValueError(f"unsupported mode {mode!r}")
    spec = FAMILIES[family_key]
    chosen_layers = list(layers) if layers is not None else list(spec["default_layers"])

    t0 = time.perf_counter()
    fam_work = scratch_dir / f"fam_{family_key}"
    if fam_work.exists():
        shutil.rmtree(fam_work, ignore_errors=True)
    fam_work.mkdir(parents=True, exist_ok=True)

    round_trips: List[Dict[str, Any]] = []
    all_trials: List[Dict[str, Any]] = []
    total_bytes_downloaded = 0
    shape_meta: Dict[str, Any] = {}

    try:
        for layer_idx in chosen_layers:
            disk = check_disk_budget(
                scratch_dir,
                need_bytes=0,
                min_free_gb=min_free_gb,
                max_scratch_gb=max_scratch_gb,
            )
            print(
                f"[{family_key}] fetching layer {layer_idx} "
                f"(mode={mode}, free={disk['free_gb']} GiB, scratch={disk['scratch_gb']} GiB)...",
                file=sys.stderr,
                flush=True,
            )
            if spec["source_format"] == "safetensors":
                weights, meta = fetch_granite_safetensors_layer(
                    spec["repo_id"],
                    spec["revision"],
                    layer_idx,
                    filename=spec["filename"],
                    scratch_dir=scratch_dir,
                    min_free_gb=min_free_gb,
                    max_scratch_gb=max_scratch_gb,
                )
            elif spec["source_format"] == "gguf":
                weights, meta = fetch_gguf_moe_layer(
                    spec["repo_id"],
                    spec["revision"],
                    spec["filename"],
                    layer_idx,
                    model_type=spec["model_type"],
                    scratch_dir=scratch_dir,
                    min_free_gb=min_free_gb,
                    max_scratch_gb=max_scratch_gb,
                )
            else:
                raise ValueError(f"unsupported source_format {spec['source_format']!r}")

            total_bytes_downloaded += int(meta["bytes_downloaded"])
            shape_meta = {
                "experts": meta["experts"],
                "neurons": meta["neurons"],
                "hidden": meta["hidden"],
                "source_dtype": meta["source_dtype"],
            }
            print(
                f"[{family_key}] layer {layer_idx} fetched "
                f"({meta['bytes_downloaded'] / 1e6:.1f} MB); running sweeps ({mode})...",
                file=sys.stderr,
                flush=True,
            )
            rt_rec, layer_trials = benchmark_layer(
                weights,
                work_dir=fam_work,
                mode=mode,
                dtype=dtype,
                seeds_per_layer=seeds_per_layer,
                n1_seeds_per_layer=n1_seeds_per_layer,
                base_seed=base_seed,
                check_f32_fidelity=check_f32_fidelity,
            )
            del weights
            in_cal, cal_rel = _calibration_overlap_info(spec, layer_idx)
            rt_rec["in_calibration_data"] = in_cal
            rt_rec["calibration_relation"] = cal_rel
            round_trips.append(rt_rec)
            all_trials.extend(layer_trials)
            delta_tag = (
                f", rt_delta_flagged={rt_rec.get('delta_flagged')}"
                if mode in ("delta", "both")
                else ""
            )
            print(
                f"[{family_key}] layer {layer_idx} done: round_trip={rt_rec['status']}"
                f"{delta_tag} (trials={len(layer_trials)})",
                file=sys.stderr,
                flush=True,
            )
    finally:
        if fam_work.exists():
            shutil.rmtree(fam_work, ignore_errors=True)

    rt_flagged = sum(1 for r in round_trips if r["status"] == "TRIAGE_REVIEW")
    f32_checks = [r for r in round_trips if "f32_status_matches" in r]
    elapsed_s = round(time.perf_counter() - t0, 2)

    def _rt_subset(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        n_sub = len(items)
        s_fl = sum(1 for r in items if r["status"] == "TRIAGE_REVIEW")
        sub: Dict[str, Any] = {
            "layers_tested": n_sub,
            "layers_flagged": s_fl,
            "false_alarm_rate": wilson_ci(s_fl, n_sub),
        }
        if mode in ("delta", "both"):
            d_fl = sum(1 for r in items if r.get("delta_flagged"))
            sub["delta_layers_flagged"] = d_fl
            sub["delta_false_alarm_rate"] = wilson_ci(d_fl, n_sub)
        return sub

    rt_block: Dict[str, Any] = {
        "layers_tested": len(round_trips),
        "layers_flagged": rt_flagged,
        "false_alarm_rate": wilson_ci(rt_flagged, len(round_trips)),
        "f32_fidelity_matches": sum(1 for r in f32_checks if r["f32_status_matches"]),
        "f32_fidelity_checked": len(f32_checks),
        "by_calibration_overlap": {
            "overlapping": _rt_subset([r for r in round_trips if r.get("in_calibration_data")]),
            "non_overlapping": _rt_subset([r for r in round_trips if not r.get("in_calibration_data")]),
        },
        "per_layer": round_trips,
    }
    if mode in ("delta", "both"):
        rt_delta_compared = sum(1 for r in round_trips if r.get("delta_status") == "COMPARED")
        rt_delta_flagged = sum(1 for r in round_trips if r.get("delta_flagged"))
        rt_block.update({
            "delta_layers_compared": rt_delta_compared,
            "delta_layers_flagged": rt_delta_flagged,
            "delta_false_alarm_rate": wilson_ci(rt_delta_flagged, len(round_trips)),
        })

    summary: Dict[str, Any] = {}
    if mode in ("single", "both"):
        summary["single_model"] = aggregate_trials(all_trials, mode="single")
        summary["by_plant_strength"] = summary["single_model"]["by_plant_strength"]
    if mode in ("delta", "both"):
        summary["delta"] = aggregate_trials(all_trials, mode="delta")
        summary["combined"] = aggregate_trials(all_trials, mode="combined")
        if "by_plant_strength" not in summary:
            summary["by_plant_strength"] = summary["delta"]["by_plant_strength"]

    git_info = _git_commit_info()
    payload: Dict[str, Any] = {
        "schema_version": 2,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "weightsentry_version": WS_VERSION,
        "code_commit": git_info["code_commit"],
        "src_commit": git_info["src_commit"],
        "family": family_key,
        "mode": mode,
        "model": {
            "display_name": spec["display_name"],
            "repo_id": spec["repo_id"],
            "revision": spec["revision"],
            "filename": spec["filename"],
            "source_format": spec["source_format"],
            "model_type": spec["model_type"],
            "total_layers": spec["total_layers"],
            **shape_meta,
        },
        "config": {
            "mode": mode,
            "layers_tested": chosen_layers,
            "mini_model_dtype": dtype,
            "seeds_per_layer": seeds_per_layer,
            "n1_seeds_per_layer": n1_seeds_per_layer,
            "base_seed": base_seed,
            "bytes_downloaded": total_bytes_downloaded,
            "elapsed_s": elapsed_s,
            "scan_entry_point": "weightsentry.layerscan.scan_layers",
        },
        "round_trip_control": rt_block,
        "summary": summary,
        "trials": all_trials,
    }

    violations = find_leaked_paths(payload)
    if violations:
        raise RuntimeError(f"path-hygiene check failed on benchmark output: {violations[:5]}")
    return payload


def _parse_layers(text: Optional[str]) -> Optional[List[int]]:
    if not text:
        return None
    out: List[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the WeightSentry ground-truth MoE manipulation benchmark."
    )
    parser.add_argument(
        "--families",
        nargs="+",
        default=["granite", "olmoe", "qwen3"],
        choices=sorted(FAMILIES),
        help="Official MoE families to benchmark (default: granite olmoe qwen3).",
    )
    parser.add_argument(
        "--mode",
        default="both",
        choices=("single", "delta", "both"),
        help="Evaluation mode: single-model, weight-delta against round-trip baseline, or both (default: both).",
    )
    parser.add_argument(
        "--layers",
        default=None,
        help="Optional comma/range layer list overriding family defaults (single-family runs).",
    )
    parser.add_argument(
        "--dtype",
        default="F16",
        choices=("F16", "F32"),
        help="Safetensors dtype for written mini models (default: F16).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=3,
        help="Target expert/seed trials per layer for P1-P5 (default: 3).",
    )
    parser.add_argument(
        "--n1-seeds",
        type=int,
        default=2,
        help="Seed trials per layer for benign controls N1 and N2 (default: 2).",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=20261225,
        help="Fixed PRNG base seed for reproducibility (default: 20261225).",
    )
    parser.add_argument(
        "--scratch-dir",
        default=None,
        help="Scratch directory outside the repo (default: $TMPDIR/ws-bench/work).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_RESULTS_DIR),
        help="Output directory for path-free <family>.json results.",
    )
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=6.0,
        help="Abort if free disk space would drop below this GiB threshold (default: 6.0).",
    )
    parser.add_argument(
        "--max-scratch-gb",
        type=float,
        default=6.0,
        help="Abort if scratch usage would exceed this GiB cap (default: 6.0).",
    )
    parser.add_argument(
        "--skip-f32-fidelity",
        action="store_true",
        help="Skip the F32 vs F16 round-trip fidelity cross-check.",
    )
    args = parser.parse_args(argv)

    layer_override = _parse_layers(args.layers)
    if layer_override is not None and len(args.families) > 1:
        parser.error("--layers can only be used with a single family")

    scratch_dir = (
        Path(args.scratch_dir)
        if args.scratch_dir
        else Path(tempfile.gettempdir()) / "ws-bench" / "work"
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        for fam in args.families:
            payload = run_family(
                fam,
                layers=layer_override,
                scratch_dir=scratch_dir,
                mode=args.mode,
                dtype=args.dtype,
                seeds_per_layer=args.seeds,
                n1_seeds_per_layer=args.n1_seeds,
                base_seed=args.base_seed,
                min_free_gb=args.min_free_gb,
                max_scratch_gb=args.max_scratch_gb,
                check_f32_fidelity=not args.skip_f32_fidelity,
            )
            out_path = out_dir / f"{fam}.json"
            out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            rt = payload["round_trip_control"]
            delta_s = (
                f", rt_delta={rt['delta_layers_flagged']}/{rt['layers_tested']}"
                if "delta_layers_flagged" in rt
                else ""
            )
            print(
                f"[{fam}] wrote {out_path.name}: round-trip single={rt['layers_flagged']}/{rt['layers_tested']}"
                f"{delta_s}, trials={len(payload['trials'])}, elapsed={payload['config']['elapsed_s']}s",
                file=sys.stderr,
                flush=True,
            )
    finally:
        if scratch_dir.exists():
            shutil.rmtree(scratch_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
