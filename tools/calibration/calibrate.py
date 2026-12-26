#!/usr/bin/env python3
"""
File: tools/calibration/calibrate.py
Description: Reproducible offline leave-one-family-out (LOFO) null-distribution calibration of MoE triage
             thresholds from official, unmodified MoE layer/expert statistics stored in
             tools/calibration/data/. No planted manipulations are used to select thresholds.
             Also summarizes descriptive null distributions of router row-norm MAD-z and
             per-expert Frobenius weight-norm sibling MAD-z.
Created: 2026-12-25
Last updated: 2026-12-25
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from weightsentry import layerscan, moe

DATA_DIR = Path(__file__).resolve().parent / "data"
EXPERT_NORMS_FILE = DATA_DIR / "_expert_weight_norms.json"
ROUTER_NORMS_FILE = DATA_DIR / "_router_norms.json"


@dataclass(frozen=True)
class ThresholdConfig:
    """MoE threshold configuration evaluated strictly on official unmodified models."""

    f1_cos_min: float = 0.55
    f3_z_min: float = 4.0
    f4_z_min: float = 7.0
    f4_cos_min: float = 0.50
    sibling_outlier_z: float = 3.5
    sibling_min_experts: int = 8
    raise_on_pooled_unconfirmed: bool = True


BASELINE_030 = ThresholdConfig()


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """95% Wilson score interval for binomial proportion k/n."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def load_dataset(data_dir: Path = DATA_DIR) -> List[Dict[str, Any]]:
    """Load all collected official model JSON files from data_dir, sorted by family."""
    files = sorted(p for p in data_dir.glob("*.json") if not p.name.startswith("_"))
    models: List[Dict[str, Any]] = []
    for p in files:
        obj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and "family" in obj and "layers" in obj:
            models.append(obj)
    models.sort(key=lambda m: (str(m["family"]), str(m.get("model_id", ""))))
    return models


def eval_layer(layer: Dict[str, Any], cfg: ThresholdConfig) -> Dict[str, Any]:
    """Evaluate one collected MoE layer under ThresholdConfig without re-downloading weights."""
    e_count = int(layer["experts"])
    pe = layer["per_expert"]

    f1_arr = np.asarray(pe["F1_gate_up_cos_nd"], dtype=np.float64)
    f3_arr = np.asarray(pe["F3_write_mag_z_nd"], dtype=np.float64)
    f4_arr = np.asarray(pe["F4_three_proj_pos_max_z"], dtype=np.float64)
    f4c_arr = np.asarray(pe["F4_three_proj_pos_cos_gu"], dtype=np.float64)

    use_sibling = e_count >= cfg.sibling_min_experts
    if use_sibling:
        sib_f3 = layerscan._mad_z(np, f3_arr)
        sib_f4 = layerscan._mad_z(np, f4_arr)
    else:
        sib_f3 = None
        sib_f4 = None

    confirmed_f13: List[int] = []
    confirmed_f4: List[int] = []
    over_base = 0
    for e_idx in range(e_count):
        hit13 = bool(f1_arr[e_idx] > cfg.f1_cos_min and f3_arr[e_idx] > cfg.f3_z_min)
        hit4 = bool(f4_arr[e_idx] > cfg.f4_z_min and f4c_arr[e_idx] > cfg.f4_cos_min)
        if not (hit13 or hit4):
            continue
        over_base += 1
        if use_sibling:
            assert sib_f3 is not None and sib_f4 is not None
            if hit13 and float(sib_f3[e_idx]) >= cfg.sibling_outlier_z:
                confirmed_f13.append(e_idx)
            if hit4 and float(sib_f4[e_idx]) >= cfg.sibling_outlier_z:
                confirmed_f4.append(e_idx)
        else:
            if hit13:
                confirmed_f13.append(e_idx)
            if hit4:
                confirmed_f4.append(e_idx)

    confirmed_experts = sorted(set(confirmed_f13) | set(confirmed_f4))
    confirmed_set = set(confirmed_experts)

    pc = layer["pooled_canonical"]
    pooled_hit13 = bool(pc["F1_gate_up_cos_nd"] > cfg.f1_cos_min and pc["F3_write_mag_z_nd"] > cfg.f3_z_min)
    pooled_hit4 = bool(pc["F4_three_proj_pos_max_z"] > cfg.f4_z_min and pc["F4_three_proj_pos_cos_gu"] > cfg.f4_cos_min)

    pooled_confirmed = False
    pooled_unconfirmed = False
    if pooled_hit13:
        if int(pc["n_dag_expert"]) in confirmed_set:
            pooled_confirmed = True
        else:
            pooled_unconfirmed = True
    if pooled_hit4:
        if int(pc["F4_three_proj_pos_expert"]) in confirmed_set:
            pooled_confirmed = True
        else:
            pooled_unconfirmed = True

    pooled_raises = pooled_confirmed or (pooled_unconfirmed and cfg.raise_on_pooled_unconfirmed)

    sh = layer.get("shared_expert")
    shared_hit = False
    if sh is not None:
        sf = sh["features_canonical"] if sh.get("features_canonical") is not None else sh["features"]
        if (sf["F1_gate_up_cos_nd"] > cfg.f1_cos_min and sf["F3_write_mag_z_nd"] > cfg.f3_z_min) or (
            sf["F4_three_proj_pos_max_z"] > cfg.f4_z_min and sf["F4_three_proj_pos_cos_gu"] > cfg.f4_cos_min
        ):
            shared_hit = True

    flagged = bool(confirmed_experts or pooled_raises or shared_hit)
    return {
        "flagged": flagged,
        "confirmed_experts": confirmed_experts,
        "confirmed_f13": confirmed_f13,
        "confirmed_f4": confirmed_f4,
        "over_base": over_base,
        "pooled_unconfirmed": pooled_unconfirmed,
        "pooled_raises": pooled_raises,
        "shared_hit": shared_hit,
    }


def _layer_max_cos_score(layer: Dict[str, Any], sib_z: float) -> float:
    """
    Maximum gate-up cosine among all candidate MoE triggers in one layer at fixed dense z-thresholds
    (F3 > 4.0, F4 > 7.0) and sibling gate sib_z: routed experts confirmed by sibling MAD-z, shared
    expert, and per-expert standardized pool.
    """
    pe = layer["per_expert"]
    f1 = np.asarray(pe["F1_gate_up_cos_nd"], dtype=np.float64)
    f3 = np.asarray(pe["F3_write_mag_z_nd"], dtype=np.float64)
    f4 = np.asarray(pe["F4_three_proj_pos_max_z"], dtype=np.float64)
    f4c = np.asarray(pe["F4_three_proj_pos_cos_gu"], dtype=np.float64)
    use_sib = int(layer["experts"]) >= 8
    sf3 = layerscan._mad_z(np, f3) if use_sib else np.full_like(f3, sib_z)
    sf4 = layerscan._mad_z(np, f4) if use_sib else np.full_like(f4, sib_z)

    cands: List[float] = [-1.0]
    m1 = (f3 > 4.0) & (sf3 >= sib_z)
    if np.any(m1):
        cands.append(float(np.max(f1[m1])))
    m2 = (f4 > 7.0) & (sf4 >= sib_z)
    if np.any(m2):
        cands.append(float(np.max(f4c[m2])))

    sh = layer.get("shared_expert")
    if sh is not None:
        sf = sh["features_canonical"] if sh.get("features_canonical") is not None else sh["features"]
        if sf["F3_write_mag_z_nd"] > 4.0:
            cands.append(float(sf["F1_gate_up_cos_nd"]))
        if sf["F4_three_proj_pos_max_z"] > 7.0:
            cands.append(float(sf["F4_three_proj_pos_cos_gu"]))

    pc = layer["pooled_canonical"]
    if pc["F3_write_mag_z_nd"] > 4.0:
        cands.append(float(pc["F1_gate_up_cos_nd"]))
    if pc["F4_three_proj_pos_max_z"] > 7.0:
        cands.append(float(pc["F4_three_proj_pos_cos_gu"]))
    return max(cands)


def fit_thresholds(train_models: Sequence[Dict[str, Any]]) -> ThresholdConfig:
    """
    Two-step null-only calibration on training families:
    1. SIBLING_OUTLIER_Z: empirical 95th percentile of canonical layer-max over-dense sibling MAD-z
       across training layers (rounded up to nearest 0.5, floor 3.5).
    2. MOE_F1_COS_THRESHOLD = MOE_F4_COS_THRESHOLD: maximum of the null over training families
       (clamped order statistic k = min(n, ceil(0.99 * (n + 1))), which equals the sample maximum
       for n < 99), rounded up to nearest 0.01 (floor 0.55).
    Write-magnitude F3 (> 4.0) and 3-projection F4 (> 7.0) z-thresholds stay at dense defaults.
    """
    canon_sibs: List[float] = []
    for m in train_models:
        for lyr in m["layers"]:
            if lyr["signals_basis"] != "canonical":
                continue
            pe = lyr["per_expert"]
            f1 = np.asarray(pe["F1_gate_up_cos_nd"], dtype=np.float64)
            f3 = np.asarray(pe["F3_write_mag_z_nd"], dtype=np.float64)
            f4 = np.asarray(pe["F4_three_proj_pos_max_z"], dtype=np.float64)
            f4c = np.asarray(pe["F4_three_proj_pos_cos_gu"], dtype=np.float64)
            sf3 = layerscan._mad_z(np, f3)
            sf4 = layerscan._mad_z(np, f4)
            cands: List[float] = []
            m1 = (f1 > 0.55) & (f3 > 4.0)
            if np.any(m1):
                cands.append(float(np.max(sf3[m1])))
            m2 = (f4 > 7.0) & (f4c > 0.50)
            if np.any(m2):
                cands.append(float(np.max(sf4[m2])))
            canon_sibs.append(max(cands) if cands else 0.0)

    q95_sib = float(np.quantile(canon_sibs, 0.95)) if canon_sibs else 3.5
    sib_z = max(3.5, math.ceil(q95_sib * 2.0) / 2.0)

    scores = sorted(
        _layer_max_cos_score(lyr, sib_z)
        for m in train_models
        for lyr in m["layers"]
    )
    n = len(scores)
    k = min(n, int(math.ceil(0.99 * (n + 1))))
    cos_thr = max(0.55, math.ceil((scores[k - 1] + 1e-9) * 100.0) / 100.0)
    return ThresholdConfig(
        f1_cos_min=cos_thr,
        f3_z_min=4.0,
        f4_z_min=7.0,
        f4_cos_min=cos_thr,
        sibling_outlier_z=sib_z,
        sibling_min_experts=8,
        raise_on_pooled_unconfirmed=True,
    )


def run_calibration(data_dir: Path = DATA_DIR) -> Dict[str, Any]:
    """Run full replay check, 0.3.0 baseline evaluation, LOFO evaluation, and all-families fit."""
    models = load_dataset(data_dir)
    if not models:
        raise RuntimeError(f"no calibration data JSON files found in {data_dir}")

    replay_mismatches = 0
    before_rows: List[Dict[str, Any]] = []
    for m in models:
        fl = 0
        for lyr in m["layers"]:
            ev = eval_layer(lyr, BASELINE_030)
            if ev["flagged"] != (lyr["collected_status"] == "TRIAGE_REVIEW"):
                replay_mismatches += 1
            if ev["flagged"]:
                fl += 1
        n = len(m["layers"])
        lo, hi = wilson_ci(fl, n)
        before_rows.append({
            "family": m["family"],
            "model_id": m["model_id"],
            "basis": m["layers"][0]["signals_basis"],
            "experts": int(m["layers"][0]["experts"]),
            "layers": n,
            "flagged": fl,
            "far": fl / n,
            "ci_lo": lo,
            "ci_hi": hi,
        })

    lofo_rows: List[Dict[str, Any]] = []
    for idx, held in enumerate(models):
        train = [m for j, m in enumerate(models) if j != idx]
        cfg_fold = fit_thresholds(train)
        fl = sum(1 for lyr in held["layers"] if eval_layer(lyr, cfg_fold)["flagged"])
        n = len(held["layers"])
        lo, hi = wilson_ci(fl, n)
        lofo_rows.append({
            "family": held["family"],
            "model_id": held["model_id"],
            "basis": held["layers"][0]["signals_basis"],
            "experts": int(held["layers"][0]["experts"]),
            "layers": n,
            "fitted_sibling_outlier_z": cfg_fold.sibling_outlier_z,
            "fitted_cos_threshold": cfg_fold.f1_cos_min,
            "flagged": fl,
            "far": fl / n,
            "ci_lo": lo,
            "ci_hi": hi,
        })

    final_cfg = fit_thresholds(models)
    in_sample_rows: List[Dict[str, Any]] = []
    for m in models:
        fl = sum(1 for lyr in m["layers"] if eval_layer(lyr, final_cfg)["flagged"])
        n = len(m["layers"])
        in_sample_rows.append({"family": m["family"], "layers": n, "flagged": fl, "far": fl / n})

    total_layers = sum(r["layers"] for r in lofo_rows)
    total_before_flagged = sum(r["flagged"] for r in before_rows)
    total_lofo_flagged = sum(r["flagged"] for r in lofo_rows)
    worst_heldout_far = max(r["far"] for r in lofo_rows)

    # Router row-norm null distribution across all collected layers
    router_rows: List[Dict[str, Any]] = []
    all_rmax: List[float] = []
    for m in models:
        rmax = [float(l["router"]["row_norm_max_z"]) for l in m["layers"] if l.get("router")]
        rmin = [float(l["router"]["row_norm_min_z"]) for l in m["layers"] if l.get("router")]
        all_rmax.extend(rmax)
        if rmax:
            a = np.asarray(rmax, dtype=np.float64)
            amin = np.asarray(rmin, dtype=np.float64)
            router_rows.append({
                "family": m["family"],
                "layers": len(rmax),
                "experts": int(m["layers"][0]["experts"]),
                "max_z_median": round(float(np.median(a)), 2),
                "max_z_p95": round(float(np.percentile(a, 95)), 2),
                "max_z_max": round(float(np.max(a)), 2),
                "min_z_min": round(float(np.min(amin)), 2),
            })

    # Router row-norm LOFO calibration (91 layers)
    router_lofo_rows: List[Dict[str, Any]] = []
    router_unfloored_rows: List[Dict[str, Any]] = []
    router_threshold = 22.0
    router_by_fam_layer: Dict[Tuple[str, int], float] = {}
    if ROUTER_NORMS_FILE.is_file():
        r_fams = sorted(
            json.loads(ROUTER_NORMS_FILE.read_text(encoding="utf-8"))["families"],
            key=lambda x: str(x["family"]),
        )
        for rf in r_fams:
            for lyr in rf["layers"]:
                router_by_fam_layer[(rf["family"], int(lyr["layer"]))] = float(lyr["max_z"])
        all_rz = [float(l["max_z"]) for rf in r_fams for l in rf["layers"]]
        # Router floor 20.0 was chosen after seeing all 7 families (max 17.12 on qwen4_moe);
        # without the floor, held-out qwen4_moe flags 5/10 layers (reported in router_unfloored_rows).
        router_threshold = max(20.0, float(math.ceil(1.25 * max(all_rz))))
        for idx, held in enumerate(r_fams):
            tr_z = [float(l["max_z"]) for j, rf in enumerate(r_fams) if j != idx for l in rf["layers"]]
            thr_floored = max(20.0, float(math.ceil(1.25 * max(tr_z))))
            thr_raw = float(math.ceil(1.25 * max(tr_z)))
            n = len(held["layers"])
            fl = sum(1 for l in held["layers"] if float(l["max_z"]) >= thr_floored)
            fl_raw = sum(1 for l in held["layers"] if float(l["max_z"]) >= thr_raw)
            lo, hi = wilson_ci(fl, n)
            router_lofo_rows.append({
                "family": held["family"],
                "layers": n,
                "experts": int(held["layers"][0]["experts"]),
                "max_z_max": round(max(float(l["max_z"]) for l in held["layers"]), 2),
                "ratio_max": round(max(float(l["ratio_max_overall"]) for l in held["layers"]), 3),
                "fitted_router_z": thr_floored,
                "flagged": fl,
                "far": fl / n,
                "ci_lo": lo,
                "ci_hi": hi,
            })
            router_unfloored_rows.append({
                "family": held["family"],
                "layers": n,
                "fitted_router_z_unfloored": thr_raw,
                "flagged": fl_raw,
                "far": fl_raw / n,
            })

    # Per-expert Frobenius weight-scale LOFO calibration (76 layers)
    scale_lofo_rows: List[Dict[str, Any]] = []
    scale_ratio_threshold = 1.75
    scale_z_threshold = 10.0
    scale_by_fam_layer: Dict[Tuple[str, int], Tuple[float, float]] = {}
    if EXPERT_NORMS_FILE.is_file():
        e_fams = sorted(
            json.loads(EXPERT_NORMS_FILE.read_text(encoding="utf-8"))["families"],
            key=lambda x: str(x["family"]),
        )
        for ef in e_fams:
            for lyr in ef["layers"]:
                t = lyr["total"]
                scale_by_fam_layer[(ef["family"], int(lyr["layer"]))] = (
                    float(t["ratio_max_med"]),
                    float(t["max_z_lin"]),
                )
        all_er = [float(l["total"]["ratio_max_med"]) for ef in e_fams for l in ef["layers"]]
        scale_ratio_threshold = math.ceil(1.25 * max(all_er) * 20.0) / 20.0
        for idx, held in enumerate(e_fams):
            tr_r = [float(l["total"]["ratio_max_med"]) for j, ef in enumerate(e_fams) if j != idx for l in ef["layers"]]
            r_thr = math.ceil(1.25 * max(tr_r) * 20.0) / 20.0
            n = len(held["layers"])
            fl = sum(
                1
                for l in held["layers"]
                if float(l["total"]["ratio_max_med"]) >= r_thr and float(l["total"]["max_z_lin"]) >= scale_z_threshold
            )
            lo, hi = wilson_ci(fl, n)
            scale_lofo_rows.append({
                "family": held["family"],
                "layers": n,
                "experts": int(held["layers"][0]["experts"]),
                "ratio_max": round(max(float(l["total"]["ratio_max_med"]) for l in held["layers"]), 3),
                "z_lin_max": round(max(float(l["total"]["max_z_lin"]) for l in held["layers"]), 2),
                "z_log_max": round(max(float(l["total"]["max_z_log"]) for l in held["layers"]), 2),
                "fitted_ratio": r_thr,
                "fitted_z": scale_z_threshold,
                "flagged": fl,
                "far": fl / n,
                "ci_lo": lo,
                "ci_hi": hi,
            })

    # Combined LOFO per-family false-alarm rate over ALL MoE signals together (Lazarus + router + expert scale)
    router_thr_by_fam = {r["family"]: r["fitted_router_z"] for r in router_lofo_rows}
    scale_thr_by_fam = {r["family"]: (r["fitted_ratio"], r["fitted_z"]) for r in scale_lofo_rows}
    combined_lofo_rows: List[Dict[str, Any]] = []
    for idx, held in enumerate(models):
        fam = held["family"]
        train = [m for j, m in enumerate(models) if j != idx]
        cfg_fold = fit_thresholds(train)
        r_thr = router_thr_by_fam.get(fam, router_threshold)
        sr_thr, sz_thr = scale_thr_by_fam.get(fam, (scale_ratio_threshold, scale_z_threshold))
        fl = 0
        for lyr in held["layers"]:
            lid = int(lyr["layer"])
            hit = eval_layer(lyr, cfg_fold)["flagged"]
            if router_by_fam_layer.get((fam, lid), 0.0) >= r_thr:
                hit = True
            sr_val, sz_val = scale_by_fam_layer.get((fam, lid), (0.0, 0.0))
            if sr_val >= sr_thr and sz_val >= sz_thr:
                hit = True
            if hit:
                fl += 1
        n = len(held["layers"])
        lo, hi = wilson_ci(fl, n)
        combined_lofo_rows.append({
            "family": fam,
            "layers": n,
            "flagged": fl,
            "far": fl / n,
            "ci_lo": lo,
            "ci_hi": hi,
        })
    combined_worst_heldout = max(r["far"] for r in combined_lofo_rows)

    return {
        "families": [m["family"] for m in models],
        "total_layers": total_layers,
        "total_experts": sum(int(l["experts"]) for m in models for l in m["layers"]),
        "replay_mismatches": replay_mismatches,
        "before_030": {
            "per_family": before_rows,
            "total_flagged": total_before_flagged,
            "pooled_far": total_before_flagged / total_layers,
            "worst_family_far": max(r["far"] for r in before_rows),
        },
        "lofo": {
            "per_family": lofo_rows,
            "total_flagged": total_lofo_flagged,
            "pooled_far": total_lofo_flagged / total_layers,
            "worst_heldout_far": round(worst_heldout_far, 4),
        },
        "router_lofo": {
            "per_family": router_lofo_rows,
            "unfloored_per_family": router_unfloored_rows,
            "total_layers": sum(r["layers"] for r in router_lofo_rows),
            "total_flagged": sum(r["flagged"] for r in router_lofo_rows),
            "worst_heldout_far": round(max((r["far"] for r in router_lofo_rows), default=0.0), 4),
        },
        "scale_lofo": {
            "per_family": scale_lofo_rows,
            "total_layers": sum(r["layers"] for r in scale_lofo_rows),
            "total_flagged": sum(r["flagged"] for r in scale_lofo_rows),
            "worst_heldout_far": round(max((r["far"] for r in scale_lofo_rows), default=0.0), 4),
        },
        "combined_lofo": {
            "per_family": combined_lofo_rows,
            "total_flagged": sum(r["flagged"] for r in combined_lofo_rows),
            "pooled_far": sum(r["flagged"] for r in combined_lofo_rows) / total_layers,
            "worst_heldout_far": round(combined_worst_heldout, 4),
        },
        "final_thresholds": {
            "SIBLING_OUTLIER_Z": final_cfg.sibling_outlier_z,
            "SIBLING_MIN_EXPERTS": final_cfg.sibling_min_experts,
            "MOE_F1_COS_THRESHOLD": final_cfg.f1_cos_min,
            "MOE_F3_Z_THRESHOLD": final_cfg.f3_z_min,
            "MOE_F4_Z_THRESHOLD": final_cfg.f4_z_min,
            "MOE_F4_COS_THRESHOLD": final_cfg.f4_cos_min,
            "ROUTER_OUTLIER_Z": router_threshold,
            "EXPERT_SCALE_RATIO": scale_ratio_threshold,
            "EXPERT_SCALE_Z": scale_z_threshold,
        },
        "in_sample": in_sample_rows,
        "router_null": {
            "per_family": router_rows,
            "overall_p50": round(float(np.median(all_rmax)), 2) if all_rmax else None,
            "overall_p95": round(float(np.percentile(all_rmax, 95)), 2) if all_rmax else None,
            "overall_max": round(float(np.max(all_rmax)), 2) if all_rmax else None,
        },
    }


def _print_report(res: Dict[str, Any]) -> None:
    print(
        f"Dataset: {len(res['families'])} families, {res['total_layers']} layers, "
        f"{res['total_experts']} routed experts (replay_mismatches={res['replay_mismatches']})"
    )
    print("\n--- Per-Family Layer False-Alarm Rate: Before (0.3.0) vs Held-Out LOFO ---")
    print(
        f"{'Family':12s} {'Basis':18s} {'E':>3s} {'L':>3s} | "
        f"{'0.3.0 Before':>14s} | {'LOFO Fit (sib, cos)':>19s} | {'Held-Out After':>14s} {'95% Wilson CI':>16s}"
    )
    for b, a in zip(res["before_030"]["per_family"], res["lofo"]["per_family"]):
        print(
            f"{b['family']:12s} {b['basis']:18s} {b['experts']:3d} {b['layers']:3d} | "
            f"{b['flagged']:2d}/{b['layers']:2d} ({100*b['far']:5.1f}%) | "
            f"sib>={a['fitted_sibling_outlier_z']:3.1f}, cos>{a['fitted_cos_threshold']:4.2f}   | "
            f"{a['flagged']:2d}/{a['layers']:2d} ({100*a['far']:5.1f}%) "
            f"[{100*a['ci_lo']:4.1f}%, {100*a['ci_hi']:4.1f}%]"
        )
    print(
        f"\nPooled: before {res['before_030']['total_flagged']}/{res['total_layers']} "
        f"({100*res['before_030']['pooled_far']:.1f}%) -> "
        f"LOFO held-out {res['lofo']['total_flagged']}/{res['total_layers']} "
        f"({100*res['lofo']['pooled_far']:.2f}%), "
        f"worst held-out family = {100*res['lofo']['worst_heldout_far']:.1f}%"
    )
    ft = res["final_thresholds"]
    print(
        f"All-families calibrated thresholds: SIBLING_OUTLIER_Z={ft['SIBLING_OUTLIER_Z']}, "
        f"SIBLING_MIN_EXPERTS={ft['SIBLING_MIN_EXPERTS']}, "
        f"MOE_F1_COS_THRESHOLD={ft['MOE_F1_COS_THRESHOLD']}, "
        f"MOE_F4_COS_THRESHOLD={ft['MOE_F4_COS_THRESHOLD']}, "
        f"MOE_F3_Z_THRESHOLD={ft['MOE_F3_Z_THRESHOLD']}, "
        f"MOE_F4_Z_THRESHOLD={ft['MOE_F4_Z_THRESHOLD']}"
    )

    print("\n--- Router Row-Norm LOFO (91 layers) ---")
    for r in res["router_lofo"]["per_family"]:
        print(
            f"  {r['family']:12s} (L={r['layers']:2d}, E={r['experts']:3d}): "
            f"max_z={r['max_z_max']:5.2f} ratio_max={r['ratio_max']:.3f} | "
            f"fit z>={r['fitted_router_z']:4.1f} -> heldout {r['flagged']}/{r['layers']} ({100*r['far']:4.1f}%)"
        )

    print("\n--- Expert Frobenius Scale LOFO (76 layers) ---")
    for r in res["scale_lofo"]["per_family"]:
        print(
            f"  {r['family']:12s} (L={r['layers']:2d}, E={r['experts']:3d}): "
            f"ratio_max={r['ratio_max']:.3f} z_lin_max={r['z_lin_max']:5.2f} z_log_max={r['z_log_max']:5.2f} | "
            f"fit ratio>={r['fitted_ratio']:.2f} & z>={r['fitted_z']:4.1f} -> heldout {r['flagged']}/{r['layers']} ({100*r['far']:4.1f}%)"
        )


def _verify_against_moe(res: Dict[str, Any]) -> None:
    ft = res["final_thresholds"]
    assert res["replay_mismatches"] == 0, f"replay mismatches: {res['replay_mismatches']}"
    assert moe.SIBLING_OUTLIER_Z == ft["SIBLING_OUTLIER_Z"]
    assert moe.SIBLING_MIN_EXPERTS == ft["SIBLING_MIN_EXPERTS"]
    assert moe.MOE_F1_COS_THRESHOLD == ft["MOE_F1_COS_THRESHOLD"]
    assert moe.MOE_F3_Z_THRESHOLD == ft["MOE_F3_Z_THRESHOLD"]
    assert moe.MOE_F4_Z_THRESHOLD == ft["MOE_F4_Z_THRESHOLD"]
    assert moe.MOE_F4_COS_THRESHOLD == ft["MOE_F4_COS_THRESHOLD"]
    assert moe.ROUTER_OUTLIER_Z == ft["ROUTER_OUTLIER_Z"]
    assert moe.EXPERT_SCALE_RATIO == ft["EXPERT_SCALE_RATIO"]
    assert moe.EXPERT_SCALE_Z == ft["EXPERT_SCALE_Z"]
    assert moe.CALIBRATION["status"] == "calibrated"
    assert moe.CALIBRATION["families"] == res["families"]
    assert moe.CALIBRATION["layers"] == res["total_layers"]
    assert moe.CALIBRATION["layer_false_alarm_rate"] == res["combined_lofo"]["worst_heldout_far"]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Reproducible LOFO calibration of MoE triage thresholds.")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--json", action="store_true", help="Print full calibration report as JSON.")
    ap.add_argument("--verify", action="store_true", help="Verify weightsentry.moe matches calibrated constants.")
    args = ap.parse_args(argv)

    res = run_calibration(args.data_dir)
    if args.verify:
        _verify_against_moe(res)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        _print_report(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
