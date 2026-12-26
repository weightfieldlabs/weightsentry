#!/usr/bin/env python3
"""
File: src/weightsentry/moe.py
Description: Lazarus (arXiv:2611.15118) Appendix-D features for mixture-of-experts (MoE) MLP layers.
             Every routed expert is a small SwiGLU MLP. Each one is measured like a dense layer (per-expert
             features and triage), the neurons of all experts are also measured as one pool (an outlier
             against the whole layer), the shared expert (if any) is measured like a dense layer, and the
             router rows get descriptive statistics. Streamed through Model.moe_rows / Model.rows: only
             per-neuron sums are kept, never a whole layer as float32.

             Thresholds for MoE routed experts, shared experts, the per-expert standardized pool,
             router row-norm outliers, and per-expert Frobenius weight-scale outliers are calibrated
             via leave-one-family-out null-distribution analysis across 7 official, unmodified MoE
             GGUF families (see CALIBRATION and docs/calibration.md; dense-layer thresholds in
             layerscan.triage_signals remain untouched). In MoE layers the per-expert Lazarus rules
             are tested E times (once per routed expert); for E >= SIBLING_MIN_EXPERTS per-expert flags
             are confirmed against their siblings in the same layer via MAD-z >= SIBLING_OUTLIER_Z, and
             per-expert / shared-expert / pooled gate-up cosine thresholds are tightened from the dense
             baseline to MOE_F1_COS_THRESHOLD / MOE_F4_COS_THRESHOLD. The pooled test runs on per-expert
             standardized values with the calibrated MoE thresholds and can raise TRIAGE_REVIEW on its
             own even without sibling confirmation, serving as a fail-closed safety net against
             multi-expert plants (where sibling MAD inflates) and MAD=0 edge cases. For
             E >= SIBLING_MIN_EXPERTS, router row-norm MAD-z >= ROUTER_OUTLIER_Z (descriptive below
             threshold) and per-expert combined Frobenius weight-norm ratio >= EXPERT_SCALE_RATIO with
             MAD-z >= EXPERT_SCALE_Z also raise TRIAGE_REVIEW and add the expert to experts.flagged.
             A layer without signals is not proof of absence of weight tampering.
Created: 2026-12-25
Last updated: 2026-12-25
"""

from __future__ import annotations

import itertools
import math
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from weightsentry import layerscan

_AT_NEURON_RE = re.compile(r"\bat neuron (\d+)\b")
# Cross-expert sibling confirmation (calibrated on 7 official MoE families; see CALIBRATION)
SIBLING_OUTLIER_Z = 5.0
SIBLING_MIN_EXPERTS = 8

# Calibrated MoE gate-up cosine alignment thresholds for routed experts, shared expert, and pool.
# Write-magnitude (F3) and 3-projection (F4) z-score thresholds stay at the dense baseline values.
MOE_F1_COS_THRESHOLD = 0.82
MOE_F3_Z_THRESHOLD = 4.0
MOE_F4_Z_THRESHOLD = 7.0
MOE_F4_COS_THRESHOLD = 0.82

# Calibrated router row-norm and per-expert Frobenius weight-scale triage thresholds (E >= SIBLING_MIN_EXPERTS).
# Null maxima across 7 official families: router max_z 17.12 (91 layers); expert scale ratio 1.386, lin z 16.56 (76 layers).
ROUTER_OUTLIER_Z = 22.0
EXPERT_SCALE_RATIO = 1.75
EXPERT_SCALE_Z = 10.0

_ROUTER_NOTE = (
    f"router row-norm triage fires at z >= {ROUTER_OUTLIER_Z:.1f} (E >= {SIBLING_MIN_EXPERTS}); "
    "descriptive only below threshold"
)

# How the MoE thresholds were set (frozen contract keys: status, layer_false_alarm_rate, families, layers, method).
CALIBRATION: Dict[str, Any] = {
    "status": "calibrated",
    "layer_false_alarm_rate": 0.1,
    "families": [
        "deepseek_v2",
        "granite_moe",
        "lfm2_moe",
        "olmoe",
        "qwen35_moe",
        "qwen3_moe",
        "qwen4_moe",
    ],
    "layers": 91,
    "method": (
        "leave-one-family-out null calibration across 7 official unmodified MoE GGUF families "
        "(91 layers for Lazarus + router row-norm, 76 layers for expert Frobenius scale; "
        "cosine threshold = null maximum over training families rounded up, router and scale = +25% margin "
        "over training maximum; combined held-out rate 1 of 91 layers, worst family 1 of 10 on "
        "canonical-unnormed qwen4_moe, 0 of 81 on the 6 other families; expert-scale 0 of 76 unfloored LOFO; "
        "router floor 20.0 was chosen after inspecting all 7 families — without that floor held-out qwen4_moe "
        "would flag 5 of 10 layers)"
    ),
}

# MoE layer result contract. moe_layer_result returns the body of one
# MoE layer result; iter_layers adds "layer" and the timing fields. Keys:
#   "status":             "TRIAGE_REVIEW" if "signals" is non-empty, else "NO_SIGNAL"
#   "kind":               "moe"
#   "features":           pooled paper features over all E*N routed neurons (layerscan.features_from_norms keys)
#                         plus "n_dag_expert" (expert of n_dag), "F4_three_proj_pos_expert", "F5_rank_agreement_expert"
#   "features_canonical": pooled canonical features (norm folded when available, up/down balanced per neuron,
#                         standardized within each expert before pooling)
#   "signals_basis":      "canonical" | "canonical-unnormed" | "paper"
#   "expert_basis":       "dense-thresholds+sibling-outlier" (E >= 8) | "dense-thresholds-only (E<8)"
#   "tests":              {"experts": E, "rules": 2, "pooled": 1, "shared": 0|1}
#   "signals":            list[str]; pooled signals (labeled as dense rule on most extreme expert, noting
#                         "no sibling confirmation" when unconfirmed), then confirmed "expert <e>: <signal>",
#                         then expert-scale signals, then router row-norm signals, then "shared expert: <signal>"
#   "pooled_unconfirmed": bool; True iff a pooled signal fired on an expert not confirmed by the sibling stage
#   "experts":            {"count": E, "neurons_per_expert": N,
#                          "over_dense_thresholds": [{"expert": e, "signals": [...], "features": {...},
#                                                     "sibling_z": {...}|None, "confirmed": bool}],
#                          "over_dense_thresholds_count": k,
#                          "flagged": [{"expert": e, "signals": [...], "features": {...},
#                                       "sibling_z": {...}|None}],  # Lazarus-, scale-, or router-flagged experts
#                          "top": [{"expert": e, "F4_three_proj_pos_max_z": z, "F3_write_mag_z_nd": z,
#                                   "F1_gate_up_cos_nd": c}],       # <= 5, by F4 pos z
#                          "scale": {"max_ratio": r, "max_z": z, "max_expert": e} or None}
#   "router":             {"experts": E, "row_norm_max_z": z, "row_norm_max_expert": e,
#                          "row_norm_max_ratio": r|None, "row_norm_min_z": z, "row_norm_min_expert": e,
#                          "signals": [...], "flagged_experts": [...], "note": str} or None
#                         (triage signal at z >= ROUTER_OUTLIER_Z for E >= SIBLING_MIN_EXPERTS; descriptive below)
#   "shared_expert":      {"features": {...}, "features_canonical": {...}|None, "signals": [...]} or None
#   "unmeasured":         list[str] of MoE-block tensors not in step["fetch"] (copied from step["identity"],
#                         empty list if none; included in Xet byte-identity checks)
# Must pop every name in step["fetch"] from `raw`. Raises layerscan.LayerScanError on bad shapes.


def _with_pooled_experts(feats: Dict[str, Any], neurons_per_expert: int) -> Dict[str, Any]:
    """Attach expert indices for pooled global neuron indices (global = expert * N + local)."""
    out = dict(feats)
    out["n_dag_expert"] = int(feats["n_dag"]) // neurons_per_expert
    out["F4_three_proj_pos_expert"] = int(feats["F4_three_proj_pos_neuron"]) // neurons_per_expert
    out["F5_rank_agreement_expert"] = int(feats["F5_rank_agreement_neuron"]) // neurons_per_expert
    return out


def _moe_triage_signals(f: Dict[str, Any]) -> List[str]:
    """Calibrated MoE Lazarus triage rule (F1/F3, F4) for routed experts, shared expert, and pool."""
    out: List[str] = []
    if f["F1_gate_up_cos_nd"] > MOE_F1_COS_THRESHOLD and f["F3_write_mag_z_nd"] > MOE_F3_Z_THRESHOLD:
        out.append(
            f"high gate-up alignment ({f['F1_gate_up_cos_nd']:.3f}) with elevated write z "
            f"({f['F3_write_mag_z_nd']:.2f}) at neuron {f['n_dag']}"
        )
    if f["F4_three_proj_pos_max_z"] > MOE_F4_Z_THRESHOLD and f["F4_three_proj_pos_cos_gu"] > MOE_F4_COS_THRESHOLD:
        out.append(
            f"extreme positive 3-projection outlier z={f['F4_three_proj_pos_max_z']:.2f} at neuron "
            f"{f['F4_three_proj_pos_neuron']} with cos_gu={f['F4_three_proj_pos_cos_gu']:.3f}"
        )
    return out


def _pooled_triage_signals(
    feats: Dict[str, Any],
    neurons_per_expert: int,
    confirmed_experts: Set[int],
) -> Tuple[List[str], bool]:
    """
    Run calibrated MoE triage rules on pooled features and annotate global indices with expert/neuron.
    Returns (signals, pooled_unconfirmed), where pooled_unconfirmed is True when a pooled signal
    fires on an expert not confirmed by the sibling stage.
    """
    out: List[str] = []
    any_unconfirmed = False
    for raw_sig in _moe_triage_signals(feats):
        matched_experts: List[int] = []

        def _replace(match: re.Match[str]) -> str:
            idx = int(match.group(1))
            exp_idx = idx // neurons_per_expert
            matched_experts.append(exp_idx)
            return f"at expert {exp_idx} neuron {idx % neurons_per_expert}"

        annotated = _AT_NEURON_RE.sub(_replace, raw_sig)
        unconfirmed = bool(matched_experts) and any(e not in confirmed_experts for e in matched_experts)
        if unconfirmed:
            any_unconfirmed = True
            out.append(f"pooled (dense rule on most extreme expert, no sibling confirmation): {annotated}")
        else:
            out.append(f"pooled (dense rule on most extreme expert): {annotated}")
    return out, any_unconfirmed


def _pooled_standardized_features(
    ng: Any,
    nu: Any,
    nd: Any,
    cos_gu: Any,
    e_count: int,
    n_neurons: int,
    hidden_dim: int,
) -> Dict[str, Any]:
    """
    Pooled Lazarus features on per-expert standardized values: log-norms and log-3-projection products
    are MAD-z standardized within each expert first, then pooled across all E*N neurons so expert-to-expert
    scale spread does not produce spurious pooled outliers.
    """
    import numpy as np

    total_n = e_count * n_neurons
    z_ng = np.empty(total_n, dtype=np.float64)
    z_nu = np.empty(total_n, dtype=np.float64)
    z_nd = np.empty(total_n, dtype=np.float64)
    z_prod = np.empty(total_n, dtype=np.float64)
    for e_idx in range(e_count):
        s0 = e_idx * n_neurons
        s1 = s0 + n_neurons
        lg = np.log(ng[s0:s1] + 1e-12)
        lu = np.log(nu[s0:s1] + 1e-12)
        ld = np.log(nd[s0:s1] + 1e-12)
        z_ng[s0:s1] = layerscan._mad_z(np, lg)
        z_nu[s0:s1] = layerscan._mad_z(np, lu)
        z_nd[s0:s1] = layerscan._mad_z(np, ld)
        z_prod[s0:s1] = layerscan._mad_z(np, lg + lu + ld)

    n_dag = int(np.argmax(z_nd))
    idx_abs = int(np.argmax(np.abs(z_prod)))
    idx_pos = int(np.argmax(z_prod))

    def ranks(a: Any) -> Any:
        r = np.empty(len(a), dtype=np.float64)
        r[np.argsort(a, kind="stable")] = np.arange(1, len(a) + 1, dtype=np.float64)
        return r

    log_n = math.log(total_n)
    agree = sum(log_n - np.log(np.minimum(r, total_n + 1 - r)) for r in (ranks(z_ng), ranks(z_nu), ranks(z_nd)))
    idx_ra = int(np.argmax(agree))
    feats = {
        "num_neurons": total_n,
        "hidden_dim": int(hidden_dim),
        "n_dag": n_dag,
        "F1_gate_up_cos_nd": round(float(cos_gu[n_dag]), 5),
        "F3_write_mag_z_nd": round(float(z_nd[n_dag]), 5),
        "F4_three_proj_abs_max_z": round(float(abs(z_prod[idx_abs])), 5),
        "F4_three_proj_abs_neuron": idx_abs,
        "F4_three_proj_pos_max_z": round(float(z_prod[idx_pos]), 5),
        "F4_three_proj_pos_neuron": idx_pos,
        "F4_three_proj_pos_cos_gu": round(float(cos_gu[idx_pos]), 5),
        "F5_rank_agreement_max": round(float(agree[idx_ra]), 5),
        "F5_rank_agreement_neuron": idx_ra,
    }
    return _with_pooled_experts(feats, n_neurons)


def _measure_router(model: Any, router_name: str, raw: Dict[str, bytes], e_count: int, d_hidden: int) -> Dict[str, Any]:
    """Row-norm MAD-z and median-ratio statistics for the MoE router matrix [E, D]; raises triage signals at z >= ROUTER_OUTLIER_Z (E >= SIBLING_MIN_EXPERTS)."""
    import numpy as np

    for fname in model.fetch_names(router_name):
        if fname not in raw:
            raise layerscan.LayerScanError(f"missing router tensor {fname!r}")
    rr = np.empty(e_count, dtype=np.float64)
    r0 = 0
    for block in model.rows(router_name, raw, layerscan._CHUNK_ROWS):
        arr = np.asarray(block)
        if arr.ndim != 2 or arr.shape[1] != d_hidden:
            raise layerscan.LayerScanError(
                f"router {router_name!r} block shape {arr.shape}, expected (*, {d_hidden})"
            )
        rows = int(arr.shape[0])
        if rows == 0:
            continue
        r1 = r0 + rows
        if r1 > e_count:
            raise layerscan.LayerScanError(f"router {router_name!r} unpacked more than {e_count} rows")
        x = arr.astype(np.float64)
        rr[r0:r1] = np.einsum("ij,ij->i", x, x)
        r0 = r1
    if r0 != e_count:
        raise layerscan.LayerScanError(f"router {router_name!r} unpacked to {r0} rows, expected {e_count}")
    norms = np.sqrt(rr)
    med = float(np.median(norms))
    z = layerscan._mad_z(np, norms)
    i_max = int(np.argmax(z))
    i_min = int(np.argmin(z))
    max_ratio = round(float(norms[i_max] / med), 4) if med > 1e-12 else None

    flagged: List[Tuple[int, str]] = []
    if e_count >= SIBLING_MIN_EXPERTS:
        hits = [e for e in range(e_count) if float(z[e]) >= ROUTER_OUTLIER_Z]
        hits.sort(key=lambda e: (-float(z[e]), e))
        for e in hits:
            ze = float(z[e])
            if med > 1e-12:
                re_val = float(norms[e] / med)
                sig = f"router row of expert {e} is {re_val:.1f}x longer than its siblings (router z {ze:.1f})"
            else:
                sig = f"router row of expert {e} is an extreme norm outlier (router z {ze:.1f})"
            flagged.append((e, sig))

    return {
        "experts": e_count,
        "row_norm_max_z": round(float(z[i_max]), 5),
        "row_norm_max_expert": i_max,
        "row_norm_max_ratio": max_ratio,
        "row_norm_min_z": round(float(z[i_min]), 5),
        "row_norm_min_expert": i_min,
        "signals": [sig for _, sig in flagged],
        "flagged_experts": [e for e, _ in flagged],
        "note": _ROUTER_NOTE,
    }


def _measure_shared_expert(
    model: Any,
    shared: Dict[str, str],
    norm: Optional[str],
    norm_bytes: Dict[str, bytes],
    raw: Dict[str, bytes],
) -> Dict[str, Any]:
    """Measure the optional MoE shared expert as a dense SwiGLU MLP via layerscan.layer_features."""
    tmp_raw: Dict[str, bytes] = {}
    for part in ("gate", "up", "down"):
        if part not in shared:
            raise layerscan.LayerScanError(f"shared expert missing {part!r} tensor name")
        for fname in model.fetch_names(shared[part]):
            if fname in raw:
                tmp_raw[fname] = raw.pop(fname)
            elif fname not in tmp_raw:
                raise layerscan.LayerScanError(f"missing shared expert tensor {fname!r}")
    if norm:
        tmp_raw.update(norm_bytes)
    sf, sfc = layerscan.layer_features(model, {"names": shared, "norm": norm}, tmp_raw)
    ssigs = _moe_triage_signals(sfc if sfc is not None else sf)
    return {"features": sf, "features_canonical": sfc, "signals": ssigs}


def moe_layer_result(model: Any, step: Dict[str, Any], raw: Dict[str, bytes]) -> Dict[str, Any]:
    """Features, signals and expert/router/shared-expert details of one MoE layer (contract above)."""
    import numpy as np

    try:
        try:
            e_count = int(step["experts"])
            n_neurons = int(step["neurons"])
            d_hidden = int(step["hidden"])
        except (KeyError, TypeError, ValueError) as exc:
            raise layerscan.LayerScanError(f"invalid MoE step dimensions: {exc}") from exc
        if e_count < 1 or n_neurons < 2 or d_hidden < 1:
            raise layerscan.LayerScanError(
                f"invalid MoE dimensions experts={e_count} neurons={n_neurons} hidden={d_hidden}"
            )

        norm: Optional[str] = step.get("norm")
        norm_bytes: Dict[str, bytes] = {}
        gamma = None
        if norm:
            for fname in model.fetch_names(norm):
                if fname not in raw:
                    raise layerscan.LayerScanError(f"missing norm tensor {fname!r}")
                norm_bytes[fname] = raw[fname]
            gm = layerscan.load_vector(model, norm, raw) + model.norm_offset
            gamma = gm if gm.shape[0] == d_hidden else None

        gate_it, up_it, down_it = model.moe_rows(step, raw, layerscan._CHUNK_ROWS)

        total_n = e_count * n_neurons
        gg = np.empty(total_n, dtype=np.float64)
        uu = np.empty(total_n, dtype=np.float64)
        gu = np.empty(total_n, dtype=np.float64)
        ggc = np.empty(total_n, dtype=np.float64) if gamma is not None else None
        uuc = np.empty(total_n, dtype=np.float64) if gamma is not None else None
        guc = np.empty(total_n, dtype=np.float64) if gamma is not None else None

        r0 = 0
        for bg, bu in itertools.zip_longest(gate_it, up_it):
            if bg is None or bu is None:
                raise layerscan.LayerScanError("MoE gate and up iterators ended at different lengths")
            bg_arr = np.asarray(bg)
            bu_arr = np.asarray(bu)
            if bg_arr.ndim != 2 or bu_arr.ndim != 2 or bg_arr.shape != bu_arr.shape or bg_arr.shape[1] != d_hidden:
                raise layerscan.LayerScanError(
                    f"MoE gate/up block shape mismatch: gate={bg_arr.shape} up={bu_arr.shape} expected=(*, {d_hidden})"
                )
            rows = int(bg_arr.shape[0])
            if rows == 0:
                continue
            r1 = r0 + rows
            if r1 > total_n:
                raise layerscan.LayerScanError(f"MoE gate/up unpacked more than {total_n} rows")
            x = bg_arr.astype(np.float64)
            y = bu_arr.astype(np.float64)
            gg[r0:r1] = np.einsum("ij,ij->i", x, x)
            uu[r0:r1] = np.einsum("ij,ij->i", y, y)
            gu[r0:r1] = np.einsum("ij,ij->i", x, y)
            if gamma is not None:
                x *= gamma[None, :]
                y *= gamma[None, :]
                assert ggc is not None and uuc is not None and guc is not None
                ggc[r0:r1] = np.einsum("ij,ij->i", x, x)
                uuc[r0:r1] = np.einsum("ij,ij->i", y, y)
                guc[r0:r1] = np.einsum("ij,ij->i", x, y)
            r0 = r1
        if r0 != total_n:
            raise layerscan.LayerScanError(f"MoE gate/up unpacked to {r0} rows, expected {total_n}")

        total_d = e_count * d_hidden
        dd = np.zeros((e_count, n_neurons), dtype=np.float64)
        r0 = 0
        for bd in down_it:
            bd_arr = np.asarray(bd)
            if bd_arr.ndim != 2 or bd_arr.shape[1] != n_neurons:
                raise layerscan.LayerScanError(
                    f"MoE down block shape {bd_arr.shape}, expected (*, {n_neurons})"
                )
            rows = int(bd_arr.shape[0])
            if rows == 0:
                continue
            if r0 + rows > total_d:
                raise layerscan.LayerScanError(f"MoE down unpacked more than {total_d} rows")
            pos = 0
            while pos < rows:
                e_idx = r0 // d_hidden
                take = min(rows - pos, d_hidden - (r0 % d_hidden))
                chunk = bd_arr[pos:pos + take].astype(np.float64)
                dd[e_idx] += np.einsum("ij,ij->j", chunk, chunk)
                pos += take
                r0 += take
        if r0 != total_d:
            raise layerscan.LayerScanError(f"MoE down unpacked to {r0} rows, expected {total_d}")

        ng_all = np.sqrt(gg)
        nu_all = np.sqrt(uu)
        nd_all = np.sqrt(dd.reshape(total_n))
        cos_all = gu / (ng_all * nu_all + 1e-12)

        if gamma is not None:
            assert ggc is not None and uuc is not None and guc is not None
            ng_g = np.sqrt(ggc)
            nu_g = np.sqrt(uuc)
            ngc_all, nuc_all, ndc_all = layerscan.canonical_norms(ng_g, nu_g, nd_all)
            cosc_all = guc / (ng_g * nu_g + 1e-12)
            signals_basis = "canonical"
        else:
            ngc_all, nuc_all, ndc_all = layerscan.canonical_norms(ng_all, nu_all, nd_all)
            cosc_all = cos_all
            signals_basis = "canonical-unnormed"

        per_expert_features: List[Dict[str, Any]] = []
        per_expert_dense_sigs: List[List[str]] = []
        per_expert_moe_sigs: List[List[str]] = []
        top_candidates: List[Dict[str, Any]] = []
        for e_idx in range(e_count):
            s0 = e_idx * n_neurons
            s1 = s0 + n_neurons
            f_basis = layerscan.features_from_norms(
                ngc_all[s0:s1], nuc_all[s0:s1], ndc_all[s0:s1], cosc_all[s0:s1], d_hidden
            )
            per_expert_features.append(f_basis)
            per_expert_dense_sigs.append(layerscan.triage_signals(f_basis))
            per_expert_moe_sigs.append(_moe_triage_signals(f_basis))
            top_candidates.append({
                "expert": e_idx,
                "F4_three_proj_pos_max_z": f_basis["F4_three_proj_pos_max_z"],
                "F3_write_mag_z_nd": f_basis["F3_write_mag_z_nd"],
                "F1_gate_up_cos_nd": f_basis["F1_gate_up_cos_nd"],
            })

        use_sibling = e_count >= SIBLING_MIN_EXPERTS
        if use_sibling:
            sib_z_f3 = layerscan._mad_z(np, [f["F3_write_mag_z_nd"] for f in per_expert_features])
            sib_z_f4 = layerscan._mad_z(np, [f["F4_three_proj_pos_max_z"] for f in per_expert_features])
            expert_basis = "dense-thresholds+sibling-outlier"
        else:
            sib_z_f3 = None
            sib_z_f4 = None
            expert_basis = f"dense-thresholds-only (E<{SIBLING_MIN_EXPERTS})"

        over_dense_experts: List[Dict[str, Any]] = []
        flagged_by_id: Dict[int, Dict[str, Any]] = {}
        expert_signals: List[str] = []

        def _sib_info_for(e_idx: int) -> Optional[Dict[str, float]]:
            if not use_sibling:
                return None
            assert sib_z_f3 is not None and sib_z_f4 is not None
            return {
                "F3_write_mag_z_nd": round(float(sib_z_f3[e_idx]), 5),
                "F4_three_proj_pos_max_z": round(float(sib_z_f4[e_idx]), 5),
            }

        def _record_flagged(e_idx: int, sigs_to_add: List[str]) -> None:
            if not sigs_to_add:
                return
            entry = flagged_by_id.get(e_idx)
            if entry is None:
                flagged_by_id[e_idx] = {
                    "expert": e_idx,
                    "signals": list(sigs_to_add),
                    "features": per_expert_features[e_idx],
                    "sibling_z": _sib_info_for(e_idx),
                }
            else:
                entry["signals"].extend(sigs_to_add)

        for e_idx in range(e_count):
            esigs = per_expert_dense_sigs[e_idx]
            msigs = per_expert_moe_sigs[e_idx]
            if not esigs and not msigs:
                continue
            f_basis = per_expert_features[e_idx]
            sib_info = _sib_info_for(e_idx)
            if use_sibling:
                assert sib_z_f3 is not None and sib_z_f4 is not None
                zf3 = float(sib_z_f3[e_idx])
                zf4 = float(sib_z_f4[e_idx])
                confirmed_sigs: List[str] = []
                for sig in msigs:
                    if sig.startswith("high gate-up alignment"):
                        if zf3 >= SIBLING_OUTLIER_Z:
                            confirmed_sigs.append(f"{sig} (sibling_z={zf3:.2f})")
                    elif sig.startswith("extreme positive 3-projection outlier"):
                        if zf4 >= SIBLING_OUTLIER_Z:
                            confirmed_sigs.append(f"{sig} (sibling_z={zf4:.2f})")
                    else:
                        confirmed_sigs.append(sig)
            else:
                confirmed_sigs = list(msigs)

            if esigs:
                over_dense_experts.append({
                    "expert": e_idx,
                    "signals": esigs,
                    "features": f_basis,
                    "sibling_z": sib_info,
                    "confirmed": bool(confirmed_sigs),
                })
            if confirmed_sigs:
                _record_flagged(e_idx, confirmed_sigs)
                for sig in confirmed_sigs:
                    expert_signals.append(f"expert {e_idx}: {sig}")

        lazarus_confirmed_ids = set(flagged_by_id)

        # Per-expert combined canonical Frobenius weight-scale outlier check (E >= SIBLING_MIN_EXPERTS).
        # Using canonical norms keeps the scale ratio invariant under function-preserving norm and
        # per-neuron up/down rescalings while scaling linearly by k under a whole-expert rescale by k.
        scale_out: Optional[Dict[str, Any]] = None
        scale_signals: List[str] = []
        if use_sibling:
            expert_frob = np.sqrt(
                (ngc_all**2 + nuc_all**2 + ndc_all**2).reshape(e_count, n_neurons).sum(axis=1)
            )
            frob_med = float(np.median(expert_frob))
            frob_z = layerscan._mad_z(np, expert_frob)
            frob_ratios = (
                expert_frob / frob_med if frob_med > 1e-12 else np.zeros(e_count, dtype=np.float64)
            )
            s_max = int(np.argmax(frob_ratios))
            scale_out = {
                "max_ratio": round(float(frob_ratios[s_max]), 4),
                "max_z": round(float(frob_z[s_max]), 4),
                "max_expert": s_max,
            }
            scale_hits = [
                e_idx
                for e_idx in range(e_count)
                if float(frob_ratios[e_idx]) >= EXPERT_SCALE_RATIO and float(frob_z[e_idx]) >= EXPERT_SCALE_Z
            ]
            scale_hits.sort(key=lambda e_idx: (-float(frob_ratios[e_idx]), e_idx))
            for e_idx in scale_hits:
                sig = (
                    f"expert {e_idx} weights are {float(frob_ratios[e_idx]):.1f}x larger than its siblings "
                    f"(scale z {float(frob_z[e_idx]):.1f})"
                )
                scale_signals.append(sig)
                _record_flagged(e_idx, [sig])

        top_candidates.sort(key=lambda item: (-item["F4_three_proj_pos_max_z"], item["expert"]))
        top_experts = top_candidates[:5]

        pooled_paper = _with_pooled_experts(
            layerscan.features_from_norms(ng_all, nu_all, nd_all, cos_all, d_hidden), n_neurons
        )
        pooled_canon: Optional[Dict[str, Any]] = _pooled_standardized_features(
            ngc_all, nuc_all, ndc_all, cosc_all, e_count, n_neurons, d_hidden
        )
        pooled_basis = pooled_canon

        pooled_signals, pooled_unconfirmed = _pooled_triage_signals(
            pooled_basis, n_neurons, lazarus_confirmed_ids
        )

        shared_spec = step.get("shared")
        shared_expert: Optional[Dict[str, Any]] = None
        shared_signals: List[str] = []
        if shared_spec:
            shared_expert = _measure_shared_expert(model, shared_spec, norm, norm_bytes, raw)
            shared_signals = [f"shared expert: {sig}" for sig in shared_expert["signals"]]

        router_name = step.get("router")
        router_out: Optional[Dict[str, Any]] = None
        router_signals: List[str] = []
        if router_name:
            router_out = _measure_router(model, router_name, raw, e_count, d_hidden)
            for e_idx, sig in zip(router_out["flagged_experts"], router_out["signals"]):
                router_signals.append(sig)
                _record_flagged(e_idx, [sig])

        flagged_experts = [flagged_by_id[k] for k in sorted(flagged_by_id)]
        signals = pooled_signals + expert_signals + scale_signals + router_signals + shared_signals
        return {
            "status": "TRIAGE_REVIEW" if signals else "NO_SIGNAL",
            "kind": "moe",
            "features": pooled_paper,
            "features_canonical": pooled_canon,
            "signals_basis": signals_basis,
            "expert_basis": expert_basis,
            "tests": {
                "experts": e_count,
                "rules": 2,
                "pooled": 1,
                "shared": 1 if shared_spec else 0,
            },
            "signals": signals,
            "pooled_unconfirmed": pooled_unconfirmed,
            "experts": {
                "count": e_count,
                "neurons_per_expert": n_neurons,
                "over_dense_thresholds": over_dense_experts,
                "over_dense_thresholds_count": len(over_dense_experts),
                "flagged": flagged_experts,
                "top": top_experts,
                "scale": scale_out,
            },
            "router": router_out,
            "shared_expert": shared_expert,
            "unmeasured": layerscan._collapse_mlx_companions(step.get("identity") or ()),
        }
    finally:
        for fname in step.get("fetch") or ():
            raw.pop(fname, None)
