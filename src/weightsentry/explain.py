#!/usr/bin/env python3
"""
File: src/weightsentry/explain.py
Description: Plain-language summary, finding translation, and concrete next steps for layer-scan
             reports (xray-layers and scan-remote --deep). Pure Python (no numpy import).
             Contract (§6): summary(report) -> str, next_steps(report) -> [str].
Created: 2026-12-25
Last updated: 2026-12-25
"""

from __future__ import annotations

import re
import shlex
from typing import Any, Dict, List, Optional, Sequence, Tuple

from weightsentry import moe as _moe

DISCLAIMER_LINE = (
    "Triage signal only — no weight anomaly found is not proof of absence of tampering."
)

_EXPERT_PREFIX_RE = re.compile(r"^expert (\d+):\s*(.*)$")
_DELTA_EXPERT_RATIO_RE = re.compile(
    r"^expert (\d+) changed ([0-9.]+x) more than its siblings\b"
)
_DELTA_EXPERT_UNCHANGED_RE = re.compile(
    r"^expert (\d+) changed\b.*\bunchanged\b"
)
_DELTA_EXPERT_ROUTER_RE = re.compile(r"^expert (\d+) router row changed\b")
_DELTA_EXPERT_NEURON_RE = re.compile(r"^expert (\d+) neuron (\d+) changed\b")
_DELTA_EXPERT_LOWRANK_RE = re.compile(
    r"^expert (\d+) (?:gate|up|down) delta is .*(?:low-rank|rank-1)"
)
_DELTA_SHARED_NEURON_RE = re.compile(r"^shared expert neuron (\d+) changed\b")
_DELTA_LAYER_RATIO_RE = re.compile(
    r"^layer \d+ changed ([0-9.]+x) more than other compared layers\b"
)
_DELTA_LAYER_UNCHANGED_RE = re.compile(
    r"^layer \d+ changed\b.*\bunchanged\b"
)
_DELTA_LAYER_LOWRANK_RE = re.compile(
    r"^(?:layer \d+ )?(?:gate|up|down) delta is .*(?:low-rank|rank-1)"
)
_DELTA_NEURON_RE = re.compile(r"^neuron (\d+) changed\b")
_DELTA_NORM_CHANNEL_RATIO_RE = re.compile(
    r"^pre-MLP norm channel (\d+) changed ([0-9.]+x) more than other channels\b"
)
_DELTA_NORM_CHANNEL_UNCHANGED_RE = re.compile(
    r"^pre-MLP norm channel (\d+) changed \(([^)]+)\)\s+while most norm channels were unchanged\b"
)
_DELTA_NORM_CHANNEL_ABS_RE = re.compile(
    r"^pre-MLP norm channel (\d+) changed by ([0-9.]+%) relative to its base value\b"
)
_DELTA_NORM_LAYER_RATIO_RE = re.compile(
    r"^layer \d+ pre-MLP norm changed ([0-9.]+x) more than other compared layers\b"
)
_DELTA_NORM_LAYER_UNCHANGED_RE = re.compile(
    r"^layer \d+ pre-MLP norm changed \(([^)]+)\)\s+while most compared layers' norms were unchanged\b"
)
_DELTA_NORM_LAYER_ABS_RE = re.compile(
    r"^layer \d+ pre-MLP norm changed by ([0-9.]+%) relative to baseline\b"
)
_ROUTER_RATIO_RE = re.compile(
    r"^router row of expert (\d+) is ([0-9.]+x) longer than its siblings\b"
)
_ROUTER_EXTREME_RE = re.compile(
    r"^router row of expert (\d+) is an extreme norm outlier\b"
)
_EXPERT_SCALE_RE = re.compile(
    r"^expert (\d+) weights are ([0-9.]+x) larger than its siblings\b"
)


def _unwrap_report(report: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[str]]:
    """Accept either a layer-scan dict or a scan-remote --deep envelope containing `l3_layers`."""
    repo_id = report.get("repo_id") if isinstance(report.get("repo_id"), str) else None
    if isinstance(report.get("l3_layers"), dict) and "results" not in report and "layers_total" not in report:
        inner = report["l3_layers"]
        return inner, repo_id or (inner.get("repo_id") if isinstance(inner.get("repo_id"), str) else None)
    return report, repo_id


def _is_remote_report(rep: Dict[str, Any], repo_id: Optional[str]) -> bool:
    if repo_id:
        return True
    bl = rep.get("baseline")
    if isinstance(bl, dict) and "repo" in bl:
        return True
    return "files" in rep and "path" not in rep


def _format_cmd_arg(value: str) -> str:
    if any(ch.isspace() for ch in value):
        return shlex.quote(value)
    return value


def _target_for_cmd(rep: Dict[str, Any], repo_id: Optional[str]) -> Tuple[bool, str]:
    remote = _is_remote_report(rep, repo_id)
    if remote:
        return True, _format_cmd_arg(repo_id or "<repo-id>")
    raw_path = rep.get("path")
    if isinstance(raw_path, str) and raw_path.strip():
        return False, _format_cmd_arg(raw_path.strip())
    return False, "<model>"


def _plural(n: int, singular: str, plural: Optional[str] = None) -> str:
    word = singular if n == 1 else (plural or f"{singular}s")
    return f"{n} {word}"


def _clean_sentence_fragment(text: str) -> str:
    return text.strip().rstrip(". ")


def _format_id_list(ids: Sequence[int], *, limit: int = 4) -> str:
    items = [str(i) for i in ids]
    if len(items) <= limit:
        return ", ".join(items)
    return f"{', '.join(items[:limit])} (+{len(items) - limit} more)"


def _format_layer_expert_list(
    pairs: Sequence[Tuple[int, int]], *, limit: int = 4, parens: bool = True
) -> str:
    by_layer: Dict[int, List[int]] = {}
    for lid, eid in pairs:
        exps = by_layer.setdefault(lid, [])
        if eid not in exps:
            exps.append(eid)
    parts: List[str] = []
    for lid in sorted(by_layer):
        exps = sorted(by_layer[lid])
        if len(exps) == 1:
            detail = f"expert {exps[0]}"
        elif len(exps) <= 3:
            detail = f"experts {', '.join(str(e) for e in exps)}"
        else:
            head = ", ".join(str(e) for e in exps[:3])
            detail = f"{len(exps)} experts including {head}"
        parts.append(f"layer {lid} ({detail})" if parens else f"layer {lid} {detail}")
    if len(parts) <= limit:
        return ", ".join(parts)
    return f"{', '.join(parts[:limit])} (+{len(parts) - limit} more)"


_CAL_HELD_OUT_RE = re.compile(r"combined held-out rate (\d+) of (\d+) layers")
_CAL_WORST_FAMILY_RE = re.compile(r"worst family (\d+) of (\d+)")
_CAL_ROUTER_POST_HOC_RE = re.compile(r"router floor\b[^;)]*\b(?:chosen|set) after inspecting all\b")


def _calibration_counts(cal: Dict[str, Any]) -> Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int]], bool]:
    """Read (flagged, layers), (worst-family flagged, layers) and the router-floor note from CALIBRATION.

    Structured keys win when present (``layers_flagged``, ``worst_family`` = {"flagged", "layers"},
    ``router_floor_post_hoc``); otherwise the figures are read from ``method``. Nothing is hard-coded.
    """
    method = str(cal.get("method") or "")
    held: Optional[Tuple[int, int]] = None
    worst: Optional[Tuple[int, int]] = None
    lf = cal.get("layers_flagged")
    if isinstance(lf, int) and isinstance(cal.get("layers"), int):
        held = (lf, int(cal["layers"]))
    else:
        m = _CAL_HELD_OUT_RE.search(method)
        if m:
            held = (int(m.group(1)), int(m.group(2)))
    wf = cal.get("worst_family")
    if isinstance(wf, dict) and isinstance(wf.get("flagged"), int) and isinstance(wf.get("layers"), int):
        worst = (int(wf["flagged"]), int(wf["layers"]))
    else:
        m = _CAL_WORST_FAMILY_RE.search(method)
        if m:
            worst = (int(m.group(1)), int(m.group(2)))
    post_hoc_raw = cal.get("router_floor_post_hoc")
    post_hoc = bool(post_hoc_raw) if isinstance(post_hoc_raw, bool) else bool(_CAL_ROUTER_POST_HOC_RE.search(method))
    return held, worst, post_hoc


def calibration_clause(
    *, single_model_qualifier: bool = False, fmt: Optional[str] = None
) -> Optional[str]:
    """Return a plain-English calibration reference phrase from moe.CALIBRATION, or None if uncalibrated.

    The phrase has no parentheses of its own, because callers put it inside parentheses.
    """
    cal = _moe.CALIBRATION
    if not isinstance(cal, dict) or cal.get("status") != "calibrated":
        return None
    rate = cal.get("layer_false_alarm_rate")
    layers = cal.get("layers")
    families = cal.get("families")
    if rate is None or not isinstance(layers, int) or layers <= 0 or not isinstance(families, list) or not families:
        return None
    subject = "the single-model check" if single_model_qualifier else "this check"
    n_fam = len(families)
    held, worst, post_hoc = _calibration_counts(cal)
    if held is not None and held[1] == layers and worst is not None:
        text = (
            f"on official MoE GGUF models {subject} flagged {held[0]} of {layers} held-out layers, "
            f"worst family {worst[0]} of {worst[1]}"
        )
    else:
        pct = round(float(rate) * 100.0, 1)
        pct_str = f"{int(pct)}%" if pct == int(pct) else f"{pct:.1f}%"
        text = (
            f"on {layers} held-out layers of {n_fam} official MoE GGUF families "
            f"{subject} had a worst-family point rate of {pct_str}"
        )
    if post_hoc:
        text += f"; one threshold was set after seeing all {n_fam} families"
    fmt_norm = (fmt or "").strip().lower()
    if fmt_norm and fmt_norm != "gguf":
        text += "; calibrated on GGUF only"
    return text


def _layer_counts(rep: Dict[str, Any]) -> Dict[str, int]:
    results = rep.get("results") or []
    total = int(rep.get("layers_total") if rep.get("layers_total") is not None else len(results))
    measured = int(
        rep.get("layers_measured")
        if rep.get("layers_measured") is not None
        else sum(1 for r in results if r.get("status") in ("NO_SIGNAL", "TRIAGE_REVIEW"))
    )
    moe_count = int(
        rep.get("layers_moe")
        if rep.get("layers_moe") is not None
        else sum(1 for r in results if r.get("kind") == "moe")
    )
    raw_ident = rep.get("layers_identical")
    identical = 0 if raw_ident == "all" else int(raw_ident or 0)
    skipped = sum(1 for r in results if r.get("status") == "SKIPPED")
    dense_measured = max(0, measured - moe_count)
    return {
        "total": total,
        "measured": measured,
        "moe": moe_count,
        "dense_measured": dense_measured,
        "identical": identical,
        "skipped": skipped,
    }


def _scope_phrase(counts: Dict[str, int], *, incomplete: bool = False) -> str:
    total = counts["total"]
    measured = counts["measured"]
    moe_cnt = counts["moe"]
    dense_cnt = counts["dense_measured"]
    skipped = counts["skipped"]

    if incomplete and skipped > 0 and total > 0:
        if moe_cnt > 0 and dense_cnt == 0:
            return f"{measured} of {total} MoE layers"
        if moe_cnt > 0 and dense_cnt > 0:
            return f"{measured} of {total} layers ({moe_cnt} MoE, {dense_cnt} dense)"
        if measured > 0:
            return f"{measured} of {total} dense layers"
        return f"0 of {total} layers"

    n = total if total > 0 else measured
    if n <= 0:
        return "0 layers"
    if moe_cnt > 0 and dense_cnt == 0 and moe_cnt >= measured:
        return f"{n} MoE {'layer' if n == 1 else 'layers'}"
    if moe_cnt > 0 and dense_cnt > 0:
        return f"{n} layers ({moe_cnt} MoE, {dense_cnt} dense)"
    return f"{n} dense {'layer' if n == 1 else 'layers'}"


def _format_bytes_brief(n: int) -> str:
    if n >= 10_000_000:
        return f"{n / 1e6:.0f} MB"
    if n >= 1_000_000:
        return f"{n / 1e6:.1f} MB"
    if n >= 1_000:
        return f"{n / 1e3:.0f} KB"
    return f"{n} B"


def _partial_delta_info(
    rep: Dict[str, Any], counts: Optional[Dict[str, int]] = None
) -> Tuple[int, int, str]:
    """Return (uncompared_count, measured_count, first_reason) when delta comparison is partial."""
    bl = rep.get("baseline")
    if not isinstance(bl, dict) or str(bl.get("status") or "") != "COMPARED":
        return 0, 0, ""
    delta_compared = int(rep.get("delta_layers_compared") or 0)
    if delta_compared <= 0:
        return 0, 0, ""
    c = counts if counts is not None else _layer_counts(rep)
    measured = c["measured"]
    if measured <= 0 or delta_compared >= measured:
        return 0, measured, ""

    results = rep.get("results") or []
    nc_reasons: List[str] = []
    for r in results:
        d = r.get("delta")
        if isinstance(d, dict) and d.get("status") == "NOT_COMPARABLE":
            reason = _clean_sentence_fragment(str(d.get("reason") or ""))
            if reason:
                nc_reasons.append(reason)
    uncompared = measured - delta_compared
    first_reason = nc_reasons[0] if nc_reasons else ""
    if not first_reason:
        raw_bl_reason = str(bl.get("reason") or "")
        m = re.search(r"not comparable \(([^)]+)\)", raw_bl_reason)
        if m:
            first_reason = _clean_sentence_fragment(m.group(1))
    return uncompared, measured, first_reason


def _baseline_state(rep: Dict[str, Any], counts: Optional[Dict[str, int]] = None) -> Tuple[bool, str]:
    """Return (has_active_delta, phrase) describing base-model comparison status."""
    bl = rep.get("baseline")
    delta_compared = int(rep.get("delta_layers_compared") or 0)
    if not isinstance(bl, dict):
        return False, "without base-model comparison"
    bl_status = str(bl.get("status") or "")
    if bl_status == "COMPARED" and delta_compared > 0:
        c = counts if counts is not None else _layer_counts(rep)
        measured = c["measured"]
        partial_suffix = (
            f" on {delta_compared} of {measured} layers"
            if measured > 0 and delta_compared < measured
            else ""
        )
        if bl.get("source") == "model-card":
            tm = rep.get("timing") if isinstance(rep.get("timing"), dict) else {}
            b_dl = tm.get("baseline_bytes_downloaded")
            if not isinstance(b_dl, int) or b_dl <= 0:
                b_dl = bl.get("bytes_read")
            if isinstance(b_dl, int) and b_dl > 0:
                return (
                    True,
                    f"with base-model comparison{partial_suffix} (auto-selected from model card, "
                    f"also downloaded {_format_bytes_brief(b_dl)} of base weights)",
                )
            b_need = rep.get("baseline_bytes_needed")
            if isinstance(b_need, int) and b_need > 0:
                return (
                    True,
                    f"with base-model comparison{partial_suffix} (auto-selected from model card, "
                    f"also downloads {_format_bytes_brief(b_need)} of base weights)",
                )
            return True, f"with base-model comparison{partial_suffix} (auto-selected from model card)"
        return True, f"with base-model comparison{partial_suffix}"
    if bl_status in ("NOT_COMPARABLE", "UNAVAILABLE"):
        return False, "without base-model comparison (baseline not comparable)"
    if bl_status == "COMPARED":
        return False, "against the trusted baseline"
    return False, "without base-model comparison"


def _is_single_neuron_signal(sig: str) -> bool:
    return (
        "high gate-up alignment" in sig
        or "extreme positive 3-projection outlier" in sig
    )


def _translate_delta_signal(body: str) -> str:
    m = _DELTA_EXPERT_ROUTER_RE.match(body)
    if m:
        exp = m.group(1)
        if "unchanged" in body:
            return f"expert {exp}: router weights changed relative to the base model while other experts stayed unchanged"
        return f"expert {exp}: router weights changed much more than the other experts relative to the base model"

    m = _DELTA_EXPERT_NEURON_RE.match(body)
    if m:
        return (
            f"expert {m.group(1)}: one neuron (neuron {m.group(2)}) changed much more than "
            "other neurons relative to the base model"
        )

    m = _DELTA_EXPERT_LOWRANK_RE.match(body)
    if m:
        return f"expert {m.group(1)}: weight change is concentrated in a low-rank direction relative to the base model"

    m = _DELTA_EXPERT_RATIO_RE.match(body)
    if m:
        return (
            f"expert {m.group(1)}: changed {m.group(2)} more than the other experts "
            "relative to the base model"
        )

    m = _DELTA_EXPERT_UNCHANGED_RE.match(body)
    if m:
        return f"expert {m.group(1)}: changed relative to the base model while other experts stayed unchanged"

    m = _DELTA_SHARED_NEURON_RE.match(body)
    if m:
        return (
            f"shared expert: one neuron (neuron {m.group(1)}) changed much more than "
            "other neurons relative to the base model"
        )

    m = _DELTA_LAYER_RATIO_RE.match(body)
    if m:
        return f"changed {m.group(1)} more than other layers relative to the base model"

    m = _DELTA_LAYER_UNCHANGED_RE.match(body)
    if m:
        return "changed relative to the base model while most other layers stayed unchanged"

    if _DELTA_LAYER_LOWRANK_RE.match(body):
        return "weight change is concentrated in a low-rank direction relative to the base model"

    m = _DELTA_NEURON_RE.match(body)
    if m:
        return (
            f"one neuron (neuron {m.group(1)}) changed much more than "
            "other neurons relative to the base model"
        )

    m = _DELTA_NORM_CHANNEL_RATIO_RE.match(body)
    if m:
        return (
            f"pre-MLP norm channel {m.group(1)} changed {m.group(2)} more than "
            "other channels relative to the base model"
        )

    m = _DELTA_NORM_CHANNEL_UNCHANGED_RE.match(body)
    if m:
        return (
            f"pre-MLP norm channel {m.group(1)} changed ({m.group(2)}) relative to the base model "
            "while most norm channels stayed unchanged"
        )

    m = _DELTA_NORM_CHANNEL_ABS_RE.match(body)
    if m:
        return f"pre-MLP norm channel {m.group(1)} changed by {m.group(2)} relative to the base model"

    m = _DELTA_NORM_LAYER_RATIO_RE.match(body)
    if m:
        return f"pre-MLP norm changed {m.group(1)} more than other layers relative to the base model"

    m = _DELTA_NORM_LAYER_UNCHANGED_RE.match(body)
    if m:
        return (
            f"pre-MLP norm changed ({m.group(1)}) relative to the base model "
            "while most other layers stayed unchanged"
        )

    m = _DELTA_NORM_LAYER_ABS_RE.match(body)
    if m:
        return f"pre-MLP norm changed by {m.group(1)} relative to the base model"

    return f"relative to the base model: {body}"


def translate_layer_findings(layer_res: Dict[str, Any]) -> List[str]:
    """
    Translate one layer's signals and incomplete state into concise plain-English lines.
    Unknown signal kinds fall back verbatim to the raw signal text (forward-compatible with new signals).
    """
    status = str(layer_res.get("status") or "")
    if status == "SKIPPED":
        reason = _clean_sentence_fragment(str(layer_res.get("reason") or "could not be measured"))
        return [f"skipped ({reason})"]

    signals = list(layer_res.get("signals") or [])
    is_moe = layer_res.get("kind") == "moe"
    sibling_used = str(layer_res.get("expert_basis") or "").startswith("dense-thresholds+sibling-outlier")

    out: List[str] = []
    seen_lines: set[str] = set()

    def _add(line: str) -> None:
        if line and line not in seen_lines:
            seen_lines.add(line)
            out.append(line)

    # First pass: note which experts have confirmed single-neuron signals so redundant pooled lines collapse
    confirmed_single_neuron_experts: set[int] = set()
    for sig in signals:
        if sig.startswith("expert ") and _is_single_neuron_signal(sig):
            m = _EXPERT_PREFIX_RE.match(sig)
            if m:
                confirmed_single_neuron_experts.add(int(m.group(1)))

    # Translate signals preserving order; deduplicate single-neuron hits per scope
    seen_dense_sn = False
    seen_shared_sn = False
    seen_pooled_sn = False
    seen_expert_sn: set[int] = set()

    for sig in signals:
        if not isinstance(sig, str) or not sig.strip():
            continue
        if sig.startswith("weight delta: "):
            _add(_translate_delta_signal(sig[len("weight delta: "):]))
            continue
        if _is_single_neuron_signal(sig):
            if sig.startswith("expert "):
                m = _EXPERT_PREFIX_RE.match(sig)
                if m:
                    e_id = int(m.group(1))
                    if e_id not in seen_expert_sn:
                        seen_expert_sn.add(e_id)
                        if sibling_used or "sibling_z=" in sig:
                            _add(
                                f"expert {e_id}: one neuron behaves like a planted trigger "
                                "(one expert differs strongly from the other experts in this layer)"
                            )
                        else:
                            _add(f"expert {e_id}: one neuron behaves like a planted trigger")
                    continue
            if sig.startswith("shared expert:"):
                if not seen_shared_sn:
                    seen_shared_sn = True
                    _add("shared expert: one neuron behaves like a planted trigger")
                continue
            if sig.startswith("pooled "):
                if layer_res.get("pooled_unconfirmed"):
                    if not seen_pooled_sn:
                        seen_pooled_sn = True
                        _add(
                            "one neuron behaves like a planted trigger "
                            "(not confirmed against sibling experts in this layer)"
                        )
                elif not confirmed_single_neuron_experts:
                    if not seen_pooled_sn:
                        seen_pooled_sn = True
                        _add("one neuron behaves like a planted trigger")
                continue
            if not is_moe:
                if not seen_dense_sn:
                    seen_dense_sn = True
                    _add("one neuron behaves like a planted trigger")
                continue

        m_scale = _EXPERT_SCALE_RE.match(sig)
        if m_scale:
            _add(
                f"expert {m_scale.group(1)}: weights are scaled up {m_scale.group(2)} "
                "relative to the other experts in this layer"
            )
            continue

        m_rtr = _ROUTER_RATIO_RE.match(sig)
        if m_rtr:
            _add(
                f"expert {m_rtr.group(1)}: the router weights for this expert are unusually large "
                f"compared with the other experts (its router row is {m_rtr.group(2)} the typical length)"
            )
            continue

        m_rtr_ext = _ROUTER_EXTREME_RE.match(sig)
        if m_rtr_ext:
            _add(
                f"expert {m_rtr_ext.group(1)}: the router weights for this expert are extremely large "
                "compared with the other experts"
            )
            continue

        # Unknown signal kind: fall back verbatim
        _add(sig)

    unmeasured = list(layer_res.get("unmeasured") or [])
    if unmeasured:
        n_unm = len(unmeasured)
        preview = ", ".join(str(x) for x in unmeasured[:3])
        more = f", +{n_unm - 3} more" if n_unm > 3 else ""
        _add(f"{_plural(n_unm, 'tensor')} could not be measured ({preview}{more})")

    return out


def summary(report: Dict[str, Any]) -> str:
    """
    One plain sentence: what was checked (N layers, MoE or dense, with or without base-model comparison),
    what was found, and how that compares to official models when moe.CALIBRATION is calibrated.
    """
    rep, _ = _unwrap_report(report)
    status = str(rep.get("status") or "SKIPPED")
    counts = _layer_counts(rep)
    has_delta, bl_phrase = _baseline_state(rep, counts)

    if status == "SKIPPED":
        reason = _clean_sentence_fragment(str(rep.get("reason") or "the model could not be scanned"))
        return f"Layer scan was skipped: {reason}."

    if status == "TOO_LARGE":
        need = rep.get("bytes_needed")
        limit = rep.get("max_bytes")
        b_need = rep.get("baseline_bytes_needed") or 0
        if isinstance(need, int) and isinstance(limit, int):
            total_mb = (need + int(b_need)) / 1e6
            limit_mb = limit / 1e6
            return (
                f"Stopped before downloading weights: layer scan needs {total_mb:.0f} MB, "
                f"which exceeds --max-bytes ({limit_mb:.0f} MB)."
            )
        reason = _clean_sentence_fragment(str(rep.get("reason") or "exceeded --max-bytes limit"))
        return f"Stopped before downloading weights: {reason}."

    if status == "IDENTICAL_TO_BASELINE":
        if rep.get("layers_identical") == "all":
            return (
                "Compared against the trusted baseline: every byte matches the baseline "
                "(same SHA-256), so no weights were downloaded."
            )
        n_id = counts["identical"] or counts["total"]
        return (
            f"Checked {_plural(n_id, 'layer')} against the trusted baseline: "
            f"all {n_id} layers are byte-identical to the baseline."
        )

    scope = _scope_phrase(counts, incomplete=(status == "INCOMPLETE"))
    cal_txt = (
        calibration_clause(single_model_qualifier=has_delta, fmt=rep.get("format"))
        if counts["moe"] > 0
        else None
    )

    if status == "NO_SIGNAL":
        cal_part = f" ({cal_txt})" if cal_txt else ""
        return f"Checked {scope} {bl_phrase}: no weight anomaly found{cal_part}."

    if status == "TRIAGE_REVIEW":
        flagged_layers = list(rep.get("layers_flagged") or [])
        if not flagged_layers:
            flagged_layers = [
                int(r["layer"])
                for r in (rep.get("results") or [])
                if r.get("status") == "TRIAGE_REVIEW" and "layer" in r
            ]
        k = len(flagged_layers)
        delta_flagged = list(rep.get("delta_layers_flagged") or [])
        exp_pairs = [
            (int(item["layer"]), int(item["expert"]))
            for item in (rep.get("experts_flagged") or [])
            if isinstance(item, dict) and "layer" in item and "expert" in item
        ]
        detail_parts: List[str] = []
        if exp_pairs:
            detail_parts.append(_format_layer_expert_list(exp_pairs, parens=False))
        elif flagged_layers:
            lbl = "layer" if len(flagged_layers) == 1 else "layers"
            detail_parts.append(f"{lbl} {_format_id_list(flagged_layers)}")
        if delta_flagged:
            detail_parts.append(f"{_plural(len(delta_flagged), 'layer')} flagged by base-model delta")
        if cal_txt:
            detail_parts.append(cal_txt)
        paren = f" ({'; '.join(detail_parts)})" if detail_parts else ""
        verb = "layer has" if k == 1 else "layers have"
        return f"Checked {scope} {bl_phrase}: {k} {verb} triage signals{paren}."

    if status == "INCOMPLETE":
        reasons: List[str] = []
        if counts["skipped"] > 0:
            reasons.append(f"{_plural(counts['skipped'], 'layer')} could not be measured")
        unm_cnt = int(rep.get("unmeasured_tensors") or 0)
        unm_layers = len(rep.get("layers_with_unmeasured") or [])
        if unm_cnt > 0:
            reasons.append(
                f"{_plural(unm_cnt, 'tensor')} in {_plural(max(unm_layers, 1), 'layer')} could not be measured"
            )
        if not reasons:
            raw_reason = _clean_sentence_fragment(str(rep.get("reason") or "some weights could not be measured"))
            reasons.append(raw_reason)
        return f"Checked {scope} {bl_phrase}: scan incomplete because {' and '.join(reasons)}."

    return f"Checked {scope} {bl_phrase}: finished with status {status}."


def _collect_delta_targets(rep: Dict[str, Any]) -> Tuple[List[int], List[Tuple[int, int]]]:
    layers: List[int] = []
    pairs: List[Tuple[int, int]] = []
    for r in rep.get("results") or []:
        d = r.get("delta")
        if not isinstance(d, dict) or d.get("status") != "COMPARED":
            continue
        if not d.get("signals"):
            continue
        lid = int(r["layer"])
        if lid not in layers:
            layers.append(lid)
        for e in d.get("experts_flagged") or []:
            pairs.append((lid, int(e)))
    for lid in rep.get("delta_layers_flagged") or []:
        if int(lid) not in layers:
            layers.append(int(lid))
    return sorted(layers), sorted(set(pairs))


def _baseline_command(
    is_remote: bool, target: str, rep: Optional[Dict[str, Any]] = None
) -> str:
    if is_remote:
        return f"weightsentry scan-remote {target} --deep --baseline-repo <org/base-GGUF>"
    fmt = str((rep or {}).get("format") or "").strip().lower()
    raw_path = str((rep or {}).get("path") or "").strip().lower()
    if fmt == "gguf" or raw_path.endswith(".gguf"):
        placeholder = "<base-model.gguf>"
    elif fmt == "safetensors" or raw_path:
        placeholder = "<base-model-dir>"
    else:
        placeholder = "<base-model>"
    return f"weightsentry xray-layers {target} --baseline {placeholder}"


def _partial_delta_step(uncompared: int, first_reason: str) -> str:
    why_txt = f" ({first_reason})" if first_reason else ""
    return (
        f"{_plural(uncompared, 'layer')} could not be compared with the base model{why_txt}; "
        "use a baseline in the same format and quantization."
    )


def next_steps(report: Dict[str, Any]) -> List[str]:
    """Concrete actions for the reader, most important first, with exact commands where possible."""
    rep, repo_id = _unwrap_report(report)
    status = str(rep.get("status") or "SKIPPED")
    is_remote, target = _target_for_cmd(rep, repo_id)
    counts = _layer_counts(rep)
    has_delta, _ = _baseline_state(rep, counts)
    partial_uncompared, _, partial_reason = _partial_delta_info(rep, counts)
    bl = rep.get("baseline") if isinstance(rep.get("baseline"), dict) else None
    steps: List[str] = []

    if status == "SKIPPED":
        reason = str(rep.get("reason") or "")
        low = reason.lower()
        if "optional dependency missing" in low or "no module named" in low:
            steps.append("Install the optional layer-scan dependencies: pip install 'weightsentry[layers]'")
        elif "--file-filter" in reason:
            steps.append(
                f"Pick one GGUF quantization with --file-filter: "
                f"weightsentry scan-remote {target} --file-filter '*Q4_K_M*' --deep"
            )
        else:
            steps.append(
                "Verify that the target is a readable GGUF file or supported model directory with SwiGLU layers, "
                "and re-run with --json to see the full error."
            )
        return steps

    if status == "TOO_LARGE":
        steps.append(
            f"Re-run with a higher --max-bytes limit, or sample specific layers: "
            f"weightsentry scan-remote {target} --deep --layers 0,15,31"
        )
        steps.append(
            f"Pass a trusted base repository to skip layers byte-identical to the original: "
            f"{_baseline_command(True, target)}"
        )
        return steps

    if status == "IDENTICAL_TO_BASELINE":
        steps.append(
            "Verify that the baseline repository you passed is the official release you trust, "
            "and still review container and chat-template checks before loading."
        )
        return steps

    if status == "TRIAGE_REVIEW":
        delta_layers, delta_pairs = _collect_delta_targets(rep)
        exp_pairs = [
            (int(item["layer"]), int(item["expert"]))
            for item in (rep.get("experts_flagged") or [])
            if isinstance(item, dict) and "layer" in item and "expert" in item
        ]
        flagged_layers = list(rep.get("layers_flagged") or [])
        if not flagged_layers:
            flagged_layers = [
                int(r["layer"])
                for r in (rep.get("results") or [])
                if r.get("status") == "TRIAGE_REVIEW" and "layer" in r
            ]

        if delta_layers:
            if delta_pairs:
                where = _format_layer_expert_list(delta_pairs)
                steps.append(
                    f"Inspect the weight-delta outliers in {where} — concentrated changes in specific "
                    "experts or neurons relative to the base model are unusual for normal finetuning."
                )
            else:
                lbl = "layer" if len(delta_layers) == 1 else "layers"
                steps.append(
                    f"Inspect {lbl} {_format_id_list(delta_layers)} — concentrated single-layer or low-rank "
                    "changes relative to the base model are unusual for normal finetuning."
                )
            if bl is not None and bl.get("source") == "model-card":
                steps.append(
                    "The base model came from the uploader's model card; re-run against a base model you trust directly: "
                    f"{_baseline_command(is_remote, target, rep)}"
                )
        elif not has_delta:
            steps.append(f"Compare with the base model you trust: {_baseline_command(is_remote, target, rep)}")
            if bl is not None and bl.get("status") in ("NOT_COMPARABLE", "UNAVAILABLE") and bl.get("reason"):
                steps.append(
                    f"Base-model comparison did not run ({_clean_sentence_fragment(str(bl['reason']))}); "
                    "use a baseline in the same format and quantization."
                )
        else:
            # has_delta is True, but delta itself was quiet while single-model check flagged
            where = (
                _format_layer_expert_list(exp_pairs)
                if exp_pairs
                else f"layer{'s' if len(flagged_layers) != 1 else ''} {_format_id_list(flagged_layers)}"
            )
            steps.append(
                f"Single-model triage flagged {where} while the base-model delta found no anomaly; "
                "check whether the same outlier already exists in the official base model."
            )

        if partial_uncompared > 0:
            steps.append(_partial_delta_step(partial_uncompared, partial_reason))

        if not delta_layers:
            if exp_pairs:
                where = _format_layer_expert_list(exp_pairs)
                steps.append(
                    f"Inspect {where} with --verbose or --json to review the raw metrics, "
                    "and verify model provenance before loading."
                )
            elif flagged_layers:
                lbl = "layer" if len(flagged_layers) == 1 else "layers"
                steps.append(
                    f"Inspect {lbl} {_format_id_list(flagged_layers)} with --verbose or --json to review "
                    "the raw metrics, and verify model provenance before loading."
                )
        else:
            steps.append(
                "Re-run with --verbose or --json to inspect the full per-layer metrics, "
                "and verify model provenance before loading."
            )

        unm_cnt = int(rep.get("unmeasured_tensors") or 0)
        if counts["skipped"] > 0 or unm_cnt > 0:
            parts: List[str] = []
            if counts["skipped"] > 0:
                parts.append(f"{_plural(counts['skipped'], 'layer')} skipped")
            if unm_cnt > 0:
                parts.append(f"{_plural(unm_cnt, 'tensor')} unmeasured")
            steps.append(
                f"Also note incomplete coverage ({', '.join(parts)}): tampering in unmeasured weights "
                "would not be detected by this scan."
            )
        return steps

    if status == "INCOMPLETE":
        unm_cnt = int(rep.get("unmeasured_tensors") or 0)
        unm_layers = list(rep.get("layers_with_unmeasured") or [])
        if unm_cnt > 0:
            sample_names: List[str] = []
            for r in rep.get("results") or []:
                for tn in r.get("unmeasured") or []:
                    if str(tn) not in sample_names:
                        sample_names.append(str(tn))
                    if len(sample_names) >= 4:
                        break
                if len(sample_names) >= 4:
                    break
            preview = f" ({', '.join(sample_names)}{', ...' if unm_cnt > len(sample_names) else ''})" if sample_names else ""
            steps.append(
                f"{_plural(unm_cnt, 'tensor')} in {_plural(max(len(unm_layers), 1), 'layer')}{preview} "
                "could not be measured — weight tampering in unmeasured tensors would not be detected."
            )
        if counts["skipped"] > 0:
            skipped_ids = [
                int(r["layer"])
                for r in (rep.get("results") or [])
                if r.get("status") == "SKIPPED" and "layer" in r
            ]
            first_reason = next(
                (str(r.get("reason") or "") for r in (rep.get("results") or []) if r.get("status") == "SKIPPED"),
                "",
            )
            why_txt = f" ({_clean_sentence_fragment(first_reason)})" if first_reason else ""
            lbl = "Layer" if len(skipped_ids) == 1 else "Layers"
            steps.append(
                f"{lbl} {_format_id_list(skipped_ids)} could not be measured{why_txt} — "
                "weight tampering in skipped layers would not be detected."
            )
        if not has_delta:
            steps.append(
                f"Compare with the base model you trust to check coverage and weight changes: "
                f"{_baseline_command(is_remote, target, rep)}"
            )
        elif partial_uncompared > 0:
            steps.append(_partial_delta_step(partial_uncompared, partial_reason))
        steps.append(
            "Verify file hashes and provenance against the official release before loading, "
            "or re-run with --verbose / --json for details."
        )
        return steps

    # NO_SIGNAL (or any other completed state)
    if not has_delta:
        flag = "--baseline-repo" if is_remote else "--baseline"
        steps.append(
            f"These checks found no weight anomaly; this is not proof of absence. "
            f"For finetunes, compare with the base model ({flag}): {_baseline_command(is_remote, target, rep)}"
        )
        if bl is not None and bl.get("status") in ("NOT_COMPARABLE", "UNAVAILABLE") and bl.get("reason"):
            steps.append(
                f"Base-model comparison did not run ({_clean_sentence_fragment(str(bl['reason']))}); "
                "pass a baseline in the same format and quantization."
            )
    else:
        if partial_uncompared > 0:
            steps.append(_partial_delta_step(partial_uncompared, partial_reason))
        steps.append(
            "These checks and the base-model comparison found no weight anomaly; this is not proof of absence "
            "(weight-delta thresholds are unmeasured heuristics and do not cover attention layers or dense full-finetune backdoors)."
        )
        if bl is not None and bl.get("source") == "model-card":
            steps.append(
                "The base model came from the uploader's model card; re-run with an explicit trusted baseline if needed: "
                f"{_baseline_command(is_remote, target, rep)}"
            )
    steps.append(
        "Still run container and chat-template checks (weightsentry scan) and keep runtime capability isolation enabled."
    )
    return steps
