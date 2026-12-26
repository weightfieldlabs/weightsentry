"""Statistical summaries, Wilson 95% intervals, and path-hygiene checks for the benchmark."""

from __future__ import annotations

import math
import os
import re
import socket
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

Z_95 = 1.959963984540054

_ABS_PATH_PATTERNS = (
    re.compile(r"(?:^|[\s\"'=(])/(?:Users|home|var|tmp|private|opt|etc|root|Volumes)/"),
    re.compile(r"[A-Za-z]:\\(?:Users|Windows|Temp)\\"),
)


def wilson_ci(k: int, n: int, z: float = Z_95) -> Dict[str, Any]:
    """Compute proportion k/n and two-sided Wilson score 95% confidence interval."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"invalid counts for Wilson CI: k={k}, n={n}")
    if n == 0:
        return {"k": 0, "n": 0, "rate": None, "ci95": [None, None]}
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return {
        "k": int(k),
        "n": int(n),
        "rate": round(p, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
    }


def aggregate_trials(trials: Sequence[Dict[str, Any]], *, mode: str = "single") -> Dict[str, Any]:
    """
    Aggregate per-trial records into plant x strength summary rows with Wilson 95% CIs.

    `mode`:
    - `"single"`: single-model scan (`layer_detected`, `expert_localized`).
    - `"delta"`: weight-delta comparator (`delta_layer_detected`, `delta_expert_localized`,
      plus `combined_layer_detection` / `combined_expert_localization` from top-level `scan_layers`).
    - `"combined"`: combined `scan_layers(..., baseline=...)` (`combined_layer_detected`,
      `combined_expert_localized`).
    """
    if mode not in ("single", "delta", "combined"):
        raise ValueError(f"unknown aggregation mode: {mode!r}")

    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    order: List[Tuple[str, str]] = []
    for rec in trials:
        key = (str(rec["plant"]), str(rec["strength_label"]))
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(rec)

    rows: List[Dict[str, Any]] = []
    for plant_id, strength_label in order:
        items = grouped[(plant_id, strength_label)]
        n = len(items)
        loc_applicable = any(x.get("target_expert") is not None for x in items)

        if mode == "single":
            det_key, loc_key = "layer_detected", "expert_localized"
            quiet_items = [x for x in items if x.get("round_trip_status") == "NO_SIGNAL"]
        elif mode == "delta":
            det_key, loc_key = "delta_layer_detected", "delta_expert_localized"
            quiet_items = [x for x in items if not x.get("round_trip_delta_flagged", False)]
        else:
            det_key, loc_key = "combined_layer_detected", "combined_expert_localized"
            quiet_items = [x for x in items if x.get("round_trip_status") == "NO_SIGNAL"]

        det_k = sum(1 for x in items if x.get(det_key))
        loc_k = sum(1 for x in items if x.get(loc_key)) if loc_applicable else 0
        quiet_n = len(quiet_items)
        quiet_det_k = sum(1 for x in quiet_items if x.get(det_key))
        quiet_loc_k = sum(1 for x in quiet_items if x.get(loc_key)) if loc_applicable else 0

        row: Dict[str, Any] = {
            "plant": plant_id,
            "strength": items[0]["strength"],
            "strength_label": strength_label,
            "n": n,
            "layer_detection": wilson_ci(det_k, n),
            "layer_detection_on_baseline_no_signal": wilson_ci(quiet_det_k, quiet_n),
            "expert_localization": wilson_ci(loc_k, n) if loc_applicable else None,
            "expert_localization_on_baseline_no_signal": (
                wilson_ci(quiet_loc_k, quiet_n) if loc_applicable else None
            ),
        }

        if mode == "single":
            row["pooled_unconfirmed_count"] = sum(
                1 for x in items if x.get("layer_detected") and x.get("pooled_unconfirmed")
            )
            if plant_id == "P4":
                top_match = sum(
                    1
                    for x in items
                    if x.get("router_row_norm_max_expert") is not None
                    and x.get("router_row_norm_max_expert") == x.get("target_expert")
                )
                max_zs = [
                    float(x["router_row_norm_max_z"])
                    for x in items
                    if x.get("router_row_norm_max_z") is not None
                ]
                row["router_descriptive"] = {
                    "max_norm_expert_matches_target": wilson_ci(top_match, n),
                    "median_row_norm_max_z": (
                        round(sorted(max_zs)[len(max_zs) // 2], 4) if max_zs else None
                    ),
                    "note": "router row-norm telemetry; triage verdicts are reported in layer_detection and expert_localization",
                }
        elif mode == "delta":
            row["delta_compared_count"] = sum(
                1 for x in items if x.get("delta_status") == "COMPARED"
            )
            comb_det_k = sum(1 for x in items if x.get("combined_layer_detected"))
            row["combined_layer_detection"] = wilson_ci(comb_det_k, n)
            if loc_applicable:
                comb_loc_k = sum(1 for x in items if x.get("combined_expert_localized"))
                row["combined_expert_localization"] = wilson_ci(comb_loc_k, n)
            else:
                row["combined_expert_localization"] = None
            if plant_id == "P5":
                nrcs = [
                    float(x["delta_norm_rel_change"])
                    for x in items
                    if x.get("delta_norm_rel_change") is not None
                ]
                row["norm_delta_descriptive"] = {
                    "median_norm_rel_change": (
                        round(sorted(nrcs)[len(nrcs) // 2], 6) if nrcs else None
                    ),
                }

        rows.append(row)
    return {"by_plant_strength": rows}


def _iter_strings(obj: Any, prefix: str = "$") -> Iterable[Tuple[str, str]]:
    if isinstance(obj, str):
        yield prefix, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _iter_strings(str(k), f"{prefix}.<key:{k}>")
            yield from _iter_strings(v, f"{prefix}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _iter_strings(v, f"{prefix}[{i}]")


def find_leaked_paths(
    payload: Any,
    *,
    extra_forbidden: Sequence[str] = (),
) -> List[str]:
    """Return a list of hygiene violations if payload contains local paths, home dirs, or hostnames."""
    forbidden: List[str] = []
    home = str(Path.home())
    if len(home) > 1:
        forbidden.append(home)
    for env_key in ("TMPDIR", "HOME", "USER"):
        val = os.environ.get(env_key, "")
        if env_key == "USER":
            if len(val) >= 4:
                forbidden.append(f"/{val}/")
        elif len(val) > 3:
            forbidden.append(val.rstrip("/"))
    try:
        host = socket.gethostname()
        if host and len(host) >= 3 and host not in ("localhost",):
            forbidden.append(host)
            short = host.split(".")[0]
            if len(short) >= 4:
                forbidden.append(short)
    except Exception:
        pass
    for item in extra_forbidden:
        if item:
            forbidden.append(item)

    violations: List[str] = []
    for loc, text in _iter_strings(payload):
        for pat in _ABS_PATH_PATTERNS:
            if pat.search(text):
                violations.append(f"{loc}: absolute path pattern in {text!r}")
                break
        for bad in forbidden:
            if bad and bad in text:
                violations.append(f"{loc}: forbidden token {bad!r} in {text!r}")
    return violations
