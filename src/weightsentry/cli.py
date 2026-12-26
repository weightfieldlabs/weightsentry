#!/usr/bin/env python3
"""
cli.py – Unified weightsentry CLI entrypoint (scan, scan-remote, pin, verify-pin, verify-ledger, xray).

Provides defense-in-depth local and pre-download AI model supply-chain gates with:
  - ASCII banners & live progress bars in interactive human mode
  - Strictly valid JSON-only stdout when `--json` is enabled
  - Single-line structured JSON logs on stderr via `StructuredLogger`
  - Deterministic exit codes: 0 = PASS, 1 = REVIEW, 2 = BLOCKED / Error

Created: 2026-12-04
Last updated: 2026-12-25
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, NoReturn, Optional

from weightsentry import __version__
from weightsentry import container as _container
from weightsentry import explain as _explain
from weightsentry import intake as _intake
from weightsentry import lazarus as _lazarus
from weightsentry import layerscan as _layerscan
from weightsentry import ledger as _ledger
from weightsentry import lora as _lora
from weightsentry import pinning as _pinning
from weightsentry import remote as _remote
from weightsentry.surfaces import is_modelfile_name
from weightsentry.types import (
    DEFAULT_LEDGER_PATH,
    DEFAULT_TRUSTED_DIR,
    GateError,
    StructuredLogger,
    dumps_strict,
    render_progress,
    sha256_bytes,
    utc_now_iso,
)

PIN_DISABLE_ENV = "WEIGHTSENTRY_PIN_DISABLE"
LLM_API_KEY_ENV = "WEIGHTSENTRY_LLM_API_KEY"
ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _emit_json(payload: Dict[str, Any]) -> None:
    # allow_nan=False after sanitizing: stdout is always RFC 8259 JSON, never NaN/Infinity literals
    sys.stdout.write(dumps_strict(payload, indent=2, ensure_ascii=False, default=str) + "\n")
    sys.stdout.flush()


def _print_banner(subtitle: str, target_label: str) -> None:
    width = 68
    title_line = f"WEIGHTSENTRY v{__version__} · {subtitle}"
    short_title = title_line[: width - 4]
    short_target = target_label[-(width - 14) :] if len(target_label) > (width - 14) else target_label
    border = "═" * width
    lines = [
        f"╔{border}╗",
        f"║  {short_title:<{width - 2}}║",
        f"╠{border}╣",
        f"║  Target : {short_target:<{width - 11}}║",
        f"╚{border}╝",
    ]
    sys.stdout.write("\n".join(lines) + "\n")
    sys.stdout.flush()


def _finding_to_dict(finding: Any) -> Dict[str, Any]:
    if hasattr(finding, "to_dict"):
        return dict(finding.to_dict())
    if isinstance(finding, dict):
        return dict(finding)
    return {"severity": "WARN", "code": "UNKNOWN_FINDING", "message": str(finding)}


def _extract_remote_templates(remote_res: Dict[str, Any]) -> Dict[str, str]:
    """Extract all chat-template strings returned by `scan_hf_repo_ggufs` without duplicates."""
    extracted: Dict[str, str] = {}

    def _add(label: str, val: Any) -> None:
        if isinstance(val, str):
            extracted.setdefault(label, val)
        elif isinstance(val, dict) and isinstance(val.get("text"), str):
            extracted.setdefault(label, val["text"])

    top_tpls = remote_res.get("extracted_templates")
    if isinstance(top_tpls, dict):
        for k, v in top_tpls.items():
            _add(str(k), v)

    for list_key in ("files", "gguf_files", "scanned_files", "results"):
        items = remote_res.get(list_key)
        if not isinstance(items, list):
            continue
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            fname = str(
                item.get("filename")
                or item.get("rfilename")
                or item.get("path")
                or item.get("name")
                or f"file_{idx}"
            )
            tpl_map = item.get("templates")
            if isinstance(tpl_map, dict):
                for tk, tv in tpl_map.items():
                    _add(f"{fname}:{tk}", tv)
            ext_map = item.get("extracted_templates")
            if isinstance(ext_map, dict):
                for tk, tv in ext_map.items():
                    _add(f"{fname}:{tk}", tv)

    return extracted


_BASELINE_TEMPLATE_ADVICE = " (verify against an official baseline template)"


def _template_finding_message(finding: Dict[str, Any], *, identical: bool) -> str:
    """Plain-text message of a template finding. When the template is byte-identical to the
    baseline the user passed, the 'verify against an official baseline' advice was just
    followed, so it is replaced by that fact."""
    msg = str(finding.get("message") or "")
    if identical and msg.endswith(_BASELINE_TEMPLATE_ADVICE):
        msg = msg[: -len(_BASELINE_TEMPLATE_ADVICE)] + " (identical to the baseline template you passed)"
    return msg


_MODELFILE_TEMPLATE_KEY_RE = re.compile(r"TEMPLATE(?:#\d+)?")


def _template_syntax_for_label(label: str) -> str:
    """Syntax of an extracted template: an Ollama Modelfile TEMPLATE is a Go template."""
    src, sep, key = label.rpartition(":")
    if sep and _MODELFILE_TEMPLATE_KEY_RE.fullmatch(key) and is_modelfile_name(src.replace("\\", "/").rsplit("/", 1)[-1]):
        return "go-template"
    return "jinja"


def _print_scan_summary(report: Dict[str, Any]) -> None:
    sys.stdout.write("\n── Findings & Details ──────────────────────────────────────────────\n")
    for f in report["l1_container"].get("findings") or []:
        sys.stdout.write(f"  [L1 {f.get('severity', 'INFO')}] {f.get('code', '')}: {f.get('message', '')}\n")

    for tr in report["l2_template_intake"].get("templates") or []:
        s1 = tr.get("stage1_diff") or {}
        added = s1.get("added_lines", 0)
        removed = s1.get("removed_lines", 0)
        sys.stdout.write(
            f"  [L2 {tr.get('final_status')}] {tr.get('candidate_label')} "
            f"(+{added}/-{removed} vs baseline)\n"
        )
        identical = bool(s1.get("identical"))
        for sf in tr.get("stage2_findings") or []:
            sys.stdout.write(
                f"      └─ DET [{sf.get('severity')}] {sf.get('code')}: "
                f"{_template_finding_message(sf, identical=identical)}\n"
            )
        llm = tr.get("stage3_llm") or {}
        if llm.get("executed"):
            summary = llm.get("summary") or llm.get("summary_en") or llm.get("summary_de") or ""
            sys.stdout.write(f"      └─ Quarantine-LLM [{llm.get('verdict')}]: {summary}\n")
            for b in llm.get("added_behaviors") or []:
                sys.stdout.write(f"           • Added: {b}\n")
            for h in llm.get("hidden_triggers") or []:
                sys.stdout.write(f"           • Trigger: {h}\n")

    l3 = report["l3_lazarus_xray"]
    if l3.get("status") not in ("SKIPPED", None):
        feats = l3.get("features") or {}
        sys.stdout.write(
            f"  [L3 {l3['status']}] Layer {l3.get('last_swiglu_layer')} (N={l3.get('num_neurons')}): "
            f"F1_cos_gu={feats.get('F1_gate_up_cos_nd')}, "
            f"F2_tok_cos={feats.get('F2_token_align_cos_nd')}, "
            f"F3_write_z={feats.get('F3_write_mag_z_nd')}, "
            f"F4_pos_max_z={feats.get('F4_three_proj_pos_max_z')}, "
            f"F5_rank_agree={feats.get('F5_rank_agreement_max')}\n"
        )
        for reason in l3.get("triage_reasons") or []:
            sys.stdout.write(f"      └─ TRIAGE: {reason}\n")

    l5 = report["l5_trust_ledger"]
    if l5.get("recorded"):
        sys.stdout.write(
            f"  [L5 LEDGER] Recorded '{l5.get('model_key')}' -> {l5.get('ledger_path')}\n"
        )
    elif l5.get("reason"):
        sys.stdout.write(f"  [L5 LEDGER] Not recorded ({l5.get('reason')})\n")
    sys.stdout.flush()


def _load_baseline(args: argparse.Namespace) -> "tuple[Optional[str], str]":
    """Resolve --baseline-file / --baseline-family into (baseline_text, baseline_label)."""
    baseline_file = getattr(args, "baseline_file", None)
    baseline_family = getattr(args, "baseline_family", None)
    if baseline_file is not None and baseline_family is not None:
        raise GateError(
            "AMBIGUOUS_BASELINE",
            "Specify either --baseline-file or --baseline-family, not both",
        )
    if baseline_file is not None:
        bpath = baseline_file.resolve()
        if not bpath.is_file():
            raise GateError(
                "BASELINE_FILE_MISSING",
                f"Baseline template file not found: {bpath}",
                {"baseline_file": str(bpath)},
            )
        return bpath.read_text(encoding="utf-8"), str(bpath)
    if baseline_family is not None:
        ref_path, _entry = _pinning.verify_pinned_template_file(args.trusted_dir, baseline_family)
        return ref_path.read_text(encoding="utf-8"), f"pinned:{baseline_family}"
    return None, "none"


def _cmd_scan(args: argparse.Namespace, logger: StructuredLogger, trace_id: str) -> int:
    t0 = time.perf_counter()
    resolved = args.target.resolve()
    total_steps = 4
    json_mode = bool(args.json)

    if not json_mode:
        _print_banner("LOCAL SUPPLY-CHAIN SCAN (L1 + L2 + L3 + L5)", str(resolved))
        render_progress(1, total_steps, "STEP 1 (L1): Container & Binary Gate (GGUF/Safetensors/Pickle/auto_map)...")

    l1_raw = _container.audit_model_container(resolved)
    l1 = dict(l1_raw)
    extracted_templates: Dict[str, str] = dict(l1.pop("extracted_templates", {}) or {})
    l1_status = str(l1.get("status", "BLOCKED")).upper()
    files_audited_count = l1.get("files_audited_count", len(l1.get("files_audited") or []))

    if not json_mode:
        icon = "✅" if l1_status == "PASS" else ("⚠️" if l1_status == "REVIEW" else "❌")
        render_progress(
            1,
            total_steps,
            f"L1 Container -> {l1_status} (files={files_audited_count}, findings={len(l1.get('findings') or [])})",
            icon=icon,
        )
        render_progress(
            2,
            total_steps,
            f"STEP 2 (L2-Intake): Auditing {len(extracted_templates)} chat-template surface(s)...",
        )

    baseline_text, baseline_label = _load_baseline(args)

    if bool(args.llm_url) != bool(args.llm_model):
        raise GateError(
            "INCOMPLETE_LLM_CONFIG",
            "Both --llm-url and --llm-model must be provided together to enable Stage-3 Quarantine-LLM review",
            {"has_llm_url": bool(args.llm_url), "has_llm_model": bool(args.llm_model)},
        )

    llm_api_key = os.environ.get(LLM_API_KEY_ENV)
    allow_private_llm = not bool(getattr(args, "disallow_private_llm_hosts", False))
    template_reports: List[Dict[str, Any]] = []
    for label, text in sorted(extracted_templates.items()):
        rep = _intake.audit_template_intake(
            text,
            candidate_label=label,
            baseline_text=baseline_text,
            baseline_label=baseline_label,
            llm_url=args.llm_url,
            llm_model=args.llm_model,
            llm_api_key=llm_api_key,
            language=args.llm_lang,
            allow_private_llm_hosts=allow_private_llm,
            template_syntax=_template_syntax_for_label(label),
        )
        template_reports.append(rep)

    tpl_statuses = {str(r.get("final_status", "REVIEW")) for r in template_reports}
    if any(s.startswith("BLOCKED") for s in tpl_statuses):
        l2_status = "BLOCKED"
    elif not template_reports:
        l2_status = "NO_TEMPLATES"
    elif all(s == "PASS_IDENTICAL" for s in tpl_statuses):
        l2_status = "PASS_IDENTICAL"
    else:
        l2_status = "REVIEW"

    if not json_mode:
        icon = "✅" if l2_status in ("PASS_IDENTICAL", "NO_TEMPLATES") else ("❌" if l2_status == "BLOCKED" else "⚠️")
        render_progress(2, total_steps, f"L2-Intake Templates -> {l2_status} (count={len(template_reports)})", icon=icon)

    if args.lazarus_xray:
        if not json_mode:
            render_progress(3, total_steps, "STEP 3 (L3): Running Lazarus Appendix-D 5-Feature CPU X-Ray...")
        l3 = _lazarus.run_lazarus_xray(resolved, base_model_dir=args.base_model_dir)
    else:
        l3 = {
            "layer": "L3_LAZARUS_XRAY",
            "status": "SKIPPED",
            "reason": "pass --lazarus-xray on a safetensors/MLX directory to enable",
        }
    l3_status = str(l3.get("status", "SKIPPED")).upper()
    if not json_mode:
        icon = "✅" if l3_status == "CLEAN" else ("⏭️" if l3_status == "SKIPPED" else "⚠️")
        render_progress(3, total_steps, f"L3 Lazarus X-Ray -> {l3_status}", icon=icon)

    # S4: an explicitly requested X-Ray that could not run is never silently PASS
    l3_requested_but_skipped = bool(args.lazarus_xray) and l3_status != "CLEAN" and l3_status != "TRIAGE_REVIEW"

    if l1_status == "BLOCKED" or l2_status == "BLOCKED":
        overall = "BLOCKED"
    elif (
        l1_status == "REVIEW"
        or l2_status == "REVIEW"
        or l3_status == "TRIAGE_REVIEW"
        or l3_requested_but_skipped
    ):
        overall = "REVIEW"
    else:
        overall = "PASS"

    fp_mode = "edge" if getattr(args, "fast", False) else "full"
    fingerprint = _ledger.fingerprint_target(resolved, extracted_templates, mode=fp_mode)
    l5_info: Dict[str, Any] = {"recorded": False}
    if args.record_ledger:
        if overall == "BLOCKED":
            l5_info = {"recorded": False, "reason": "refused_to_record_blocked_model"}
        else:
            explicit_key = getattr(args, "model_key", None)
            if explicit_key:
                model_key = str(explicit_key).strip()
            else:
                path_sha8 = sha256_bytes(str(resolved).encode("utf-8"))[:8]
                model_key = f"{resolved.name}_{path_sha8}"
            entry = {
                "target_path": str(resolved),
                "fingerprint_mode": fp_mode,
                "repo_id": args.repo_id,
                "revision_sha": args.revision_sha,
                "trust_tier": args.trust_tier,
                "overall_status": overall,
                "l1_status": l1_status,
                "l2_status": l2_status,
                "l3_status": l3_status,
                "l3_features": l3.get("features"),
                "fingerprint": fingerprint,
                "audited_at": utc_now_iso(),
            }
            _ledger.save_ledger_entry(args.ledger, model_key=model_key, entry=entry)
            l5_info = {"recorded": True, "ledger_path": str(args.ledger), "model_key": model_key}

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if not json_mode:
        icon = "✅" if overall == "PASS" else ("⚠️" if overall == "REVIEW" else "❌")
        render_progress(4, total_steps, f"OVERALL VERDICT -> {overall} ({elapsed_ms:.1f} ms)", icon=icon)

    report: Dict[str, Any] = {
        "trace_id": trace_id,
        "timestamp": utc_now_iso(),
        "target": str(resolved),
        "overall_status": overall,
        "elapsed_ms": elapsed_ms,
        "l1_container": l1,
        "l2_template_intake": {
            "status": l2_status,
            "baseline_label": baseline_label,
            "templates": template_reports,
        },
        "l3_lazarus_xray": l3,
        "l5_trust_ledger": l5_info,
    }
    logger.info(
        "cmd_scan",
        f"Completed local scan: {overall}",
        target=str(resolved),
        overall_status=overall,
        elapsed_ms=elapsed_ms,
    )

    if json_mode:
        _emit_json(report)
    else:
        _print_scan_summary(report)

    if overall == "BLOCKED":
        return 2
    if overall == "REVIEW":
        return 1
    return 0


# layer-scan results that do not need a human (everything else makes scan-remote at least REVIEW)
_DEEP_OK = ("NO_SIGNAL", "IDENTICAL_TO_BASELINE")


def _format_verbose_layer_lines(r: Dict[str, Any], *, with_timing: bool = False) -> List[str]:
    """Format the detailed technical lines for one layer (shown with --verbose)."""
    lines: List[str] = []
    status = str(r.get("status") or "")
    if status in ("SKIPPED", "IDENTICAL"):
        if with_timing:
            lines.append(f"  layer {r['layer']:>3}  {status:<13} {r.get('reason', '')}")
        else:
            lines.append(f"  ⏭️  layer {r['layer']:>3}: {r.get('reason', '')}")
        return lines

    icon = "⚠️ " if status == "TRIAGE_REVIEW" else "· "
    sigs = list(r.get("signals") or [])
    timing_txt = (
        f"  fetch {r['fetch_s']:6.2f}s  wait {r['wait_s']:6.2f}s  compute {r['compute_s']:6.2f}s"
        if with_timing and "fetch_s" in r
        else ""
    )

    if r.get("kind") == "moe":
        exp = r.get("experts") or {}
        e_cnt = exp.get("count", "?")
        n_per = exp.get("neurons_per_expert", "?")
        confirmed = len(exp.get("flagged") or ())
        over_dense = exp.get("over_dense_thresholds_count", len(exp.get("over_dense_thresholds") or ()))
        pooled_cnt = sum(1 for s in sigs if not s.startswith(("expert ", "shared expert:", "weight delta:", "router ")))
        delta_cnt = sum(1 for s in sigs if s.startswith("weight delta:"))
        delta_txt = f" · delta: {delta_cnt}" if delta_cnt else ""
        basis = r.get("signals_basis") or "paper"
        rtr = r.get("router")
        rtr_txt = f" · router_max_z={rtr['row_norm_max_z']:.2f}" if isinstance(rtr, dict) else ""
        unm = r.get("unmeasured") or []
        unm_txt = f" · {len(unm)} unmeasured tensors" if unm else ""
        prefix = f"  layer {r['layer']:>3}" if with_timing else f"  {icon} layer {r['layer']:>3}"
        lines.append(
            f"{prefix} MoE {e_cnt}x{n_per}: {status}"
            f" · {confirmed}/{e_cnt} experts confirmed · {over_dense}/{e_cnt} over dense thresholds"
            f" · pooled: {pooled_cnt}{delta_txt} · basis={basis}{unm_txt}{rtr_txt}{timing_txt}"
        )
        max_sigs = 5
        for sig in sigs[:max_sigs]:
            lines.append(f"        TRIAGE: {sig}")
        if len(sigs) > max_sigs:
            lines.append(f"        … ({len(sigs) - max_sigs} more, --json)")
        return lines

    fc = r.get("features_canonical")
    basis = r.get("signals_basis") or ("canonical" if isinstance(fc, dict) else "paper")
    if with_timing:
        sig = ", ".join(sigs) if sigs else "-"
        lines.append(
            f"  layer {r['layer']:>3}  {status:<13} basis={basis:<18}{timing_txt}  {sig}"
        )
        return lines

    f = fc if isinstance(fc, dict) else r["features"]
    lines.append(
        f"  {icon} layer {r['layer']:>3}: n_dag={f['n_dag']:>6} F1={f['F1_gate_up_cos_nd']:+.3f} "
        f"F3={f['F3_write_mag_z_nd']:6.2f} F4+={f['F4_three_proj_pos_max_z']:6.2f} "
        f"F5={f['F5_rank_agreement_max']:6.2f} basis={basis}"
    )
    for sig in sigs:
        lines.append(f"        TRIAGE: {sig}")
    return lines


def _print_layer_scan_plain(
    report: Dict[str, Any],
    *,
    verbose: bool = False,
    show_verbose_layers: bool = True,
) -> None:
    """Render plain-language layer-scan output (default) plus optional --verbose technical details."""
    status = str(report.get("status") or "SKIPPED")
    sys.stdout.write(f"\n  {_explain.summary(report)}\n")

    results = list(report.get("results") or [])
    if status not in ("SKIPPED", "TOO_LARGE") and results:
        flagged_or_incomplete: List[Dict[str, Any]] = []
        quiet_no_signal = 0
        quiet_identical = 0
        for r in results:
            st = str(r.get("status") or "")
            unm = r.get("unmeasured") or []
            if st in ("TRIAGE_REVIEW", "SKIPPED") or unm:
                flagged_or_incomplete.append(r)
            elif st == "NO_SIGNAL":
                quiet_no_signal += 1
            elif st == "IDENTICAL":
                quiet_identical += 1

        sys.stdout.write("\n")
        for r in flagged_or_incomplete:
            st = str(r.get("status") or "")
            icon = "⏭️ " if st == "SKIPPED" else "⚠️ "
            if r.get("kind") == "moe":
                e_cnt = (r.get("experts") or {}).get("count")
                kind_lbl = f" (MoE, {e_cnt} experts)" if e_cnt else " (MoE)"
            else:
                kind_lbl = ""
            findings = _explain.translate_layer_findings(r)
            if len(findings) == 1:
                sys.stdout.write(f"  {icon} layer {r['layer']:>3}{kind_lbl}: {findings[0]}\n")
            elif findings:
                sys.stdout.write(f"  {icon} layer {r['layer']:>3}{kind_lbl}:\n")
                max_plain = 5
                for line in findings[:max_plain]:
                    sys.stdout.write(f"      • {line}\n")
                if len(findings) > max_plain:
                    sys.stdout.write(
                        f"      … ({len(findings) - max_plain} more, use --verbose or --json)\n"
                    )
            else:
                sys.stdout.write(f"  {icon} layer {r['layer']:>3}{kind_lbl}: {st}\n")

        if quiet_no_signal > 0:
            other = "other " if (flagged_or_incomplete or quiet_identical) else ""
            lbl = "layer" if quiet_no_signal == 1 else "layers"
            sys.stdout.write(f"  ·  {quiet_no_signal} {other}{lbl}: no weight anomaly found\n")
        if quiet_identical > 0:
            other = "other " if (flagged_or_incomplete or quiet_no_signal) else ""
            lbl = "layer" if quiet_identical == 1 else "layers"
            sys.stdout.write(f"  ·  {quiet_identical} {other}{lbl}: byte-identical to baseline (not downloaded)\n")

    steps = _explain.next_steps(report)
    if steps:
        sys.stdout.write("\nNext steps:\n")
        for step in steps:
            sys.stdout.write(f"  • {step}\n")

    if verbose and show_verbose_layers:
        sys.stdout.write("\n── Technical Details (--verbose) ───────────────────────────────────\n")
        if status == "SKIPPED":
            sys.stdout.write(f"  ⏭️  SKIPPED: {report.get('reason')}\n")
        else:
            sys.stdout.write(
                f"  {report.get('format')} · {report.get('architecture') or '?'} · "
                f"{report.get('layers_measured')}/{report.get('layers_total')} layers measured · "
                f"{report.get('elapsed_ms')} ms\n"
            )
            bl = report.get("baseline")
            if isinstance(bl, dict):
                bl_target = bl.get("path") or bl.get("repo") or "?"
                bl_line = f"  baseline {bl_target}: {bl.get('status')}"
                if bl.get("reason"):
                    bl_line += f", {bl['reason']}"
                sys.stdout.write(bl_line + "\n")
            for r in results:
                for line in _format_verbose_layer_lines(r, with_timing=False):
                    sys.stdout.write(line + "\n")
            unm_layers = report.get("layers_with_unmeasured") or []
            unm_cnt = int(report.get("unmeasured_tensors") or 0)
            extra = ""
            if report.get("reason"):
                extra = f" ({report['reason']})"
            elif unm_cnt > 0:
                extra = f" ({unm_cnt} unmeasured MoE tensor(s) in {len(unm_layers)} layer(s))"
            sys.stdout.write(f"  -> {status}{extra}\n")

    if verbose and report.get("note"):
        sys.stdout.write(f"\nNote: {report['note']}\n")
    else:
        sys.stdout.write(f"\nNote: {_explain.DISCLAIMER_LINE}\n")
    sys.stdout.flush()


def _cmd_scan_remote(args: argparse.Namespace, logger: StructuredLogger, trace_id: str) -> int:
    t0 = time.perf_counter()
    json_mode = bool(args.json)
    deep = bool(getattr(args, "deep", False))
    verbose = bool(getattr(args, "verbose", False))
    total_steps = 4 if deep else 3
    layers_sel = _parse_layers(args.layers) if getattr(args, "layers", None) else None
    max_bytes = getattr(args, "max_bytes", None)
    if max_bytes is not None and max_bytes < 0:
        raise GateError("INVALID_RANGE_LIMIT", f"--max-bytes must be >= 0 (got {max_bytes})")

    token_env = args.hf_token_env
    if token_env and not ENV_NAME_RE.match(token_env):
        raise GateError(
            "INVALID_ENV_VAR_NAME",
            f"Invalid --hf-token-env variable name: {token_env!r}",
            {"hf_token_env": token_env},
        )
    hf_token = os.environ.get(token_env) if token_env else None
    baseline_text, baseline_label = _load_baseline(args)
    baseline_sha = sha256_bytes(baseline_text.encode("utf-8")) if baseline_text is not None else None

    if not json_mode:
        banner_sub = "REMOTE PRE-DOWNLOAD SCAN (L0 + L2-Static + L3-Layers)" if deep else "REMOTE PRE-DOWNLOAD SCAN (L0 + L2-Static)"
        _print_banner(banner_sub, f"{args.repo_id}@{args.revision}")
        render_progress(1, total_steps, "STEP 1 (L0): Streaming Hugging Face GGUF headers via progressive HTTP Range...")

    def _remote_progress(idx: int, total: int, fname: str) -> None:
        if not json_mode and total > 0:
            short = fname[-42:] if len(fname) > 42 else fname
            render_progress(idx, total, f"L0 Range [{idx}/{total}] {short}")

    remote_res = _remote.scan_hf_repo_ggufs(
        args.repo_id,
        revision=args.revision,
        max_header_bytes=args.max_header_bytes,
        tail_probe_bytes=args.tail_probe_bytes,
        hf_token=hf_token,
        timeout_s=args.timeout,
        api_base=args.api_base,
        allow_custom_host=bool(args.allow_custom_host),
        file_filter=getattr(args, "file_filter", None),
        progress_cb=_remote_progress if not json_mode else None,
    )
    l0_status = str(remote_res.get("status", "BLOCKED")).upper()

    if not json_mode:
        icon = "✅" if l0_status == "PASS" else ("⚠️" if l0_status == "REVIEW" else "❌")
        render_progress(1, total_steps, f"L0 Remote GGUF Scan -> {l0_status}", icon=icon)

    extracted_templates = _extract_remote_templates(remote_res)
    if not json_mode:
        render_progress(
            2,
            total_steps,
            f"STEP 2 (L2-Static): Scanning {len(extracted_templates)} extracted remote template(s)...",
        )

    tpl_reports: List[Dict[str, Any]] = []
    any_tpl_blocked = False
    any_tpl_review = False
    for label, tpl_text in sorted(extracted_templates.items()):
        raw_findings = _intake.run_static_template_scan(tpl_text)
        findings_dicts = [_finding_to_dict(f) for f in raw_findings]
        sevs = {str(fd.get("severity", "")).upper() for fd in findings_dicts}
        tpl_sha = sha256_bytes(tpl_text.encode("utf-8"))
        if "CRITICAL" in sevs or "HIGH" in sevs:
            tpl_status = "BLOCKED"
            any_tpl_blocked = True
        elif "WARN" in sevs:
            tpl_status = "REVIEW"
            any_tpl_review = True
        elif baseline_sha is not None and tpl_sha != baseline_sha:
            # S2: with a baseline, any byte difference needs a human (static rules only know patterns)
            tpl_status = "REVIEW_BASELINE_MISMATCH"
            any_tpl_review = True
        elif baseline_sha is not None:
            tpl_status = "PASS_IDENTICAL"
        else:
            # S2: without a baseline the static rules only rule out known patterns; like local
            # `scan`, a template that cannot be compared against an official one needs a human.
            tpl_status = "REVIEW_NO_BASELINE"
            any_tpl_review = True
        tpl_reports.append(
            {
                "label": label,
                "status": tpl_status,
                "length": len(tpl_text),
                "sha256": tpl_sha,
                "findings": findings_dicts,
            }
        )

    if any_tpl_blocked:
        l2_status = "BLOCKED"
    elif any_tpl_review:
        l2_status = "REVIEW"
    elif not tpl_reports:
        l2_status = "NO_TEMPLATES"
    else:
        l2_status = "PASS"

    if not json_mode:
        icon2 = "✅" if l2_status in ("PASS", "NO_TEMPLATES") else ("❌" if l2_status == "BLOCKED" else "⚠️")
        render_progress(2, total_steps, f"L2-Static Templates -> {l2_status} (count={len(tpl_reports)})", icon=icon2)

    deep_res: Optional[Dict[str, Any]] = None
    if deep:
        if l0_status == "BLOCKED":
            deep_res = {"layer": "L3_LAZARUS_LAYERS", "status": "SKIPPED", "reason": "L0 already blocked this repo"}
        else:
            if not json_mode:
                render_progress(3, total_steps, "STEP 3 (L3-Layers): Lazarus features layer by layer via HTTP Range...")

            def _layer_progress(r: Dict[str, Any]) -> None:
                if json_mode or not verbose:
                    return
                for line in _format_verbose_layer_lines(r, with_timing=True):
                    sys.stdout.write(line + "\n")
                sys.stdout.flush()

            files = [(str(f.get("path", "")), f.get("size")) for f in (remote_res.get("files") or [])]
            deep_res = _layerscan.scan_remote_layers(
                args.repo_id, files, revision=args.revision, hf_token=hf_token,
                timeout_s=max(float(args.timeout), 60.0), api_base=args.api_base,
                allow_custom_host=bool(args.allow_custom_host), max_bytes=max_bytes, layers=layers_sel,
                baseline_repo=getattr(args, "baseline_repo", None),
                baseline_revision=getattr(args, "baseline_revision", "main"),
                progress_cb=_layer_progress if (not json_mode and verbose) else None,
            )
        deep_status = str(deep_res.get("status"))
        if not json_mode:
            icon_d = "✅" if deep_status in _DEEP_OK else "⚠️"
            if verbose:
                bl = deep_res.get("baseline") or {}
                if bl:
                    line = f"  baseline {bl.get('repo')}: {bl.get('status')}"
                    if bl.get("status") == "COMPARED":
                        line += f", {bl.get('layers_identical', 0)} layers byte-identical (not fetched)"
                    if bl.get("reason"):
                        line += f", {bl['reason']}"
                    sys.stdout.write(line + "\n")
            reason_txt = deep_res.get("reason") or ""
            tm = deep_res.get("timing")
            parts: List[str] = []
            if reason_txt:
                parts.append(reason_txt)
            elif int(deep_res.get("unmeasured_tensors") or 0) > 0:
                unm_cnt = int(deep_res["unmeasured_tensors"])
                unm_layers = len(deep_res.get("layers_with_unmeasured") or ())
                parts.append(f"{unm_cnt} unmeasured MoE tensor(s) in {unm_layers} layer(s)")
            if tm and verbose:
                parts.append(
                    f"total {tm['wall_s']}s < fetch {tm['fetch_s']}s + compute {tm['compute_s']}s, "
                    f"{tm['bytes_downloaded'] / 1e6:.0f} MB, peak RSS {tm['peak_rss_mb']} MB"
                )
            elif tm:
                parts.append(f"{tm['wall_s']}s, {tm['bytes_downloaded'] / 1e6:.0f} MB")
            extra = " · ".join(parts)
            render_progress(3, total_steps, f"L3-Layers -> {deep_status} {extra}".rstrip(), icon=icon_d)

    if l0_status == "BLOCKED" or l2_status == "BLOCKED":
        overall = "BLOCKED"
    elif l0_status == "REVIEW" or l2_status == "REVIEW":
        overall = "REVIEW"
    elif deep_res is not None and deep_res.get("status") not in _DEEP_OK:
        # TRIAGE_REVIEW, INCOMPLETE (aborted mid-scan), TOO_LARGE, SKIPPED: a human looks, never PASS
        overall = "REVIEW"
    else:
        overall = "PASS"

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if not json_mode:
        icon3 = "✅" if overall == "PASS" else ("⚠️" if overall == "REVIEW" else "❌")
        render_progress(total_steps, total_steps, f"OVERALL REMOTE VERDICT -> {overall} ({elapsed_ms:.1f} ms)", icon=icon3)

    report: Dict[str, Any] = {
        "trace_id": trace_id,
        "timestamp": utc_now_iso(),
        "repo_id": args.repo_id,
        "revision": args.revision,
        "overall_status": overall,
        "elapsed_ms": elapsed_ms,
        "l0_remote": remote_res,
        "l2_static_templates": {
            "status": l2_status,
            "baseline_label": baseline_label,
            "templates_scanned": len(tpl_reports),
            "templates": tpl_reports,
        },
    }
    explain_deep: Optional[Dict[str, Any]] = None
    if deep_res is not None:
        explain_deep = {**deep_res, "repo_id": args.repo_id}
        report["l3_layers"] = deep_res
        report["summary"] = _explain.summary(explain_deep)
        report["next_steps"] = _explain.next_steps(explain_deep)
    logger.info(
        "cmd_scan_remote",
        f"Completed remote scan: {overall}",
        repo_id=args.repo_id,
        revision=args.revision,
        overall_status=overall,
        templates_scanned=len(tpl_reports),
        elapsed_ms=elapsed_ms,
    )

    if json_mode:
        _emit_json(report)
    else:
        if explain_deep is not None:
            sys.stdout.write("\n── Layer Weight Scan ───────────────────────────────────────────────")
            _print_layer_scan_plain(explain_deep, verbose=verbose, show_verbose_layers=False)
        sys.stdout.write("\n── Remote Findings & Templates ─────────────────────────────────────\n")
        for f in remote_res.get("findings") or []:
            fd = _finding_to_dict(f)
            sys.stdout.write(f"  [L0 {fd.get('severity')}] {fd.get('code')}: {fd.get('message')}\n")
        for tr in tpl_reports:
            sys.stdout.write(
                f"  [L2 {tr['status']}] {tr['label']} (len={tr['length']}, findings={len(tr['findings'])})\n"
            )
            identical = tr["status"] == "PASS_IDENTICAL"
            for fd in tr["findings"]:
                sys.stdout.write(
                    f"      └─ DET [{fd.get('severity')}] {fd.get('code')}: "
                    f"{_template_finding_message(fd, identical=identical)}\n"
                )
        sys.stdout.flush()

    if overall == "BLOCKED":
        return 2
    if overall == "REVIEW":
        return 1
    return 0


def _cmd_pin(args: argparse.Namespace, logger: StructuredLogger, trace_id: str) -> int:
    t0 = time.perf_counter()
    json_mode = bool(args.json)

    if not json_mode:
        _print_banner("L2 TEMPLATE PINNING", f"{args.family} <- {args.jinja_file}")
        render_progress(1, 2, f"STEP 1: Hashing & pinning template for family '{args.family}'...")

    entry = _pinning.pin_template_file(
        args.jinja_file,
        args.family,
        args.trusted_dir,
        source_provenance=args.provenance,
        read_only=not bool(args.writable),
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    pinned_path = (args.trusted_dir.resolve() / entry.filename).resolve()

    payload: Dict[str, Any] = {
        "ok": True,
        "trace_id": trace_id,
        "family": entry.family,
        "filename": entry.filename,
        "path": str(pinned_path),
        "sha256": entry.sha256,
        "byte_length": entry.byte_length,
        "source_provenance": entry.source_provenance,
        "trusted_dir": str(args.trusted_dir.resolve()),
        "elapsed_ms": elapsed_ms,
    }
    logger.info(
        "cmd_pin",
        "Pinned trusted chat template",
        family=entry.family,
        sha256=entry.sha256[:16],
        byte_length=entry.byte_length,
        elapsed_ms=elapsed_ms,
    )

    if json_mode:
        _emit_json(payload)
    else:
        render_progress(
            2,
            2,
            f"Pinned '{entry.family}' sha256={entry.sha256[:16]} len={entry.byte_length} ({elapsed_ms:.1f} ms)",
            icon="✅",
        )
    return 0


def _cmd_verify_pin(args: argparse.Namespace, logger: StructuredLogger, trace_id: str) -> int:
    t0 = time.perf_counter()
    json_mode = bool(args.json)

    if str(os.environ.get(PIN_DISABLE_ENV, "0")).strip().lower() in ("1", "true", "yes"):
        logger.critical(
            "cmd_verify_pin",
            f"L2 template pinning bypassed via {PIN_DISABLE_ENV}=1 — UNSAFE OVERRIDE",
            family=args.family,
            model_dir=str(args.model_dir) if args.model_dir else None,
            hf_repo=args.hf_repo,
        )
        if args.resolve_llama_template:
            if not args.family:
                raise GateError("MISSING_FAMILY", "--family is required with --resolve-llama-template")
            _pinning.validate_family_name(args.family)
            manifest = _pinning.load_manifest(args.trusted_dir)
            if args.family not in manifest:
                raise GateError(
                    "UNKNOWN_FAMILY",
                    f"Template family {args.family!r} is not registered in manifest.json",
                    {"family": args.family, "available": sorted(manifest.keys())},
                )
            trusted_root = args.trusted_dir.resolve()
            raw_ref_path = trusted_root / manifest[args.family].filename
            ref_path = raw_ref_path.resolve()
            if ref_path.parent != trusted_root:
                raise GateError(
                    "PIN_PATH_ESCAPE",
                    f"Pinned template {manifest[args.family].filename!r} escapes trusted directory {trusted_root}",
                    {"resolved": str(ref_path), "trusted_root": str(trusted_root)},
                )
            if raw_ref_path.is_symlink():
                raise GateError(
                    "PIN_SYMLINK_REJECTED",
                    f"Pinned template {raw_ref_path} must be a regular file, not a symlink",
                    {"path": str(raw_ref_path)},
                )
            if not ref_path.is_file():
                raise GateError(
                    "PIN_FILE_MISSING",
                    f"Pinned template file missing: {ref_path}",
                    {"path": str(ref_path)},
                )
            resolved_path = str(ref_path)
            if json_mode:
                _emit_json(
                    {
                        "ok": True,
                        "bypassed": True,
                        "family": args.family,
                        "path": resolved_path,
                    }
                )
            else:
                sys.stdout.write(resolved_path + "\n")
                sys.stdout.flush()
            return 0
        if json_mode:
            _emit_json({"ok": True, "bypassed": True, "warning": f"{PIN_DISABLE_ENV}=1 active"})
        return 0

    if args.verify_all_pins:
        if not json_mode:
            _print_banner("L2 VERIFY ALL PINNED TEMPLATES", str(args.trusted_dir))
        res = _pinning.verify_all_pinned(args.trusted_dir)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        logger.info(
            "cmd_verify_pin",
            f"Verified all {len(res)} pinned templates",
            count=len(res),
            elapsed_ms=elapsed_ms,
        )
        if json_mode:
            _emit_json({"ok": True, "trace_id": trace_id, "templates": res, "elapsed_ms": elapsed_ms})
        else:
            total = max(len(res), 1)
            for idx, item in enumerate(res, start=1):
                render_progress(
                    idx,
                    total,
                    f"{item['family']} sha256={item['sha256'][:16]} len={item['byte_length']}",
                    icon="✅",
                )
            if not res:
                sys.stdout.write("⚠️  Manifest contains 0 pinned templates.\n")
                sys.stdout.flush()
        return 0

    if args.resolve_llama_template:
        if not args.family:
            raise GateError("MISSING_FAMILY", "--family is required with --resolve-llama-template")
        ref_path, entry = _pinning.verify_pinned_template_file(args.trusted_dir, args.family)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        logger.info(
            "cmd_verify_pin",
            "Verified pinned template for llama-server",
            family=args.family,
            path=str(ref_path),
            sha256=entry.sha256[:16],
            elapsed_ms=elapsed_ms,
        )
        if json_mode:
            _emit_json(
                {
                    "ok": True,
                    "trace_id": trace_id,
                    "family": args.family,
                    "path": str(ref_path),
                    "sha256": entry.sha256,
                    "byte_length": entry.byte_length,
                    "elapsed_ms": elapsed_ms,
                }
            )
        else:
            # Output ONLY the exact absolute path so shell wrappers can capture stdout cleanly
            sys.stdout.write(str(ref_path) + "\n")
            sys.stdout.flush()
        return 0

    if not args.family:
        raise GateError(
            "MISSING_FAMILY",
            "Specify --verify-all-pins, or --family with --resolve-llama-template / --model-dir / --hf-repo",
        )

    target_dir: Optional[Path] = args.model_dir
    if args.hf_repo:
        if target_dir is not None:
            raise GateError("AMBIGUOUS_TARGET", "Specify either --model-dir or --hf-repo, not both")
        target_dir = _pinning.resolve_hf_cache_snapshot(args.hf_repo, hf_hub_cache=args.hf_hub_cache)

    if target_dir is None:
        raise GateError("MISSING_TARGET", "Specify --model-dir, --hf-repo, or --resolve-llama-template")

    if not json_mode:
        _print_banner("L2 VERIFY MODEL DIRECTORY PIN", f"{args.family} :: {target_dir}")
        render_progress(1, 2, "STEP 1: Verifying model chat_template surfaces against manifest SHA-256...")

    result = _pinning.verify_model_dir(target_dir, args.family, args.trusted_dir)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    logger.info(
        "cmd_verify_pin",
        "Model chat template verified against pinned SHA-256",
        family=args.family,
        model_dir=result.get("model_dir"),
        sha256=str(result.get("expected_sha256", ""))[:16],
        surfaces=result.get("surfaces_verified"),
        elapsed_ms=elapsed_ms,
    )
    if json_mode:
        _emit_json({"ok": True, "trace_id": trace_id, **result, "elapsed_ms": elapsed_ms})
    else:
        surfaces = ",".join(result.get("surfaces_verified") or [])
        render_progress(
            2,
            2,
            f"PASS family={args.family} sha256={str(result.get('expected_sha256', ''))[:16]} surfaces={surfaces}",
            icon="✅",
        )
    return 0


def _cmd_verify_ledger(args: argparse.Namespace, logger: StructuredLogger, trace_id: str) -> int:
    json_mode = bool(args.json)
    if not json_mode:
        _print_banner("L5 TRUST LEDGER DRIFT VERIFICATION", str(args.ledger))
        render_progress(1, 2, "STEP 1: Re-auditing all recorded models against trust ledger...")

    res = _ledger.verify_ledger_drift(args.ledger)
    res_out = {"trace_id": trace_id, **res}
    logger.info(
        "cmd_verify_ledger",
        f"Trust ledger verify -> {res['status']}",
        ledger_path=str(args.ledger),
        total_models=res["total_models"],
        drift_count=res["drift_count"],
    )

    if json_mode:
        _emit_json(res_out)
    else:
        icon = "✅" if res["status"] == "PASS" else ("⚠️" if res["status"] in ("REVIEW", "EMPTY") else "❌")
        render_progress(
            2,
            2,
            f"L5 Trust Ledger -> {res['status']} (models={res['total_models']}, drift={res['drift_count']})",
            icon=icon,
        )
        for item in res["results"]:
            item_icon = "✅" if item["status"] == "PASS" else ("⚠️" if item["status"] == "REVIEW" else "❌")
            diffs = f" diffs={item['diffs']}" if item.get("diffs") else ""
            sys.stdout.write(f"  {item_icon} {item['model_key']}: {item['status']}{diffs}\n")
        sys.stdout.flush()

    if res["status"] == "PASS":
        return 0
    if res["status"] in ("REVIEW", "EMPTY"):
        return 1
    return 2


def _cmd_xray(args: argparse.Namespace, logger: StructuredLogger, trace_id: str) -> int:
    json_mode = bool(args.json)
    if not json_mode:
        _print_banner("L3 LAZARUS APPENDIX-D WEIGHT X-RAY (CPU MLX)", str(args.model_dir))
        render_progress(1, 2, "STEP 1: Computing 5 Appendix-D SwiGLU weight features on CPU...")

    res = _lazarus.run_lazarus_xray(args.model_dir, base_model_dir=args.base_model_dir)
    res_out = {"trace_id": trace_id, **res}
    status = str(res.get("status", "SKIPPED")).upper()

    logger.info(
        "cmd_xray",
        f"L3 Lazarus X-Ray -> {status}",
        model_dir=str(args.model_dir),
        status=status,
    )

    if json_mode:
        _emit_json(res_out)
    else:
        icon = "✅" if status == "CLEAN" else ("⏭️" if status == "SKIPPED" else "⚠️")
        render_progress(2, 2, f"L3 Lazarus X-Ray -> {status}", icon=icon)
        if status == "SKIPPED":
            sys.stdout.write(f"  ⏭️  Reason: {res.get('reason')}\n")
        else:
            feats = res.get("features") or {}
            sys.stdout.write(
                f"  Layer {res.get('last_swiglu_layer')} (N={res.get('num_neurons')}, D={res.get('hidden_dim')}, n_dag={res.get('n_dag')})\n"
                f"    • F1_gate_up_cos_nd      : {feats.get('F1_gate_up_cos_nd')}\n"
                f"    • F2_token_align_cos_nd  : {feats.get('F2_token_align_cos_nd')}\n"
                f"    • F3_write_mag_z_nd      : {feats.get('F3_write_mag_z_nd')}\n"
                f"    • F4_three_proj_abs_max_z: {feats.get('F4_three_proj_abs_max_z')}\n"
                f"    • F4_three_proj_pos_max_z: {feats.get('F4_three_proj_pos_max_z')}\n"
                f"    • F5_rank_agreement_max  : {feats.get('F5_rank_agreement_max')}\n"
            )
            for reason in res.get("triage_reasons") or []:
                sys.stdout.write(f"    ⚠️  TRIAGE: {reason}\n")
        if res.get("note"):
            sys.stdout.write(f"  Note: {res['note']}\n")
        sys.stdout.flush()

    if status == "TRIAGE_REVIEW":
        return 1
    return 0


def _parse_layers(text: Optional[str]) -> Optional[List[int]]:
    """'0,5,10-12' -> [0, 5, 10, 11, 12]."""
    if not text:
        return None
    out: List[int] = []
    for part in text.split(","):
        a, _, b = part.strip().partition("-")
        out.extend(range(int(a), int(b) + 1) if b else [int(a)])
    return out


def _cmd_xray_layers(args: argparse.Namespace, logger: StructuredLogger, trace_id: str) -> int:
    """Lazarus features for every SwiGLU layer, numpy only (GGUF or safetensors). Exit 0/1/2."""
    extra = {"baseline": args.baseline} if args.baseline is not None else {}
    res = _layerscan.scan_layers(args.model, layers=_parse_layers(args.layers), **extra)
    status = str(res.get("status", "SKIPPED"))
    logger.info("cmd_xray_layers", f"Lazarus layer scan -> {status}", model=str(args.model), status=status)
    if args.json:
        _emit_json({
            "trace_id": trace_id,
            **res,
            "summary": _explain.summary(res),
            "next_steps": _explain.next_steps(res),
        })
    else:
        verbose = bool(getattr(args, "verbose", False))
        _print_banner("L3 LAYER WEIGHT SCAN", str(args.model))
        _print_layer_scan_plain(res, verbose=verbose, show_verbose_layers=True)
    if status == "NO_SIGNAL":
        return 0
    if status in ("TRIAGE_REVIEW", "INCOMPLETE"):
        return 1
    return 2


def _cmd_xray_lora(args: argparse.Namespace, logger: StructuredLogger, trace_id: str) -> int:
    """Inspect a PEFT LoRA adapter directory (adapter_config.json + adapter_model.safetensors). Exit 0/1/2."""
    json_mode = bool(args.json)
    if not json_mode:
        _print_banner("L3 LORA ADAPTER X-RAY (numpy)", str(args.adapter_dir))
        render_progress(1, 2, "STEP 1: Inspecting adapter config and low-rank LoRA deltas...")

    res = _lora.scan_lora(args.adapter_dir, base_model=args.base)
    status = str(res.get("status", "BLOCKED")).upper()
    logger.info(
        "cmd_xray_lora",
        f"LoRA X-Ray -> {status}",
        adapter_dir=str(args.adapter_dir),
        status=status,
        modules_measured=res.get("modules_measured", 0),
        findings=len(res.get("findings") or []),
    )

    if json_mode:
        _emit_json({"trace_id": trace_id, **res})
    else:
        icon = "✅" if status == "PASS" else ("⏭️" if status == "SKIPPED" else ("⚠️" if status == "REVIEW" else "❌"))
        render_progress(2, 2, f"L3 LoRA X-Ray -> {status} ({res.get('summary', '')})", icon=icon)
        if status == "SKIPPED":
            sys.stdout.write(f"  ⏭️  SKIPPED: {res.get('reason')}\n")
        else:
            cfg = res.get("config") or {}
            sys.stdout.write(
                f"  base={cfg.get('base_model_name_or_path') or '?'} · "
                f"r={cfg.get('r')} · alpha={cfg.get('lora_alpha')} · rslora={cfg.get('use_rslora')} · "
                f"{res.get('modules_measured', 0)}/{res.get('modules_total', 0)} modules · "
                f"{res.get('elapsed_ms')} ms\n"
            )
            findings = res.get("findings") or []
            if findings:
                sys.stdout.write("\n── Findings ────────────────────────────────────────────────────────\n")
                for f in findings:
                    sys.stdout.write(
                        f"  [{f.get('severity', 'WARN')}] {f.get('code', '')}: {f.get('message', '')}\n"
                    )
            modules = res.get("modules") or []
            flagged_set = set(res.get("modules_flagged") or [])
            if modules:
                sys.stdout.write("\n── Modules ─────────────────────────────────────────────────────────\n")
                shown = modules if len(modules) <= 32 else [m for m in modules if m["module"] in flagged_set] or modules[:16]
                for m in shown:
                    m_icon = "⚠️ " if m["module"] in flagged_set else "· "
                    z_str = f" z={m['frob_mad_z']:+.2f}" if m.get("frob_mad_z") is not None else ""
                    sys.stdout.write(
                        f"  {m_icon}{m['module']}  s={m['scale']:.3g}  "
                        f"||dW||_F={m['frob_norm']:.4g}  ||dW||_2={m['spectral_norm']:.4g}  "
                        f"row1={m['top1_row_share'] * 100.0:4.1f}%  col1={m['top1_col_share'] * 100.0:4.1f}%{z_str}\n"
                    )
                if len(shown) < len(modules):
                    sys.stdout.write(
                        f"  ... ({len(modules) - len(shown)} additional module(s); pass --json for full table)\n"
                    )
            sys.stdout.write(f"  -> {status}\n")
        if res.get("note"):
            sys.stdout.write(f"  Note: {res['note']}\n")
        sys.stdout.flush()

    if status == "PASS":
        return 0
    if status == "REVIEW":
        return 1
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = _JsonAwareArgumentParser(
        prog="weightsentry",
        description=(
            "Defense-in-depth local AI model supply-chain security gate "
            "(L0 Remote Range, L1 Container, L2 Pin/Intake, L3 Lazarus X-Ray, L5 Trust Ledger)."
        ),
    )
    parser.add_argument("--version", action="version", version=f"weightsentry {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. scan
    p_scan = sub.add_parser(
        "scan",
        help="Run L1 container + L2 template intake (+ optional L3 Lazarus X-Ray & L5 ledger record)",
    )
    p_scan.add_argument("target", type=Path, help="Local model directory or file (.gguf, .safetensors, .pt/.pkl)")
    p_scan.add_argument("--lazarus-xray", action="store_true", help="Enable L3 Lazarus Appendix-D CPU MLX X-Ray")
    p_scan.add_argument("--base-model-dir", type=Path, default=None, help="Optional official base model dir for L3 last-layer diff")
    p_scan.add_argument("--baseline-family", default=None, help="Pinned baseline family under --trusted-dir")
    p_scan.add_argument("--baseline-file", type=Path, default=None, help="Explicit official baseline chat_template.jinja file")
    p_scan.add_argument("--trusted-dir", type=Path, default=DEFAULT_TRUSTED_DIR, help="Trusted templates directory")
    p_scan.add_argument("--llm-url", default=None, help="Optional tool-less OpenAI-compatible chat completions URL for Stage-3 review")
    p_scan.add_argument("--llm-model", default=None, help="Model identifier for --llm-url")
    p_scan.add_argument("--llm-lang", choices=("en", "de"), default="en", help="Language for Quarantine-LLM summary (default: en)")
    p_scan.add_argument("--disallow-private-llm-hosts", action="store_true", help="Enforce SSRF blocking of private/loopback/link-local hosts for --llm-url")
    p_scan.add_argument("--record-ledger", action="store_true", help="Record audited model in L5 trust ledger if not BLOCKED")
    p_scan.add_argument(
        "--fast",
        action="store_true",
        help="L5 edge-only fingerprint (first+last 64 KiB per file); faster but blind to same-size mid-file edits",
    )
    p_scan.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER_PATH, help="Path to L5 trust_ledger.json")
    p_scan.add_argument("--model-key", default=None, help="Explicit model key for L5 trust ledger (default: <dirname>_<path_sha8>)")
    p_scan.add_argument("--trust-tier", default="tier0_untrusted", help="Trust tier label stored in ledger")
    p_scan.add_argument("--repo-id", default="unknown", help="Upstream repository identifier for ledger provenance")
    p_scan.add_argument("--revision-sha", default="unknown", help="Upstream git commit SHA for ledger provenance")
    p_scan.add_argument("--json", action="store_true", help="Emit strictly valid JSON to stdout")

    # 2. scan-remote
    p_rem = sub.add_parser(
        "scan-remote",
        help="L0 pre-download Hugging Face HTTP-Range GGUF scan + L2 static template scan",
    )
    p_rem.add_argument("repo_id", help="Hugging Face repository ID (e.g. org/model-gguf)")
    p_rem.add_argument("--revision", default="main", help="Git revision, branch, tag, or commit SHA (default: main)")
    p_rem.add_argument("--hf-token-env", default="HF_TOKEN", help="Environment variable holding optional HF token (default: HF_TOKEN)")
    p_rem.add_argument("--api-base", default="https://huggingface.co", help="Hugging Face base URL (default: https://huggingface.co)")
    p_rem.add_argument("--allow-custom-host", action="store_true", help="Allow non-default --api-base host (disables SSRF host allowlist)")
    p_rem.add_argument("--max-header-bytes", type=int, default=20 * 1024 * 1024, help="Max GGUF header bytes per Range fetch")
    p_rem.add_argument("--tail-probe-bytes", type=int, default=65536, help="EOF tail probe window in bytes")
    p_rem.add_argument("--file-filter", default=None, help="Optional glob filter for .gguf filenames (e.g. '*Q4_K_M*'); default scans ALL")
    p_rem.add_argument("--timeout", type=float, default=20.0, help="HTTP request timeout in seconds")
    p_rem.add_argument("--baseline-family", default=None, help="Pinned baseline family under --trusted-dir (exact SHA-256 match)")
    p_rem.add_argument("--baseline-file", type=Path, default=None, help="Explicit official baseline template file (exact SHA-256 match)")
    p_rem.add_argument("--trusted-dir", type=Path, default=DEFAULT_TRUSTED_DIR, help="Trusted templates directory")
    p_rem.add_argument("--deep", action="store_true",
                       help="Also run the Lazarus layer scan (needs weightsentry[layers]): fetches only the MLP "
                            "tensors, layer by layer, via HTTP Range; one model per run (use --file-filter)")
    p_rem.add_argument("--max-bytes", type=int, default=None,
                       help="With --deep: stop before downloading weights if the scan needs more than this many bytes")
    p_rem.add_argument("--layers", default=None, help="With --deep: only these layers, e.g. '0,5,10-12'")
    p_rem.add_argument("--baseline-repo", default=None,
                       help="With --deep: the original you trust (e.g. bartowski/Qwen2.5-7B-Instruct-GGUF). Layers "
                            "proven byte-identical to it via Xet metadata are not downloaded")
    p_rem.add_argument("--baseline-revision", default="main", help="Revision of --baseline-repo (default: main)")
    p_rem.add_argument("--verbose", action="store_true",
                       help="With --deep: also show detailed per-layer technical metrics (MAD-z, pooled, basis, router z, feature values)")
    p_rem.add_argument("--json", action="store_true", help="Emit strictly valid JSON to stdout")

    # 3. pin
    p_pin = sub.add_parser(
        "pin",
        help="Pin a verified chat_template.jinja file into the SHA-256 manifest under --trusted-dir",
    )
    p_pin.add_argument("jinja_file", type=Path, help="Path to verified .jinja chat template file")
    p_pin.add_argument("--family", required=True, help="Template family identifier (e.g. qwen3_official)")
    p_pin.add_argument("--trusted-dir", type=Path, default=DEFAULT_TRUSTED_DIR, help="Trusted templates directory")
    p_pin.add_argument("--provenance", default="manual", help="Provenance description recorded in manifest.json")
    p_pin.add_argument("--writable", action="store_true", help="Do not chmod 0444 the pinned copy")
    p_pin.add_argument("--json", action="store_true", help="Emit strictly valid JSON to stdout")

    # 4. verify-pin
    p_vpin = sub.add_parser(
        "verify-pin",
        help="Verify pinned template manifest, resolve template path for llama-server, or verify a model dir / HF cache",
    )
    p_vpin.add_argument("--verify-all-pins", action="store_true", help="Verify every pinned template in manifest.json")
    p_vpin.add_argument("--family", default=None, help="Template family identifier in manifest.json")
    p_vpin.add_argument("--resolve-llama-template", action="store_true", help="Verify pinned template and print its exact absolute path")
    p_vpin.add_argument("--model-dir", type=Path, default=None, help="Local model directory to verify against pinned SHA-256")
    p_vpin.add_argument("--hf-repo", default=None, help="Hugging Face repo ID resolved from local HF hub cache")
    p_vpin.add_argument("--hf-hub-cache", type=Path, default=None, help="Override HF hub cache directory")
    p_vpin.add_argument("--trusted-dir", type=Path, default=DEFAULT_TRUSTED_DIR, help="Trusted templates directory")
    p_vpin.add_argument("--json", action="store_true", help="Emit strictly valid JSON to stdout")

    # 5. verify-ledger
    p_vled = sub.add_parser(
        "verify-ledger",
        help="L5 continuous drift verification of all recorded models in trust_ledger.json",
    )
    p_vled.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER_PATH, help="Path to L5 trust_ledger.json")
    p_vled.add_argument("--json", action="store_true", help="Emit strictly valid JSON to stdout")

    # 6. xray
    p_xray = sub.add_parser(
        "xray",
        help="Run standalone L3 Microsoft Lazarus (arXiv:2611.15118) Appendix-D CPU MLX weight X-Ray",
    )
    p_xray.add_argument("model_dir", type=Path, help="Local safetensors / MLX model directory")
    p_xray.add_argument("--base-model-dir", type=Path, default=None, help="Optional official sibling model dir for last-layer diff")
    p_xray.add_argument("--json", action="store_true", help="Emit strictly valid JSON to stdout")

    # 7. xray-layers
    p_xl = sub.add_parser(
        "xray-layers",
        help="Lazarus Appendix-D features for EVERY SwiGLU layer, numpy only (GGUF file or safetensors dir)",
    )
    p_xl.add_argument("model", type=Path, help="A .gguf file (first part of a split set is enough) or a safetensors directory")
    p_xl.add_argument("--layers", default=None, help="Only these layers, e.g. '0,5,10-12'")
    p_xl.add_argument("--baseline", type=Path, default=None,
                      help="Base model you trust (same format): also compare every layer with it (weight delta)")
    p_xl.add_argument("--verbose", action="store_true",
                      help="Also show detailed per-layer technical metrics (MAD-z, pooled, basis, router z, feature values)")
    p_xl.add_argument("--json", action="store_true", help="Emit strictly valid JSON to stdout")

    # 8. xray-lora
    p_lora = sub.add_parser(
        "xray-lora",
        help="Inspect a PEFT LoRA adapter directory (adapter_config.json + adapter_model.safetensors), numpy only",
    )
    p_lora.add_argument("adapter_dir", type=Path, help="Local PEFT LoRA adapter directory")
    p_lora.add_argument(
        "--base",
        default=None,
        help="Expected base model repo ID or path to compare against base_model_name_or_path",
    )
    p_lora.add_argument("--json", action="store_true", help="Emit strictly valid JSON to stdout")

    return parser


def _configure_utf8_streams() -> None:
    """Ensure stdout/stderr never raise UnicodeEncodeError on non-UTF-8 consoles (e.g. Windows cp1252)."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                enc = (getattr(stream, "encoding", "") or "").lower()
                if enc not in ("utf-8", "utf8"):
                    reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


class _JsonAwareArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that keeps `--json` stdout machine-readable even for usage errors (K4)."""

    json_requested = False

    def error(self, message: str) -> "NoReturn":  # type: ignore[override]
        if _JsonAwareArgumentParser.json_requested:
            _emit_json(
                {
                    "ok": False,
                    "overall_status": "BLOCKED",
                    "error_code": "USAGE_ERROR",
                    "message": message,
                }
            )
        super().error(message)


def main(argv: Optional[List[str]] = None) -> int:
    _configure_utf8_streams()
    argv_list = list(sys.argv[1:] if argv is None else argv)
    _JsonAwareArgumentParser.json_requested = "--json" in argv_list
    parser = build_parser()
    args = parser.parse_args(argv_list)
    trace_id = f"ws-{uuid.uuid4().hex[:10]}"
    logger = StructuredLogger("weightsentry.cli", trace_id=trace_id)
    json_mode = bool(getattr(args, "json", False))

    try:
        if args.command == "scan":
            return _cmd_scan(args, logger, trace_id)
        if args.command == "scan-remote":
            return _cmd_scan_remote(args, logger, trace_id)
        if args.command == "pin":
            return _cmd_pin(args, logger, trace_id)
        if args.command == "verify-pin":
            return _cmd_verify_pin(args, logger, trace_id)
        if args.command == "verify-ledger":
            return _cmd_verify_ledger(args, logger, trace_id)
        if args.command == "xray":
            return _cmd_xray(args, logger, trace_id)
        if args.command == "xray-layers":
            return _cmd_xray_layers(args, logger, trace_id)
        if args.command == "xray-lora":
            return _cmd_xray_lora(args, logger, trace_id)
        raise GateError("UNKNOWN_COMMAND", f"Unsupported command: {args.command}")
    except GateError as exc:
        logger.error(
            "main",
            str(exc),
            command=args.command,
            error_code=exc.code,
            details=exc.details,
        )
        if json_mode:
            _emit_json(
                {
                    "ok": False,
                    "trace_id": trace_id,
                    "overall_status": "BLOCKED",
                    "error_code": exc.code,
                    "message": str(exc),
                    "details": exc.details,
                }
            )
        else:
            sys.stderr.write(f"❌ weightsentry BLOCKED [{exc.code}]: {exc}\n")
            sys.stderr.flush()
        return 2
    except Exception as exc:
        logger.error(
            "main",
            f"Unhandled error: {exc}",
            command=args.command,
            error_type=type(exc).__name__,
        )
        if json_mode:
            _emit_json(
                {
                    "ok": False,
                    "trace_id": trace_id,
                    "overall_status": "BLOCKED",
                    "error_code": "INTERNAL_ERROR",
                    "message": str(exc),
                }
            )
        else:
            sys.stderr.write(f"❌ weightsentry ERROR: {exc}\n")
            sys.stderr.flush()
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
