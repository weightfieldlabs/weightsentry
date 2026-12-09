#!/usr/bin/env python3
"""
ledger.py – L5 Trust Ledger recording & continuous post-intake drift verification.

Maintains an atomic JSON trust ledger of audited local model fingerprints (template hashes and a
streamed full-file SHA-256 of every file in the model directory) and verifies recorded models
against disk using `weightsentry.container.audit_model_container` to detect silent re-uploads or
tampering.

Fingerprint modes:
  - "full" (default): streamed SHA-256 over every byte of every file (constant memory).
  - "edge" (`--fast`): SHA-256 of the first + last 64 KiB per file plus file size. Fast on multi-GB
    weights but BLIND to same-size edits in the middle of a file.
  - "edge_legacy": entries recorded by weightsentry 0.1.0 (edge hashing over a fixed suffix list).
    They are re-checked with the old algorithm and reported as REVIEW so users re-record them.

Created: 2026-12-04
Last updated: 2026-12-06
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

from weightsentry import container as _container
from weightsentry.types import (
    GateError,
    StructuredLogger,
    sha256_bytes,
    sha256_file_streamed,
    utc_now_iso,
)

EDGE_SAMPLE_BYTES = 65536
FINGERPRINT_MODES = ("full", "edge", "edge_legacy")
_SKIPPED_DIRS = frozenset({".git", "__pycache__", ".cache"})
_LEGACY_SKIPPED_DIRS = frozenset({".git", "__pycache__"})
_COMPARE_FIELDS = (
    "file_size",
    "file_sha256",
    "edge_sha256",
    "config_sha256",
    "safetensors_index_sha256",
    "single_safetensors_edge_sha256",
    "file_fingerprints",
)
# 0.1.0 tracked only these files; kept verbatim to re-verify legacy ledger entries
_TRACKED_SUFFIXES = frozenset({".safetensors", ".gguf", ".pt", ".pkl", ".pth", ".py", ".bin"})
_TRACKED_FILENAMES = frozenset({
    "config.json",
    "model.safetensors.index.json",
    "chat_template.jinja",
    "chat_template.json",
    "tokenizer_config.json",
})


def _hash_file_edges(path: Path) -> Dict[str, Any]:
    """Hash first 64 KiB + last 64 KiB of a file for fast drift detection on multi-GB models."""
    st = path.stat()
    with path.open("rb") as fh:
        head = fh.read(EDGE_SAMPLE_BYTES)
        if st.st_size > EDGE_SAMPLE_BYTES:
            fh.seek(max(0, st.st_size - EDGE_SAMPLE_BYTES))
            tail = fh.read(EDGE_SAMPLE_BYTES)
        else:
            tail = b""
    return {
        "file_size": st.st_size,
        "edge_sha256": sha256_bytes(head + tail),
    }


def _hash_file(path: Path, mode: str) -> str:
    if mode == "full":
        digest, size = sha256_file_streamed(path)
        return f"{size}:{digest}"
    einfo = _hash_file_edges(path)
    return f"{einfo['file_size']}:{einfo['edge_sha256']}"


def _hf_blobs_root(resolved: Path) -> Any:
    return _container._hf_cache_blobs_root(resolved)


def fingerprint_target(target: Path, templates: Dict[str, str], *, mode: str = "full") -> Dict[str, Any]:
    """Compute a deterministic fingerprint of a model file/directory and its templates.

    `mode="full"` (default) streams a SHA-256 over every byte of every file. `mode="edge"` only hashes
    the first and last 64 KiB per file (fast, but blind to same-size mid-file edits).
    """
    if mode not in FINGERPRINT_MODES:
        raise ValueError(f"Unknown fingerprint mode {mode!r}; expected one of {FINGERPRINT_MODES}")
    resolved = Path(target).resolve()
    tpl_hashes = {
        str(k): sha256_bytes(str(v).encode("utf-8"))
        for k, v in sorted(templates.items())
    }
    fp: Dict[str, Any] = {"template_sha256": tpl_hashes}
    if mode != "edge_legacy":
        fp["mode"] = mode
    if resolved.is_file():
        if mode == "full":
            digest, size = sha256_file_streamed(resolved)
            fp.update({"file_size": size, "file_sha256": digest})
        else:
            fp.update(_hash_file_edges(resolved))
    elif resolved.is_dir():
        cfg = resolved / "config.json"
        if cfg.is_file() and not cfg.is_symlink():
            fp["config_sha256"] = sha256_bytes(cfg.read_bytes())
        idx = resolved / "model.safetensors.index.json"
        if idx.is_file() and not idx.is_symlink():
            fp["safetensors_index_sha256"] = sha256_bytes(idx.read_bytes())
        if mode == "edge_legacy":
            single_st = resolved / "model.safetensors"
            if single_st.is_file() and not single_st.is_symlink():
                edge_info = _hash_file_edges(single_st)
                fp["single_safetensors_edge_sha256"] = (
                    f"{edge_info['file_size']}:{edge_info['edge_sha256']}"
                )

        blobs_root = _hf_blobs_root(resolved) if mode != "edge_legacy" else None
        file_fps: Dict[str, str] = {}
        for dirpath, dirnames, filenames in os.walk(resolved, followlinks=False):
            root_p = Path(dirpath)
            skipped = _LEGACY_SKIPPED_DIRS if mode == "edge_legacy" else _SKIPPED_DIRS
            dirnames[:] = [
                d for d in sorted(dirnames)
                if d not in skipped and not (root_p / d).is_symlink()
            ]
            for fname in sorted(filenames):
                child = root_p / fname
                if child.is_symlink():
                    # S1: HF hub snapshots link into ../../blobs; follow only those (or in-root) links
                    if mode == "edge_legacy":
                        continue
                    link_target = child.resolve(strict=False)
                    roots = [resolved] + ([blobs_root] if blobs_root is not None else [])
                    if not any(_container._is_within(link_target, r) for r in roots):
                        file_fps[child.relative_to(resolved).as_posix()] = "symlink_escape"
                        continue
                if not child.is_file():
                    continue
                if mode == "edge_legacy" and not (
                    child.suffix.lower() in _TRACKED_SUFFIXES or fname in _TRACKED_FILENAMES
                ):
                    continue
                rel = child.relative_to(resolved).as_posix()
                file_fps[rel] = _hash_file(child, "full" if mode == "full" else "edge")
        fp["file_fingerprints"] = file_fps
    return fp


def load_ledger(ledger_path: Path, *, must_exist: bool = False) -> Dict[str, Any]:
    """Load the L5 trust ledger JSON file.

    Returns an empty v1 schema if the file is absent (used when RECORDING), unless `must_exist=True`
    (used when VERIFYING), in which case a missing ledger fails closed with `LEDGER_NOT_FOUND`.
    """
    path = Path(ledger_path)
    if path.is_symlink():
        raise GateError(
            "LEDGER_SYMLINK_FORBIDDEN",
            f"Refusing to read trust ledger through symlink: {path}",
            {"ledger_path": str(path)},
        )
    if path.exists() and not path.is_file():
        raise GateError(
            "LEDGER_NOT_A_FILE",
            f"Trust ledger path exists and is not a regular file: {path}",
            {"ledger_path": str(path)},
        )
    if not path.exists():
        if must_exist:
            raise GateError(
                "LEDGER_NOT_FOUND",
                f"Trust ledger not found: {path} (refusing to report PASS for a missing ledger)",
                {"ledger_path": str(path)},
            )
        return {"schema_version": 1, "models": {}}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise GateError(
            "LEDGER_INVALID_JSON",
            f"Failed to parse trust ledger JSON in {path}: {exc}",
            {"ledger_path": str(path)},
        ) from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("models"), dict):
        raise GateError(
            "LEDGER_INVALID_SCHEMA",
            f"Invalid trust ledger schema in {path}",
            {"ledger_path": str(path)},
        )
    return raw


def save_ledger_entry(
    ledger_path: Path,
    *,
    model_key: str,
    entry: Dict[str, Any],
) -> None:
    """Atomically save or update a model entry in the trust ledger via `.tmp` + `os.replace`."""
    logger = StructuredLogger("weightsentry.ledger")
    if not isinstance(model_key, str) or not model_key.strip():
        raise ValueError("model_key must be a non-empty string")
    if not isinstance(entry, dict):
        raise ValueError("entry must be a dictionary")

    path = Path(ledger_path)
    if path.is_symlink():
        raise GateError(
            "LEDGER_SYMLINK_FORBIDDEN",
            f"Refusing to write trust ledger through symlink: {path}",
            {"ledger_path": str(path)},
        )

    ledger = load_ledger(path)
    ledger["updated_at"] = utc_now_iso()
    ledger["models"][model_key] = entry

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    tmp_path = path.parent / tmp_name
    payload = json.dumps(ledger, indent=2, ensure_ascii=False) + "\n"
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    logger.info(
        "save_ledger_entry",
        "Saved trust ledger entry",
        ledger_path=str(path),
        model_key=model_key,
    )


def verify_ledger_drift(ledger_path: Path) -> Dict[str, Any]:
    """L5 continuous drift check: verify every recorded model in the trust ledger against disk."""
    t0 = time.perf_counter()
    logger = StructuredLogger("weightsentry.ledger")
    path = Path(ledger_path)
    ledger = load_ledger(path, must_exist=True)
    results: List[Dict[str, Any]] = []
    drift_count = 0
    review_count = 0

    for key, rec in sorted(ledger["models"].items()):
        if not isinstance(rec, dict) or not isinstance(rec.get("target_path"), str):
            drift_count += 1
            results.append(
                {
                    "model_key": key,
                    "status": "DRIFT_DETECTED",
                    "diffs": ["invalid_ledger_record"],
                    "target_path": "",
                }
            )
            continue

        target = Path(rec["target_path"])
        if not target.exists():
            drift_count += 1
            results.append(
                {
                    "model_key": key,
                    "status": "MISSING",
                    "diffs": ["target_missing"],
                    "target_path": str(target),
                }
            )
            continue

        l1 = _container.audit_model_container(target)
        extracted_templates = l1.get("extracted_templates") or {}
        expected_fp = rec.get("fingerprint") or {}
        fp_mode = expected_fp.get("mode", "edge_legacy") if isinstance(expected_fp, dict) else "edge_legacy"
        if fp_mode not in FINGERPRINT_MODES:
            fp_mode = "invalid"
        current_fp = (
            fingerprint_target(target, extracted_templates, mode=fp_mode) if fp_mode != "invalid" else {}
        )

        diffs: List[str] = []
        if current_fp.get("template_sha256") != expected_fp.get("template_sha256"):
            diffs.append("template_sha256_changed")
        for field_name in _COMPARE_FIELDS:
            if expected_fp.get(field_name) != current_fp.get(field_name):
                diffs.append(f"{field_name}_changed")
        l1_status = str(l1.get("status", "BLOCKED")).upper()
        recorded_l1_status = str(rec.get("l1_status", "PASS")).upper()
        if l1_status == "BLOCKED":
            diffs.append("l1_container_blocked")
        elif recorded_l1_status == "PASS" and l1_status != "PASS":
            diffs.append(f"l1_status_regressed:{recorded_l1_status}->{l1_status}")

        if fp_mode == "invalid":
            diffs.append("invalid_fingerprint_mode")
        if diffs:
            drift_count += 1
            results.append(
                {
                    "model_key": key,
                    "status": "DRIFT_DETECTED",
                    "diffs": diffs,
                    "target_path": str(target),
                }
            )
        elif fp_mode == "edge_legacy":
            review_count += 1
            results.append(
                {
                    "model_key": key,
                    "status": "REVIEW",
                    "fingerprint_mode": fp_mode,
                    "reason": "legacy_edge_fingerprint_rerecord_with_full_sha256",
                    "target_path": str(target),
                }
            )
        else:
            item: Dict[str, Any] = {
                "model_key": key,
                "status": "PASS",
                "fingerprint_mode": fp_mode,
                "target_path": str(target),
            }
            if fp_mode == "edge":
                item["note"] = "edge-only fingerprint (--fast): same-size mid-file edits are not detected"
            results.append(item)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if drift_count:
        status = "DRIFT_DETECTED"
    elif not results:
        status = "EMPTY"
    elif review_count:
        status = "REVIEW"
    else:
        status = "PASS"
    logger.info(
        "verify_ledger_drift",
        f"Completed L5 trust ledger drift verification: {status}",
        ledger_path=str(path),
        total_models=len(results),
        drift_count=drift_count,
        elapsed_ms=elapsed_ms,
    )
    return {
        "layer": "L5_TRUST_LEDGER_VERIFY",
        "ledger_path": str(path),
        "total_models": len(results),
        "drift_count": drift_count,
        "review_count": review_count,
        "status": status,
        "results": results,
        "elapsed_ms": elapsed_ms,
    }
