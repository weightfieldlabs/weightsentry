#!/usr/bin/env python3
"""
__init__.py – Public API surface for weightsentry.

Created: 2026-12-04
Last updated: 2026-12-06
"""

from __future__ import annotations

from weightsentry._version import __version__

from weightsentry.container import (
    audit_gguf_file,
    audit_model_container,
    audit_pickle_file,
    audit_safetensors_file,
)
from weightsentry.intake import (
    audit_template_intake,
    compute_template_diff,
    run_static_template_scan,
)
from weightsentry.lazarus import run_lazarus_xray
from weightsentry.ledger import (
    fingerprint_target,
    load_ledger,
    save_ledger_entry,
    verify_ledger_drift,
)
from weightsentry.pinning import (
    load_manifest,
    pin_template_file,
    resolve_hf_cache_snapshot,
    verify_all_pinned,
    verify_model_dir,
    verify_pinned_template_file,
)
from weightsentry.remote import (
    parse_gguf_header_bytes,
    scan_hf_repo_ggufs,
)
from weightsentry.types import (
    DEFAULT_LEDGER_PATH,
    DEFAULT_TRUSTED_DIR,
    AuditFinding,
    GateError,
    StructuredLogger,
    TrustedTemplateEntry,
)

__all__ = [
    "__version__",
    "DEFAULT_LEDGER_PATH",
    "DEFAULT_TRUSTED_DIR",
    "AuditFinding",
    "GateError",
    "StructuredLogger",
    "TrustedTemplateEntry",
    "audit_gguf_file",
    "audit_model_container",
    "audit_pickle_file",
    "audit_safetensors_file",
    "audit_template_intake",
    "compute_template_diff",
    "run_static_template_scan",
    "run_lazarus_xray",
    "fingerprint_target",
    "load_ledger",
    "save_ledger_entry",
    "verify_ledger_drift",
    "load_manifest",
    "pin_template_file",
    "resolve_hf_cache_snapshot",
    "verify_all_pinned",
    "verify_model_dir",
    "verify_pinned_template_file",
    "parse_gguf_header_bytes",
    "scan_hf_repo_ggufs",
]
