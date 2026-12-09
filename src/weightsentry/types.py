#!/usr/bin/env python3
"""
types.py – Shared frozen types, structured JSON logging, and progress helpers for weightsentry.

Created: 2026-12-04
Last updated: 2026-12-06
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

DEFAULT_TRUSTED_DIR = Path.home() / ".config" / "weightsentry" / "trusted_templates"
DEFAULT_LEDGER_PATH = Path.home() / ".config" / "weightsentry" / "trust_ledger.json"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> Tuple[str, int]:
    data = path.read_bytes()
    return sha256_bytes(data), len(data)


HASH_CHUNK_BYTES = 1024 * 1024


def sha256_file_streamed(path: Path) -> Tuple[str, int]:
    """Stream a full SHA-256 over a file of any size in bounded chunks (constant memory)."""
    digest = hashlib.sha256()
    total = 0
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def json_safe(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Infinity) with strings so output stays RFC 8259 JSON."""
    if isinstance(obj, float):
        if math.isfinite(obj):
            return obj
        if math.isnan(obj):
            return "NaN"
        return "Infinity" if obj > 0 else "-Infinity"
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


def dumps_strict(obj: Any, **kwargs: Any) -> str:
    """Serialize to strictly valid JSON (no NaN/Infinity literals), sanitizing non-finite floats first."""
    return json.dumps(json_safe(obj), allow_nan=False, **kwargs)


class GateError(RuntimeError):
    """Fail-closed exception raised when a security gate invariant is violated."""

    def __init__(self, code: str, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.code = code
        self.details = details or {}


@dataclass(frozen=True)
class AuditFinding:
    severity: str  # INFO | WARN | HIGH | CRITICAL
    code: str
    path: str
    message: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "path": self.path,
            "message": self.message,
            "details": self.details,
        }


@dataclass(frozen=True)
class TrustedTemplateEntry:
    family: str
    filename: str
    sha256: str
    byte_length: int
    source_provenance: str
    allow_tokenizer_config_ct: bool = False
    allow_chat_template_json: bool = True


class StructuredLogger:
    """Emit consistent single-line JSON logs to stderr."""

    def __init__(self, module: str, trace_id: str = "ws-default") -> None:
        self.module = module
        self.trace_id = trace_id

    def emit(self, level: str, function: str, message: str, **extra: Any) -> None:
        record: Dict[str, Any] = {
            "timestamp": utc_now_iso(),
            "trace_id": self.trace_id,
            "level": level,
            "module": self.module,
            "function": function,
            "message": message,
        }
        if extra:
            record.update(extra)
        sys.stderr.write(dumps_strict(record, ensure_ascii=False, default=str) + "\n")
        sys.stderr.flush()

    def info(self, function: str, message: str, **extra: Any) -> None:
        self.emit("INFO", function, message, **extra)

    def warn(self, function: str, message: str, **extra: Any) -> None:
        self.emit("WARN", function, message, **extra)

    def error(self, function: str, message: str, **extra: Any) -> None:
        self.emit("ERROR", function, message, **extra)

    def critical(self, function: str, message: str, **extra: Any) -> None:
        self.emit("CRITICAL", function, message, **extra)


def render_progress(step: int, total: int, label: str, icon: str = "🔎") -> None:
    """Render an ASCII box-drawing progress update to stdout and flush immediately."""
    pct = (step / max(total, 1)) * 100.0
    width = 18
    filled = int(round((pct / 100.0) * width))
    bar = "█" * filled + "░" * (width - filled)
    sys.stdout.write(f"{icon} [{step}/{total}] ({pct:5.1f}%) ╔{bar}╗ {label}\n")
    sys.stdout.flush()
