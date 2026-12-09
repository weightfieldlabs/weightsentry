#!/usr/bin/env python3
"""
pinning.py – L2 Runtime fail-closed chat-template SHA-256 pinning and manifest verification.

Verifies pinned reference `.jinja` templates and local model directories (`chat_template.jinja`,
`chat_template.json`, `tokenizer_config.json`) against an explicit SHA-256 `manifest.json`
before model loading or inference server startup. Prevents inference-time template poisoning
and shadowed `tokenizer_config.json` / `chat_template.json` overrides.

Created: 2026-12-04
Last updated: 2026-12-06
"""

from __future__ import annotations

import errno
import json
import os
import re
import stat
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from weightsentry.surfaces import loads_json_strict
from weightsentry.types import (
    DEFAULT_TRUSTED_DIR,
    GateError,
    StructuredLogger,
    TrustedTemplateEntry,
    sha256_bytes,
    sha256_file,
    utc_now_iso,
)

FAMILY_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
HF_REPO_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
HF_REV_RE = re.compile(r"^[0-9a-fA-F]{7,64}$")
_MAX_PIN_FILE_BYTES = 4 * 1024 * 1024


def _json_no_duplicates(text: str) -> Any:
    """json.loads that rejects duplicate object keys (v0.2 parser-differential defense)."""
    obj, dups = loads_json_strict(text)
    if dups:
        raise ValueError(f"duplicate JSON key(s) {sorted(set(dups))[:20]} (loaders disagree on which value wins)")
    return obj

def _read_regular_file_nofollow(
    path: Path,
    *,
    max_bytes: int = _MAX_PIN_FILE_BYTES,
    symlink_code: str,
    missing_code: str,
    not_file_code: str,
) -> bytes:
    """Atomically open a regular file with O_NOFOLLOW (anti-symlink TOCTOU) and bounded read."""
    if os.name == "nt" and path.is_symlink():
        raise GateError(
            symlink_code,
            f"Refusing symlinked file: {path}",
            {"path": str(path)},
        )
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(str(path), flags)
    except FileNotFoundError as exc:
        raise GateError(missing_code, f"Required file not found: {path}", {"path": str(path)}) from exc
    except OSError as exc:
        if exc.errno in (errno.ELOOP, getattr(errno, "EMLINK", -1)):
            raise GateError(
                symlink_code,
                f"Refusing symlinked file (O_NOFOLLOW): {path}",
                {"path": str(path)},
            ) from exc
        raise GateError(not_file_code, f"Failed to open regular file {path}: {exc}", {"path": str(path)}) from exc

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise GateError(
                not_file_code,
                f"Path must be a regular file: {path}",
                {"path": str(path)},
            )
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            data = fh.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise GateError(
                    "PIN_FILE_TOO_LARGE",
                    f"File {path} exceeds maximum safe read limit ({max_bytes} bytes)",
                    {"path": str(path), "max_bytes": max_bytes},
                )
            return data
    finally:
        if fd >= 0:
            os.close(fd)


def validate_family_name(family: str) -> str:
    """Validate template family identifier against strict safe-character allowlist."""
    if not isinstance(family, str) or not FAMILY_RE.match(family):
        raise GateError(
            "INVALID_FAMILY_NAME",
            f"Invalid template family name {family!r}; must match {FAMILY_RE.pattern}",
            {"family": str(family)},
        )
    return family


def _atomic_write_bytes(dest_path: Path, data: bytes, *, mode: int = 0o644) -> None:
    """Atomically write bytes to `dest_path` inside its parent directory via rename."""
    parent = dest_path.parent
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=parent,
            prefix=f".{dest_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if os.name == "nt":
            # Windows refuses os.replace() onto a read-only (0o444) target file.
            if dest_path.exists() and not dest_path.is_symlink():
                os.chmod(dest_path, 0o600)
            os.replace(tmp_path, dest_path)
            tmp_path = None
            os.chmod(dest_path, mode)
        else:
            os.chmod(tmp_path, mode)
            os.replace(tmp_path, dest_path)
            tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                os.chmod(tmp_path, 0o600)
                tmp_path.unlink()
            except OSError:
                pass


def load_manifest(trusted_dir: Path) -> Dict[str, TrustedTemplateEntry]:
    """Load and strictly validate `manifest.json` inside `trusted_dir`."""
    logger = StructuredLogger("weightsentry.pinning", trace_id=f"pin-{uuid.uuid4().hex[:8]}")
    trusted_root = Path(trusted_dir).resolve()
    raw_manifest_path = trusted_root / "manifest.json"
    if raw_manifest_path.is_symlink():
        raise GateError(
            "MANIFEST_SYMLINK_REJECTED",
            f"Refusing symlinked manifest.json: {raw_manifest_path}",
            {"manifest_path": str(raw_manifest_path)},
        )
    manifest_path = raw_manifest_path.resolve()
    if manifest_path.parent != trusted_root:
        raise GateError(
            "MANIFEST_PATH_ESCAPE",
            f"manifest.json escapes trusted directory {trusted_root}",
            {"manifest_path": str(manifest_path), "trusted_root": str(trusted_root)},
        )
    if not manifest_path.is_file():
        raise GateError(
            "MANIFEST_MISSING",
            f"Trusted template manifest not found: {manifest_path}",
            {"manifest_path": str(manifest_path)},
        )
    raw_manifest_bytes = _read_regular_file_nofollow(
        raw_manifest_path,
        symlink_code="MANIFEST_SYMLINK_REJECTED",
        missing_code="MANIFEST_MISSING",
        not_file_code="MANIFEST_MISSING",
    )
    try:
        raw = _json_no_duplicates(raw_manifest_bytes.decode("utf-8"))
    except Exception as exc:
        raise GateError(
            "MANIFEST_INVALID_JSON",
            f"Failed to parse manifest.json: {exc}",
            {"manifest_path": str(manifest_path)},
        ) from exc

    if not isinstance(raw, dict) or not isinstance(raw.get("templates"), dict):
        raise GateError(
            "MANIFEST_SCHEMA_ERROR",
            "manifest.json must be a JSON object with a 'templates' dictionary",
            {"manifest_path": str(manifest_path)},
        )

    entries: Dict[str, TrustedTemplateEntry] = {}
    for fam, spec in raw["templates"].items():
        validate_family_name(fam)
        if not isinstance(spec, dict):
            raise GateError(
                "MANIFEST_ENTRY_INVALID",
                f"Entry for {fam!r} must be a JSON object",
                {"family": fam},
            )
        filename = str(spec.get("filename") or "").strip()
        sha_hex = str(spec.get("sha256") or "").strip().lower()
        byte_len = spec.get("byte_length")
        provenance = str(spec.get("source_provenance") or "").strip()
        if (
            not filename
            or "/" in filename
            or "\\" in filename
            or ".." in filename
            or "\x00" in filename
        ):
            raise GateError(
                "MANIFEST_BAD_FILENAME",
                f"Unsafe filename {filename!r} in manifest entry {fam!r}",
                {"family": fam, "filename": filename},
            )
        if not SHA256_RE.match(sha_hex):
            raise GateError(
                "MANIFEST_BAD_SHA256",
                f"Invalid sha256 {sha_hex!r} in manifest entry {fam!r}",
                {"family": fam},
            )
        if not isinstance(byte_len, int) or isinstance(byte_len, bool) or byte_len <= 0:
            raise GateError(
                "MANIFEST_BAD_LENGTH",
                f"Invalid byte_length {byte_len!r} in manifest entry {fam!r}",
                {"family": fam},
            )
        entries[fam] = TrustedTemplateEntry(
            family=fam,
            filename=filename,
            sha256=sha_hex,
            byte_length=byte_len,
            source_provenance=provenance or "unspecified",
            allow_tokenizer_config_ct=bool(spec.get("allow_tokenizer_config_ct", False)),
            allow_chat_template_json=bool(spec.get("allow_chat_template_json", True)),
        )

    logger.info(
        "load_manifest",
        "Loaded trusted template manifest",
        trusted_dir=str(trusted_root),
        template_count=len(entries),
    )
    return entries


def pin_template_file(
    source_jinja: Path,
    family: str,
    trusted_dir: Path,
    *,
    source_provenance: str = "manual",
    read_only: bool = True,
) -> TrustedTemplateEntry:
    """
    Pin a verified `.jinja` chat template into `trusted_dir/<family>.jinja` and atomically
    record its SHA-256 digest and byte length in `trusted_dir/manifest.json`.
    """
    t0 = time.perf_counter()
    logger = StructuredLogger("weightsentry.pinning", trace_id=f"pin-{uuid.uuid4().hex[:8]}")
    validate_family_name(family)

    src_path = Path(source_jinja)
    if not src_path.is_file():
        raise GateError(
            "SOURCE_TEMPLATE_MISSING",
            f"Source template file not found: {src_path}",
            {"source_jinja": str(src_path)},
        )

    raw_bytes = src_path.read_bytes()
    if len(raw_bytes) == 0:
        raise GateError(
            "SOURCE_TEMPLATE_EMPTY",
            f"Refusing to pin empty template file: {src_path}",
            {"source_jinja": str(src_path)},
        )
    try:
        raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise GateError(
            "SOURCE_TEMPLATE_INVALID_UTF8",
            f"Source template is not valid UTF-8 text: {exc}",
            {"source_jinja": str(src_path)},
        ) from exc

    trusted_root = Path(trusted_dir)
    trusted_root.mkdir(parents=True, exist_ok=True)
    trusted_root = trusted_root.resolve()

    filename = f"{family}.jinja"
    dest_path = trusted_root / filename
    if dest_path.is_symlink():
        raise GateError(
            "PIN_DEST_SYMLINK",
            f"Refusing to overwrite symlink destination: {dest_path}",
            {"dest_path": str(dest_path)},
        )
    if dest_path.exists() and not dest_path.is_file():
        raise GateError(
            "PIN_DEST_NOT_FILE",
            f"Destination path exists and is not a regular file: {dest_path}",
            {"dest_path": str(dest_path)},
        )

    sha_hex = sha256_bytes(raw_bytes)
    byte_len = len(raw_bytes)
    provenance = str(source_provenance or "manual").strip() or "manual"

    # Load existing manifest if present so we preserve other pinned families
    manifest_path = trusted_root / "manifest.json"
    existing_entries: Dict[str, TrustedTemplateEntry] = {}
    if manifest_path.exists() or manifest_path.is_symlink():
        existing_entries = load_manifest(trusted_root)

    # Atomically place pinned template file (0o444 if read_only else 0o644)
    _atomic_write_bytes(dest_path, raw_bytes, mode=0o444 if read_only else 0o644)

    new_entry = TrustedTemplateEntry(
        family=family,
        filename=filename,
        sha256=sha_hex,
        byte_length=byte_len,
        source_provenance=provenance,
        allow_tokenizer_config_ct=False,
        allow_chat_template_json=True,
    )
    existing_entries[family] = new_entry

    manifest_doc: Dict[str, Any] = {
        "schema_version": 1,
        "updated_at": utc_now_iso(),
        "templates": {
            fam: {
                "filename": ent.filename,
                "sha256": ent.sha256,
                "byte_length": ent.byte_length,
                "source_provenance": ent.source_provenance,
                "allow_tokenizer_config_ct": ent.allow_tokenizer_config_ct,
                "allow_chat_template_json": ent.allow_chat_template_json,
            }
            for fam, ent in sorted(existing_entries.items())
        },
    }
    manifest_bytes = (json.dumps(manifest_doc, indent=2, sort_keys=False) + "\n").encode("utf-8")
    _atomic_write_bytes(manifest_path, manifest_bytes, mode=0o644)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    logger.info(
        "pin_template_file",
        "Pinned chat template and updated manifest",
        family=family,
        dest_path=str(dest_path),
        sha256=sha_hex[:16],
        byte_length=byte_len,
        read_only=read_only,
        elapsed_ms=elapsed_ms,
    )
    return new_entry


def verify_pinned_template_file(
    trusted_dir: Path,
    family: str,
    entries: Optional[Dict[str, TrustedTemplateEntry]] = None,
) -> Tuple[Path, TrustedTemplateEntry]:
    """
    Verify the pinned reference `.jinja` file inside `trusted_dir` against `manifest.json`.
    Enforces strict path-containment, rejects symlinks/escapes, and checks SHA-256 + byte length.
    """
    validate_family_name(family)
    manifest = entries if entries is not None else load_manifest(trusted_dir)
    if family not in manifest:
        raise GateError(
            "UNKNOWN_FAMILY",
            f"Template family {family!r} is not registered in manifest.json",
            {"family": family, "available": sorted(manifest.keys())},
        )
    entry = manifest[family]
    if (
        not entry.filename
        or "/" in entry.filename
        or "\\" in entry.filename
        or ".." in entry.filename
        or "\x00" in entry.filename
    ):
        raise GateError(
            "MANIFEST_BAD_FILENAME",
            f"Unsafe filename {entry.filename!r} in entry {family!r}",
            {"family": family, "filename": entry.filename},
        )

    trusted_root = Path(trusted_dir).resolve()
    raw_ref_path = trusted_root / entry.filename
    ref_path = raw_ref_path.resolve()

    # Path-containment guard (blocks symlink escape out of trusted_dir)
    if ref_path.parent != trusted_root:
        raise GateError(
            "PIN_PATH_ESCAPE",
            f"Pinned template {entry.filename!r} escapes trusted directory {trusted_root}",
            {"resolved": str(ref_path), "trusted_root": str(trusted_root)},
        )
    # Also reject symlinks pointing inside trusted_dir (fail-closed regular files only)
    if raw_ref_path.is_symlink():
        raise GateError(
            "PIN_SYMLINK_REJECTED",
            f"Pinned template {raw_ref_path} must be a regular file, not a symlink",
            {"path": str(raw_ref_path), "resolved": str(ref_path)},
        )
    if not ref_path.is_file():
        raise GateError(
            "PIN_FILE_MISSING",
            f"Pinned template file missing: {ref_path}",
            {"path": str(ref_path)},
        )

    pinned_bytes = _read_regular_file_nofollow(
        raw_ref_path,
        symlink_code="PIN_SYMLINK_REJECTED",
        missing_code="PIN_FILE_MISSING",
        not_file_code="PIN_FILE_MISSING",
    )
    actual_sha = sha256_bytes(pinned_bytes)
    actual_len = len(pinned_bytes)
    if actual_sha != entry.sha256 or actual_len != entry.byte_length:
        raise GateError(
            "PIN_FILE_TAMPERED",
            (
                f"Pinned reference template {ref_path} failed SHA-256 check "
                f"(expected {entry.sha256[:16]} len={entry.byte_length}, "
                f"got {actual_sha[:16]} len={actual_len})"
            ),
            {
                "path": str(ref_path),
                "expected_sha256": entry.sha256,
                "actual_sha256": actual_sha,
                "expected_len": entry.byte_length,
                "actual_len": actual_len,
            },
        )
    return ref_path, entry


def resolve_hf_cache_snapshot(hf_repo_id: str, hf_hub_cache: Optional[Path] = None) -> Path:
    """Resolve an `org/repo` Hugging Face model ID to its local cached snapshot directory."""
    if not isinstance(hf_repo_id, str):
        raise GateError(
            "INVALID_HF_REPO_ID",
            f"Invalid Hugging Face repo id {hf_repo_id!r}",
            {"hf_repo_id": str(hf_repo_id)},
        )
    repo_clean = hf_repo_id.strip()
    parts = repo_clean.split("/")
    if (
        len(parts) != 2
        or any(
            not HF_REPO_SEGMENT_RE.match(seg) or seg in (".", "..") or ".." in seg
            for seg in parts
        )
    ):
        raise GateError(
            "INVALID_HF_REPO_ID",
            f"Invalid Hugging Face repo id {hf_repo_id!r}",
            {"hf_repo_id": hf_repo_id},
        )

    hub_root = (
        Path(hf_hub_cache)
        if hf_hub_cache is not None
        else Path(
            os.environ.get("HF_HUB_CACHE", str(Path.home() / ".cache" / "huggingface" / "hub"))
        )
    )
    repo_dir = hub_root / f"models--{parts[0]}--{parts[1]}"
    snaps_root = (repo_dir / "snapshots").resolve()
    refs_main = repo_dir / "refs" / "main"

    if refs_main.is_file():
        rev = refs_main.read_text(encoding="utf-8").strip()
        if not HF_REV_RE.match(rev):
            raise GateError(
                "INVALID_HF_REF",
                f"Unexpected revision string in {refs_main}: {rev!r}",
                {"refs_main": str(refs_main)},
            )
        raw_snap = repo_dir / "snapshots" / rev
        if raw_snap.is_symlink():
            raise GateError(
                "HF_SNAPSHOT_PATH_ESCAPE",
                f"Refusing symlinked HF snapshot directory: {raw_snap}",
                {"snapshot": str(raw_snap)},
            )
        snap = raw_snap.resolve()
        if snap.parent != snaps_root:
            raise GateError(
                "HF_SNAPSHOT_PATH_ESCAPE",
                f"HF snapshot path escapes snapshots directory: {snap}",
                {"snapshot": str(snap)},
            )
        if snap.is_dir():
            return snap
        raise GateError(
            "HF_SNAPSHOT_MISSING",
            f"HF ref {rev} points to missing snapshot directory: {snap}",
            {"snapshot": str(snap)},
        )

    snaps_dir = repo_dir / "snapshots"
    if snaps_dir.is_symlink():
        raise GateError(
            "HF_SNAPSHOT_PATH_ESCAPE",
            f"Refusing symlinked HF snapshots root: {snaps_dir}",
            {"snapshots_dir": str(snaps_dir)},
        )
    if snaps_dir.is_dir():
        snaps = sorted([p for p in snaps_dir.iterdir() if p.is_symlink() or p.is_dir()])
        if len(snaps) == 1:
            cand = snaps[0]
            if cand.is_symlink():
                raise GateError(
                    "HF_SNAPSHOT_PATH_ESCAPE",
                    f"Refusing symlinked HF snapshot directory: {cand}",
                    {"snapshot": str(cand)},
                )
            resolved_snap = cand.resolve()
            if resolved_snap.parent != snaps_root:
                raise GateError(
                    "HF_SNAPSHOT_PATH_ESCAPE",
                    f"HF snapshot path escapes snapshots directory: {resolved_snap}",
                    {"snapshot": str(resolved_snap)},
                )
            if resolved_snap.is_dir():
                return resolved_snap
        if len(snaps) > 1:
            raise GateError(
                "HF_AMBIGUOUS_SNAPSHOTS",
                f"Multiple HF snapshots found without refs/main in {snaps_dir}",
                {"snapshots": [str(s) for s in snaps]},
            )

    raise GateError(
        "HF_CACHE_NOT_FOUND",
        f"Local HF cache snapshot not found for {repo_clean} under {hub_root}",
        {"repo_dir": str(repo_dir)},
    )


_PIN_SURFACE_NAMES = frozenset({
    "chat_template.jinja",
    "chat_template.json",
    "tokenizer_config.json",
    "processor_config.json",
    "additional_chat_templates",
})


def verify_model_dir(
    model_dir: Path,
    family: str,
    trusted_dir: Path,
    *,
    require_jinja: bool = True,
) -> Dict[str, Any]:
    """
    Fail-closed verification of ALL three chat-template surfaces inside a local model directory:
    1. `chat_template.jinja` (if present or required) matches pinned SHA-256 and byte length.
    2. `chat_template.json` (if present) contains ONLY `{"chat_template": "<string>"}` matching
       the pinned SHA-256 and byte length.
    3. `tokenizer_config.json` (if present) either has NO `chat_template` key (standard for
       standalone `.jinja` models) OR, when present, MUST be a matching single string and never
       a shadowed mismatch or a list/dict of named duplicate templates.
    4. `processor_config.json` (if present) follows the same rule as `tokenizer_config.json`.
    5. `additional_chat_templates/` (transformers `CHAT_TEMPLATE_DIR`): any file in it is an extra,
       unpinned template surface and is rejected fail-closed (a manifest entry pins ONE template).
    """
    t0 = time.perf_counter()
    logger = StructuredLogger("weightsentry.pinning", trace_id=f"pin-{uuid.uuid4().hex[:8]}")

    ref_path, entry = verify_pinned_template_file(trusted_dir, family)
    mdir = Path(model_dir).resolve()
    if not mdir.is_dir():
        raise GateError(
            "MODEL_DIR_MISSING",
            f"Model directory not found: {mdir}",
            {"model_dir": str(mdir)},
        )

    # H2: on macOS/Windows `mdir / "tokenizer_config.json"` also opens `Tokenizer_Config.json`, on Linux it
    # does not. A pinned directory must use the exact loader names so every platform verifies the same files.
    variants = sorted(
        p.name for p in mdir.iterdir() if p.name.lower() in _PIN_SURFACE_NAMES and p.name not in _PIN_SURFACE_NAMES
    )
    if variants:
        raise GateError(
            "SURFACE_NAME_CASE_VARIANT",
            f"BLOCKED: {mdir} contains case variant(s) of chat-template surface names: {variants[:10]}",
            {"model_dir": str(mdir), "names": variants[:50]},
        )

    checked: Dict[str, Any] = {
        "family": family,
        "model_dir": str(mdir),
        "pinned_template": str(ref_path),
        "expected_sha256": entry.sha256,
        "surfaces_verified": [],
    }

    # Surface 1: chat_template.jinja
    jinja_path = mdir / "chat_template.jinja"
    if jinja_path.exists() or jinja_path.is_symlink():
        if not jinja_path.is_file():
            raise GateError(
                "JINJA_NOT_FILE",
                f"chat_template.jinja is not a regular file: {jinja_path}",
                {"path": str(jinja_path)},
            )
        actual_sha, actual_len = sha256_file(jinja_path)
        if actual_sha != entry.sha256 or actual_len != entry.byte_length:
            raise GateError(
                "TEMPLATE_SHA_MISMATCH",
                (
                    f"BLOCKED: {jinja_path} SHA-256 mismatch against pinned {family!r} "
                    f"(expected {entry.sha256[:16]} len={entry.byte_length}, "
                    f"got {actual_sha[:16]} len={actual_len})"
                ),
                {
                    "surface": "chat_template.jinja",
                    "path": str(jinja_path),
                    "expected_sha256": entry.sha256,
                    "actual_sha256": actual_sha,
                    "expected_len": entry.byte_length,
                    "actual_len": actual_len,
                },
            )
        checked["surfaces_verified"].append("chat_template.jinja")
    elif require_jinja:
        raise GateError(
            "JINJA_MISSING",
            f"Required chat_template.jinja missing in {mdir}",
            {"model_dir": str(mdir)},
        )

    # Surface 2: chat_template.json (shadow surface used by transformers / multimodal loaders)
    json_path = mdir / "chat_template.json"
    if json_path.exists() or json_path.is_symlink():
        if not entry.allow_chat_template_json:
            raise GateError(
                "UNEXPECTED_CHAT_TEMPLATE_JSON",
                f"BLOCKED: unexpected chat_template.json found in {mdir}",
                {"path": str(json_path)},
            )
        if not json_path.is_file():
            raise GateError(
                "CHAT_TEMPLATE_JSON_NOT_FILE",
                f"BLOCKED: chat_template.json is not a regular file: {json_path}",
                {"path": str(json_path)},
            )
        try:
            ct_obj = _json_no_duplicates(json_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise GateError(
                "CHAT_TEMPLATE_JSON_INVALID",
                f"BLOCKED: invalid JSON in {json_path}: {exc}",
                {"path": str(json_path)},
            ) from exc
        if not isinstance(ct_obj, dict) or set(ct_obj.keys()) != {"chat_template"}:
            found_keys = sorted(ct_obj.keys()) if isinstance(ct_obj, dict) else type(ct_obj).__name__
            raise GateError(
                "CHAT_TEMPLATE_JSON_UNEXPECTED_KEYS",
                f"BLOCKED: unexpected keys in {json_path}: {found_keys}",
                {"path": str(json_path)},
            )
        ct_val = ct_obj.get("chat_template")
        if not isinstance(ct_val, str):
            raise GateError(
                "CHAT_TEMPLATE_JSON_NOT_STR",
                f"BLOCKED: chat_template in {json_path} must be a single string, got {type(ct_val).__name__}",
                {"path": str(json_path)},
            )
        ct_bytes = ct_val.encode("utf-8")
        actual_sha = sha256_bytes(ct_bytes)
        if actual_sha != entry.sha256 or len(ct_bytes) != entry.byte_length:
            raise GateError(
                "CHAT_TEMPLATE_JSON_MISMATCH",
                (
                    f"BLOCKED: shadowed chat_template.json in {mdir} does not match pinned {family!r} "
                    f"(expected {entry.sha256[:16]}, got {actual_sha[:16]})"
                ),
                {
                    "surface": "chat_template.json",
                    "path": str(json_path),
                    "expected_sha256": entry.sha256,
                    "actual_sha256": actual_sha,
                },
            )
        checked["surfaces_verified"].append("chat_template.json")

    # Surface 3: tokenizer_config.json (can shadow chat_template.jinja or carry named list!)
    tok_path = mdir / "tokenizer_config.json"
    if tok_path.exists() or tok_path.is_symlink():
        if not tok_path.is_file():
            raise GateError(
                "TOKENIZER_CONFIG_NOT_FILE",
                f"BLOCKED: tokenizer_config.json is not a regular file: {tok_path}",
                {"path": str(tok_path)},
            )
        try:
            tok_obj = _json_no_duplicates(tok_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise GateError(
                "TOKENIZER_CONFIG_INVALID",
                f"BLOCKED: invalid JSON in {tok_path}: {exc}",
                {"path": str(tok_path)},
            ) from exc
        if not isinstance(tok_obj, dict):
            raise GateError(
                "TOKENIZER_CONFIG_NOT_OBJECT",
                f"BLOCKED: {tok_path} root must be a JSON object",
                {"path": str(tok_path)},
            )
        if "chat_template" in tok_obj and tok_obj["chat_template"] is not None:
            tok_ct = tok_obj["chat_template"]
            if not isinstance(tok_ct, str):
                raise GateError(
                    "TOKENIZER_CONFIG_SHADOW_COMPLEX",
                    (
                        f"BLOCKED: tokenizer_config.json in {mdir} contains non-string "
                        f"chat_template ({type(tok_ct).__name__}, e.g. named/duplicate list)"
                    ),
                    {"surface": "tokenizer_config.json", "path": str(tok_path)},
                )
            tok_bytes = tok_ct.encode("utf-8")
            tok_sha = sha256_bytes(tok_bytes)
            if tok_sha != entry.sha256 or len(tok_bytes) != entry.byte_length:
                raise GateError(
                    "TOKENIZER_CONFIG_SHADOW_MISMATCH",
                    (
                        f"BLOCKED: tokenizer_config.json in {mdir} embeds a mismatched "
                        f"chat_template (expected {entry.sha256[:16]}, got {tok_sha[:16]})"
                    ),
                    {
                        "surface": "tokenizer_config.json",
                        "path": str(tok_path),
                        "expected_sha256": entry.sha256,
                        "actual_sha256": tok_sha,
                    },
                )
            if not entry.allow_tokenizer_config_ct and jinja_path.exists():
                raise GateError(
                    "TOKENIZER_CONFIG_UNEXPECTED_SHADOW",
                    (
                        f"BLOCKED: tokenizer_config.json in {mdir} defines chat_template "
                        f"when manifest forbids duplicate shadowing"
                    ),
                    {"surface": "tokenizer_config.json", "path": str(tok_path)},
                )
            checked["surfaces_verified"].append("tokenizer_config.json[chat_template]")
        else:
            checked["surfaces_verified"].append("tokenizer_config.json[clean:no_shadow]")

    # Surface 4: processor_config.json (multimodal processors may carry their own chat_template)
    proc_path = mdir / "processor_config.json"
    if proc_path.exists() or proc_path.is_symlink():
        if not proc_path.is_file():
            raise GateError(
                "PROCESSOR_CONFIG_NOT_FILE",
                f"BLOCKED: processor_config.json is not a regular file: {proc_path}",
                {"path": str(proc_path)},
            )
        try:
            proc_obj = _json_no_duplicates(proc_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise GateError(
                "PROCESSOR_CONFIG_INVALID",
                f"BLOCKED: invalid JSON in {proc_path}: {exc}",
                {"path": str(proc_path)},
            ) from exc
        if isinstance(proc_obj, dict) and proc_obj.get("chat_template") is not None:
            proc_ct = proc_obj["chat_template"]
            proc_bytes = proc_ct.encode("utf-8") if isinstance(proc_ct, str) else None
            proc_sha = sha256_bytes(proc_bytes) if proc_bytes is not None else None
            if proc_bytes is None or proc_sha != entry.sha256 or len(proc_bytes) != entry.byte_length:
                raise GateError(
                    "PROCESSOR_CONFIG_SHADOW_MISMATCH",
                    (
                        f"BLOCKED: processor_config.json in {mdir} embeds a chat_template that does not "
                        f"match pinned {family!r}"
                    ),
                    {
                        "surface": "processor_config.json",
                        "path": str(proc_path),
                        "expected_sha256": entry.sha256,
                        "actual_sha256": proc_sha,
                    },
                )
            checked["surfaces_verified"].append("processor_config.json[chat_template]")

    # Surface 5: additional_chat_templates/ (loaded by transformers next to chat_template.jinja)
    extra_dir = mdir / "additional_chat_templates"
    if extra_dir.exists() or extra_dir.is_symlink():
        extra_files = (
            sorted(p.relative_to(mdir).as_posix() for p in extra_dir.rglob("*") if p.is_file() or p.is_symlink())
            if extra_dir.is_dir() and not extra_dir.is_symlink()
            else ["additional_chat_templates"]
        )
        if extra_files:
            raise GateError(
                "ADDITIONAL_CHAT_TEMPLATES_UNPINNED",
                (
                    f"BLOCKED: {mdir} ships {len(extra_files)} additional chat template file(s) that are not "
                    f"covered by the pinned {family!r} template: {extra_files[:10]}"
                ),
                {"surface": "additional_chat_templates", "files": extra_files},
            )

    if not checked["surfaces_verified"]:
        raise GateError(
            "NO_TEMPLATE_SURFACES_FOUND",
            f"No verifiable chat template surfaces found in {mdir}",
            {"model_dir": str(mdir)},
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    logger.info(
        "verify_model_dir",
        "Model directory chat-template surfaces verified",
        family=family,
        model_dir=str(mdir),
        surfaces=checked["surfaces_verified"],
        elapsed_ms=elapsed_ms,
    )
    return checked


def verify_all_pinned(trusted_dir: Path) -> List[Dict[str, Any]]:
    """Verify every pinned template file listed in `trusted_dir/manifest.json`."""
    t0 = time.perf_counter()
    logger = StructuredLogger("weightsentry.pinning", trace_id=f"pin-{uuid.uuid4().hex[:8]}")
    manifest = load_manifest(trusted_dir)
    results: List[Dict[str, Any]] = []
    for fam in sorted(manifest.keys()):
        ref_path, entry = verify_pinned_template_file(trusted_dir, fam, manifest)
        results.append(
            {
                "family": fam,
                "path": str(ref_path),
                "sha256": entry.sha256,
                "byte_length": entry.byte_length,
                "source_provenance": entry.source_provenance,
                "status": "PASS",
            }
        )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    logger.info(
        "verify_all_pinned",
        "Verified all pinned templates",
        trusted_dir=str(Path(trusted_dir).resolve()),
        count=len(results),
        elapsed_ms=elapsed_ms,
    )
    return results


__all__ = [
    "DEFAULT_TRUSTED_DIR",
    "FAMILY_RE",
    "SHA256_RE",
    "load_manifest",
    "pin_template_file",
    "resolve_hf_cache_snapshot",
    "validate_family_name",
    "verify_all_pinned",
    "verify_model_dir",
    "verify_pinned_template_file",
]
