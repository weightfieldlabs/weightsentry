#!/usr/bin/env python3
"""
remote.py – L0 Remote Hugging Face HTTP-Range pre-download scanner.

Inspects ALL `.gguf` files in a Hugging Face repository before downloading multi-GB weights:
- Strict `repo_id` / `revision` validation and SSRF allowlist (`https://huggingface.co`, `https://hf.co`).
- Enumerates every `.gguf` file via `/api/models/{repo_id}/tree/{revision}?recursive=true`, following
  the Hub's `Link: <...>; rel="next"` pagination (same-origin only, bounded page count), so files
  beyond the first page are never silently skipped. Zero matching `.gguf` files is a HIGH finding.
- Fetches bounded prefix (`Range: bytes=0-{max_header_bytes-1}`) and bounded suffix
  (`Range: bytes=-{tail_probe_bytes}`) per `.gguf` using Python stdlib `urllib.request`.
- Parses GGUF v2/v3 headers from memory, extracts all `tokenizer.chat_template*` keys, checks
  alignment inflation and BPE `UNUSED` merge conflicts, scans suffixes for ZIP EOCD / executable
  magic signatures, and flags cross-file template mismatches (`REPO_TEMPLATE_MISMATCH`).
- Computes the exact aligned EOF from the tensor table inside the fetched header and compares it
  with the file size from the tree API / `Content-Range`: any appended overlay is detected even
  without a known magic signature (e.g. raw Deflate streams).

Created: 2026-12-04
Last updated: 2026-12-06
"""

from __future__ import annotations

import fnmatch
import http.client
import io
import ipaddress
import json
import re
import socket
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

from weightsentry.container import (
    GGUF_MAGIC,
    GGUF_MAX_KV_COUNT,
    GGUF_MAX_SAFE_ALIGNMENT,
    GGUF_MAX_TENSOR_COUNT,
    GGUF_MAX_TENSOR_DIMS,
    GGUF_SUPPORTED_VERSIONS,
    _check_alignment_padding_stream,
    _detect_bpe_unused_merge_conflicts,
    _detect_template_mismatches,
    _emit_named_template_findings,
    _format_templates_summary,
    _gguf_duplicate_kv_finding,
    _read_exact,
    _read_gguf_string,
    _scan_bytes_for_signatures,
    _scan_tail_buffer_for_magic,
    _shannon_entropy,
    _skip_or_read_gguf_value,
    check_gguf_tensor_layout,
    compute_gguf_expected_eof,
)
from weightsentry._version import __version__
from weightsentry.types import AuditFinding, GateError, StructuredLogger, sha256_bytes

_LOG = StructuredLogger("weightsentry.remote")

_REPO_ID_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_REVISION_RE = re.compile(r"^[A-Za-z0-9._/-]{1,128}$")
_ALLOWED_HF_HOSTS = frozenset({"huggingface.co", "hf.co"})
_MAX_TREE_JSON_BYTES = 50 * 1024 * 1024
_MAX_HEADER_LIMIT_BYTES = 512 * 1024 * 1024
_MAX_TAIL_LIMIT_BYTES = 16 * 1024 * 1024
_MAX_TREE_PAGES = 200
_MAX_TREE_ENTRIES = 1_000_000
_MAX_MODEL_CARD_JSON_BYTES = 2 * 1024 * 1024
_BASE_MODEL_TAG_PREFIX = "base_model:"
_LINK_NEXT_RE = re.compile(r'<([^>]+)>\s*;\s*rel\s*=\s*"?next"?', re.IGNORECASE)
_USER_AGENT = f"weightsentry/{__version__}"


def _validate_repo_id(repo_id: str) -> str:
    if not isinstance(repo_id, str) or not _REPO_ID_RE.fullmatch(repo_id):
        raise GateError(
            "INVALID_REPO_ID",
            f"Invalid Hugging Face repo_id {repo_id!r}: expected 'owner/name' with [A-Za-z0-9._-]",
            {"repo_id": repo_id},
        )
    owner, name = repo_id.split("/", 1)
    if owner in (".", "..") or name in (".", "..") or ".." in owner or ".." in name:
        raise GateError(
            "INVALID_REPO_ID",
            f"Path traversal sequence rejected in repo_id {repo_id!r}",
            {"repo_id": repo_id},
        )
    return repo_id


def _validate_revision(revision: str) -> str:
    if (
        not isinstance(revision, str)
        or not _REVISION_RE.fullmatch(revision)
        or ".." in revision
        or revision.startswith("/")
        or revision.endswith("/")
        or "//" in revision
    ):
        raise GateError(
            "INVALID_REVISION",
            f"Invalid revision {revision!r}: must match [A-Za-z0-9._/-]{{1,128}} without '..' traversal",
            {"revision": revision},
        )
    return revision


def _validate_api_base(api_base: str, *, allow_custom_host: bool) -> str:
    if not isinstance(api_base, str) or not api_base.strip():
        raise GateError("SSRF_BLOCKED", "Empty api_base is not allowed")

    parsed = urllib.parse.urlparse(api_base.strip())
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()

    # Unconditionally block unsafe schemes regardless of allow_custom_host
    if scheme not in ("https", "http"):
        raise GateError(
            "SSRF_BLOCKED",
            f"Unsafe URL scheme {scheme!r} rejected (only https/http permitted)",
            {"api_base": api_base, "scheme": scheme},
        )

    if not host:
        raise GateError("SSRF_BLOCKED", f"Missing hostname in api_base {api_base!r}", {"api_base": api_base})

    if parsed.username is not None or parsed.password is not None:
        raise GateError("SSRF_BLOCKED", "Credentials in api_base URL are not permitted", {"api_base": api_base})

    if not allow_custom_host:
        if scheme != "https":
            raise GateError(
                "SSRF_BLOCKED",
                f"Plaintext scheme {scheme!r} rejected unless allow_custom_host=True",
                {"api_base": api_base, "scheme": scheme},
            )
        if host not in _ALLOWED_HF_HOSTS:
            raise GateError(
                "SSRF_BLOCKED",
                f"Host {host!r} is not in allowed Hugging Face host allowlist {sorted(_ALLOWED_HF_HOSTS)}",
                {"host": host, "allowed_hosts": sorted(_ALLOWED_HF_HOSTS)},
            )

    return api_base.strip().rstrip("/")


def _ip_obj_is_non_public(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if an IP address is non-public (including IPv4-mapped IPv6, CGNAT, unspecified)."""
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return _ip_obj_is_non_public(ip.ipv4_mapped)
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    )


def _is_private_or_loopback_ip(host: str) -> bool:
    clean = host.strip("[]").split("%", 1)[0]
    try:
        ip = ipaddress.ip_address(clean)
    except ValueError:
        return False
    return _ip_obj_is_non_public(ip)


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler enforcing scheme safety, DNS/IP anti-SSRF checks, and origin token stripping."""

    def __init__(self, *, allow_custom_host: bool) -> None:
        super().__init__()
        self.allow_custom_host = allow_custom_host

    def _validate_redirect_target(self, newurl: str) -> Tuple[str, str, int]:
        parsed_new = urllib.parse.urlparse(newurl)
        scheme = (parsed_new.scheme or "").lower()
        raw_host = (parsed_new.hostname or "").strip().lower()
        host = raw_host.rstrip(".")

        if scheme not in ("https", "http"):
            raise GateError(
                "SSRF_BLOCKED",
                f"Redirect to unsafe scheme {scheme!r} blocked",
                {"redirect_url": newurl},
            )
        if parsed_new.username is not None or parsed_new.password is not None:
            raise GateError(
                "SSRF_BLOCKED",
                "Redirect URL with embedded credentials blocked",
                {"redirect_host": host},
            )
        if not host:
            raise GateError(
                "SSRF_BLOCKED",
                "Redirect URL missing hostname blocked",
                {"redirect_url": newurl},
            )

        port = parsed_new.port or (443 if scheme == "https" else 80)

        if not self.allow_custom_host:
            if scheme != "https":
                raise GateError(
                    "SSRF_BLOCKED",
                    f"Redirect to non-HTTPS URL blocked (scheme={scheme!r})",
                    {"redirect_url": newurl},
                )
            if (
                host in ("localhost", "localhost.localdomain")
                or host.endswith(".localhost")
                or host.endswith(".local")
                or host.endswith(".internal")
            ):
                raise GateError(
                    "SSRF_BLOCKED",
                    f"Redirect to private/local hostname {host!r} blocked",
                    {"redirect_host": host},
                )

            clean_ip_str = host.strip("[]").split("%", 1)[0]
            try:
                ip_lit = ipaddress.ip_address(clean_ip_str)
            except ValueError:
                ip_lit = None

            if ip_lit is not None:
                if _ip_obj_is_non_public(ip_lit):
                    raise GateError(
                        "SSRF_BLOCKED",
                        f"Redirect to non-public IP {ip_lit} blocked",
                        {"redirect_host": host},
                    )
            else:
                try:
                    addr_infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
                except OSError as exc:
                    raise GateError(
                        "SSRF_BLOCKED",
                        f"Failed to resolve redirect host {host!r} for SSRF validation: {exc}",
                        {"redirect_host": host},
                    ) from exc
                if not addr_infos:
                    raise GateError(
                        "SSRF_BLOCKED",
                        f"DNS returned no addresses for redirect host {host!r}",
                        {"redirect_host": host},
                    )
                for info in addr_infos:
                    resolved_ip_str = str(info[4][0]).split("%", 1)[0]
                    resolved_ip = ipaddress.ip_address(resolved_ip_str)
                    if _ip_obj_is_non_public(resolved_ip):
                        raise GateError(
                            "SSRF_BLOCKED",
                            f"Redirect host {host!r} resolved to non-public IP {resolved_ip}",
                            {"redirect_host": host, "resolved_ip": str(resolved_ip)},
                        )

        return scheme, host, port

    def http_error_302(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
    ) -> Any:
        location = headers.get("location") or headers.get("uri")
        if location:
            resolved = urllib.parse.urljoin(req.full_url, location)
            self._validate_redirect_target(resolved)
        return super().http_error_302(req, fp, code, msg, headers)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> Optional[urllib.request.Request]:
        new_scheme, new_host, new_port = self._validate_redirect_target(newurl)
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None

        # Strip Authorization header on ANY origin change (scheme, hostname, or port)
        orig_parsed = urllib.parse.urlparse(req.full_url)
        orig_scheme = (orig_parsed.scheme or "").lower()
        orig_host = (orig_parsed.hostname or "").strip().lower().rstrip(".")
        orig_port = orig_parsed.port or (443 if orig_scheme == "https" else 80)
        if (orig_scheme, orig_host, orig_port) != (new_scheme, new_host, new_port):
            new_req.remove_header("Authorization")
        return new_req


def _build_opener(*, allow_custom_host: bool) -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(_SafeRedirectHandler(allow_custom_host=allow_custom_host))


def _validate_remote_file_path(file_path: str) -> str:
    if not file_path or file_path.startswith("/") or "\\" in file_path:
        raise GateError("INVALID_REMOTE_PATH", f"Unsafe remote file path: {file_path!r}")
    parts = file_path.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise GateError("INVALID_REMOTE_PATH", f"Path traversal rejected in remote file path: {file_path!r}")
    return file_path


def _origin(url: str) -> Tuple[str, str, int]:
    parsed = urllib.parse.urlparse(url)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower().rstrip(".")
    return scheme, host, parsed.port or (443 if scheme == "https" else 80)


def _next_page_url(link_header: str, current_url: str, base_url: str) -> Optional[str]:
    """Return the `rel="next"` URL from an RFC 8288 Link header, enforcing same origin as `base_url` (M3)."""
    if not link_header:
        return None
    match = _LINK_NEXT_RE.search(link_header)
    if not match:
        return None
    nxt = urllib.parse.urljoin(current_url, match.group(1).strip())
    if _origin(nxt) != _origin(base_url):
        raise GateError(
            "SSRF_BLOCKED",
            f"Tree pagination link points to a different origin: {nxt!r}",
            {"next_url": nxt, "api_base": base_url},
        )
    return nxt


def _http_get_bounded(
    opener: urllib.request.OpenerDirector,
    url: str,
    *,
    max_bytes: int,
    timeout_s: float,
    headers: Dict[str, str],
) -> Tuple[int, bytes, Dict[str, str]]:
    req = urllib.request.Request(url, headers=headers, method="GET")
    with opener.open(req, timeout=timeout_s) as resp:
        status = getattr(resp, "status", 200)
        resp_headers = {k.lower(): v for k, v in resp.headers.items()}
        data = resp.read(max_bytes)
        return int(status), data, resp_headers


def _extract_base_model_candidates(payload: Dict[str, Any], repo_id: str) -> List[str]:
    """
    Extract validated, non-self Hugging Face repo_id candidates from untrusted model card metadata.
    All text in `cardData` and `tags` is treated strictly as untrusted data.
    """
    raw_cands: List[str] = []
    card_data = payload.get("cardData")
    if isinstance(card_data, dict):
        bm = card_data.get("base_model")
        if isinstance(bm, str):
            raw_cands.append(bm.strip())
        elif isinstance(bm, list):
            for item in bm[:8]:
                if isinstance(item, str):
                    raw_cands.append(item.strip())

    tags = payload.get("tags")
    if isinstance(tags, list):
        for tag in tags[:128]:
            if not isinstance(tag, str) or not tag.startswith(_BASE_MODEL_TAG_PREFIX):
                continue
            rest = tag[len(_BASE_MODEL_TAG_PREFIX):].strip()
            if ":" in rest:
                rest = rest.rsplit(":", 1)[-1].strip()
            if rest:
                raw_cands.append(rest)

    seen: set[str] = set()
    valid: List[str] = []
    self_lower = repo_id.lower()
    for cand in raw_cands:
        if not cand or cand.lower() == self_lower or cand.lower() in seen:
            continue
        try:
            clean = _validate_repo_id(cand)
        except GateError:
            continue
        seen.add(clean.lower())
        valid.append(clean)
    return valid


def fetch_hf_base_model(
    repo_id: str,
    *,
    revision: str = "main",
    opener: Optional[urllib.request.OpenerDirector] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout_s: float = 20.0,
    api_base: str = "https://huggingface.co",
    allow_custom_host: bool = False,
) -> Tuple[Optional[str], str]:
    """
    Read `cardData.base_model` (or `base_model:` tags) from the Hugging Face Hub model metadata API.
    Model card fields are uploader-controlled untrusted data: candidates are strictly validated as
    `owner/name` repo IDs and must never be used to skip single-model checks.
    Returns (base_repo_id_or_None, reason). Propagates SSRF GateErrors; never raises on HTTP/JSON errors.
    """
    repo_id = _validate_repo_id(repo_id)
    revision = _validate_revision(revision)
    base_url = _validate_api_base(api_base, allow_custom_host=allow_custom_host)
    op = opener if opener is not None else _build_opener(allow_custom_host=allow_custom_host)
    req_headers: Dict[str, str] = {"User-Agent": _USER_AGENT, "Accept": "application/json"}
    if headers:
        for k, v in headers.items():
            if k.lower() != "range":
                req_headers[k] = v

    if revision == "main":
        url = f"{base_url}/api/models/{repo_id}"
    else:
        quoted_rev = urllib.parse.quote(revision, safe="")
        url = f"{base_url}/api/models/{repo_id}/revision/{quoted_rev}"

    try:
        _status, raw, _hdrs = _http_get_bounded(
            op,
            url,
            max_bytes=_MAX_MODEL_CARD_JSON_BYTES + 1,
            timeout_s=float(timeout_s),
            headers=req_headers,
        )
    except GateError:
        raise
    except (
        urllib.error.URLError,
        urllib.error.HTTPError,
        http.client.HTTPException,
        TimeoutError,
        OSError,
        LookupError,
        AttributeError,
        ValueError,
    ) as exc:
        return None, f"could not read model card metadata ({exc})"

    if len(raw) > _MAX_MODEL_CARD_JSON_BYTES:
        return None, "model card metadata exceeded size limit"
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        return None, f"invalid model card metadata JSON ({exc})"
    if not isinstance(payload, dict):
        return None, "unexpected model card metadata format"
    cands = _extract_base_model_candidates(payload, repo_id)
    if not cands:
        return None, "no base_model declared in model card metadata"
    return cands[0], "cardData.base_model"


def parse_gguf_header_bytes(buf: bytes, *, source_name: str = "<memory>") -> Dict[str, Any]:
    """Parse GGUF v2/v3 header & metadata from an in-memory HTTP Range prefix.

    Handles truncated buffers gracefully once metadata/templates are extracted:
    - Validates magic and version (v2/v3).
    - Checks `general.alignment > 4096` and invalid alignment values.
    - Extracts ALL `tokenizer.chat_template*` keys (including `tool_use` and other named variants).
    - Checks BPE `UNUSED` (`token_type == 5`) merge conflicts when tokenizer arrays fit in `buf`.
    - Checks header alignment padding for non-zero bytes if the tensor table & padding fit in `buf`.
    """
    t0 = time.monotonic()
    findings: List[AuditFinding] = []
    templates: Dict[str, str] = {}
    buf_len = len(buf)
    info: Dict[str, Any] = {
        "source": source_name,
        "format": "gguf",
        "buffer_bytes": buf_len,
        "metadata_complete": False,
        "truncated": False,
        "templates": {},
        "findings": [],
    }

    fh = io.BytesIO(buf)
    magic = fh.read(4)
    if magic != GGUF_MAGIC:
        findings.append(
            AuditFinding("HIGH", "GGUF_BAD_MAGIC", source_name, f"Not a valid GGUF header (magic={magic!r})")
        )
        info["findings"] = [f.to_dict() for f in findings]
        return info

    try:
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(fh, 20))
    except (EOFError, struct.error) as exc:
        findings.append(
            AuditFinding("HIGH", "GGUF_TRUNCATED_HEADER", source_name, f"Truncated GGUF fixed header: {exc}")
        )
        info["truncated"] = True
        info["findings"] = [f.to_dict() for f in findings]
        return info

    info["gguf_version"] = version
    info["tensor_count"] = tensor_count
    info["kv_count"] = kv_count

    if version not in GGUF_SUPPORTED_VERSIONS:
        findings.append(
            AuditFinding(
                "HIGH",
                "GGUF_UNSUPPORTED_VERSION",
                source_name,
                f"Unsupported GGUF version {version} (expected v2 or v3)",
                {"version": version},
            )
        )
        info["findings"] = [f.to_dict() for f in findings]
        return info

    if kv_count > GGUF_MAX_KV_COUNT or tensor_count > GGUF_MAX_TENSOR_COUNT:
        findings.append(
            AuditFinding(
                "HIGH",
                "GGUF_PARSE_ERROR",
                source_name,
                f"Unreasonable GGUF header counts: kv_count={kv_count}, tensor_count={tensor_count}",
            )
        )
        info["findings"] = [f.to_dict() for f in findings]
        return info

    alignment = 32
    tokens: Optional[List[str]] = None
    token_types: Optional[List[int]] = None
    merges: Optional[List[str]] = None

    keep_keys = {
        "general.alignment",
        "general.architecture",
        "general.name",
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.token_type",
        "tokenizer.ggml.merges",
    }

    kv_parsed = 0
    truncated_in_kv = False
    parse_error: Optional[str] = None
    seen_keys: set = set()
    dup_keys: List[str] = []

    for _ in range(kv_count):
        try:
            key = _read_gguf_string(fh)
            (vtype,) = struct.unpack("<I", _read_exact(fh, 4))
            keep = key in keep_keys or key.startswith("tokenizer.chat_template")
            val = _skip_or_read_gguf_value(fh, vtype, keep=keep, max_pos=buf_len)
        except (EOFError, struct.error):
            truncated_in_kv = True
            info["truncated"] = True
            break
        except ValueError as exc:
            parse_error = str(exc)
            break

        kv_parsed += 1
        if key in seen_keys and len(dup_keys) < 1000:
            dup_keys.append(key)
        seen_keys.add(key)
        if key == "general.alignment":
            if (
                isinstance(val, int)
                and not isinstance(val, bool)
                and val > 0
                and (val & (val - 1)) == 0
            ):
                alignment = val
            else:
                findings.append(
                    AuditFinding(
                        "HIGH",
                        "GGUF_INVALID_ALIGNMENT",
                        source_name,
                        f"Invalid general.alignment value (must be positive power-of-two integer): {val!r}",
                        {"alignment": val},
                    )
                )
        elif key == "general.architecture" and isinstance(val, str):
            info["architecture"] = val
        elif key == "general.name" and isinstance(val, str):
            info["model_name"] = val
        elif key.startswith("tokenizer.chat_template") and isinstance(val, str):
            templates[key] = val
        elif key == "tokenizer.ggml.tokens" and isinstance(val, list):
            tokens = val
        elif key == "tokenizer.ggml.token_type" and isinstance(val, list):
            token_types = val
        elif key == "tokenizer.ggml.merges" and isinstance(val, list):
            merges = val

    info["kv_parsed"] = kv_parsed
    info["alignment"] = alignment
    info["metadata_complete"] = (kv_parsed == kv_count) and (parse_error is None)
    if dup_keys:
        findings.append(_gguf_duplicate_kv_finding(dup_keys, source_name))

    if parse_error is not None:
        findings.append(
            AuditFinding("HIGH", "GGUF_PARSE_ERROR", source_name, f"Malformed GGUF KV metadata: {parse_error}")
        )
    elif truncated_in_kv:
        findings.append(
            AuditFinding(
                "WARN",
                "GGUF_PREFIX_TRUNCATED_KV",
                source_name,
                (
                    f"Range prefix truncated during KV metadata ({kv_parsed}/{kv_count} entries parsed); "
                    "increase max_header_bytes to inspect remaining metadata"
                ),
                {"kv_parsed": kv_parsed, "kv_count": kv_count, "buffer_bytes": buf_len},
            )
        )

    if alignment > GGUF_MAX_SAFE_ALIGNMENT:
        findings.append(
            AuditFinding(
                "HIGH",
                "GGUF_INFLATED_ALIGNMENT",
                source_name,
                f"Suspiciously large general.alignment={alignment} (> {GGUF_MAX_SAFE_ALIGNMENT} B; padding hiding vector)",
                {"alignment": alignment},
            )
        )

    # Check BPE UNUSED (token_type == 5) merge conflicts if tokenizer arrays fit in buffer
    conflicting_merges = _detect_bpe_unused_merge_conflicts(tokens, token_types, merges)
    if conflicting_merges:
        findings.append(
            AuditFinding(
                "HIGH",
                "GGUF_BPE_UNUSED_MERGE_CONFLICT",
                source_name,
                f"Found {len(conflicting_merges)}+ BPE merges referencing UNUSED (type=5) tokens",
                {"sample_merges": conflicting_merges[:5]},
            )
        )

    # If all KV entries parsed cleanly, try inspecting tensor table + alignment padding within prefix
    tensor_rows: List[Tuple[int, int, int]] = []
    tensor_names: List[str] = []
    if info["metadata_complete"]:
        tensor_table_complete = True
        for _ in range(tensor_count):
            try:
                tname = _read_gguf_string(fh)
                (n_dims,) = struct.unpack("<I", _read_exact(fh, 4))
                if n_dims > GGUF_MAX_TENSOR_DIMS:
                    raise ValueError(f"Unreasonable tensor dims {n_dims} for {tname!r}")
                dims = struct.unpack(f"<{n_dims}Q", _read_exact(fh, 8 * n_dims))
                ggml_type, t_offset = struct.unpack("<IQ", _read_exact(fh, 12))
                n_elems = 1
                for d in dims:
                    n_elems *= d
                tensor_rows.append((n_elems, ggml_type, t_offset))
                tensor_names.append(tname)
            except (EOFError, struct.error):
                tensor_table_complete = False
                info["truncated"] = True
                break
            except ValueError as exc:
                tensor_table_complete = False
                findings.append(AuditFinding("HIGH", "GGUF_PARSE_ERROR", source_name, str(exc)))
                break

        info["tensor_table_complete"] = tensor_table_complete
        if tensor_table_complete:
            header_end = fh.tell()
            rem = header_end % alignment
            pad_len = (alignment - rem) if rem else 0
            info["header_end"] = header_end
            info["header_padding_bytes"] = pad_len
            eof_info = compute_gguf_expected_eof(tensor_rows, header_end + pad_len, alignment)
            info["data_start"] = header_end + pad_len
            info["expected_eof"] = eof_info["expected_eof"]
            info["unpadded_eof"] = eof_info["unpadded_eof"]
            info["unknown_ggml_types"] = eof_info["unknown_types"]
            layout_findings, _pads = check_gguf_tensor_layout(
                [(n, *row) for n, row in zip(tensor_names, tensor_rows)], alignment, source_name
            )
            findings.extend(layout_findings)
            if pad_len > 0 and header_end < buf_len:
                available_pad = min(pad_len, buf_len - header_end)
                if header_end + pad_len > buf_len:
                    info["truncated"] = True
                found_nonzero, pad_sample = _check_alignment_padding_stream(fh, available_pad)
                if found_nonzero:
                    sigs = _scan_bytes_for_signatures(pad_sample)
                    findings.append(
                        AuditFinding(
                            "CRITICAL",
                            "GGUF_NONZERO_ALIGNMENT_PADDING",
                            source_name,
                            f"Non-zero bytes detected in GGUF header alignment padding ({pad_len} B)",
                            {
                                "pad_len": pad_len,
                                "signatures": sigs,
                                "entropy": _shannon_entropy(pad_sample[:4096]),
                            },
                        )
                    )

    info["templates"] = _format_templates_summary(templates)
    _emit_named_template_findings(templates, source_name, findings)
    info["findings"] = [f.to_dict() for f in findings]

    _LOG.info(
        "parse_gguf_header_bytes",
        "Parsed in-memory GGUF header prefix",
        source=source_name,
        buffer_bytes=buf_len,
        kv_parsed=kv_parsed,
        kv_count=kv_count,
        templates_count=len(templates),
        findings_count=len(findings),
        duration_ms=round((time.monotonic() - t0) * 1000.0, 2),
    )
    return info


_DEFAULT_INITIAL_HEADER_BYTES = 2 * 1024 * 1024
_PROGRESSIVE_STEP_BYTES = 8 * 1024 * 1024
_FATAL_HEADER_CODES = frozenset(
    {"GGUF_BAD_MAGIC", "GGUF_UNSUPPORTED_VERSION", "GGUF_PARSE_ERROR"}
)


def _build_progressive_targets(
    *,
    initial_bytes: int,
    max_bytes: int,
    declared_size: Optional[int],
) -> List[int]:
    """Return strictly increasing cumulative prefix byte caps up to max_bytes (clamped to declared_size)."""
    cap = max_bytes
    if declared_size is not None and declared_size > 0:
        cap = min(cap, declared_size)
    if cap <= 0:
        return [max_bytes]

    raw_steps = [min(initial_bytes, cap)]
    if _PROGRESSIVE_STEP_BYTES > raw_steps[-1] and _PROGRESSIVE_STEP_BYTES < cap:
        raw_steps.append(_PROGRESSIVE_STEP_BYTES)
    if cap > raw_steps[-1]:
        raw_steps.append(cap)
    return raw_steps


def _remote_eof_findings(
    header_info: Dict[str, Any],
    declared_size: Optional[int],
    file_path: str,
) -> List[AuditFinding]:
    """M10: compare the tensor-table EOF with the remote file size (no signature needed)."""
    out: List[AuditFinding] = []
    if not header_info or {f.get("code") for f in header_info.get("findings", [])} & _FATAL_HEADER_CODES:
        return out
    if not header_info.get("tensor_table_complete"):
        out.append(
            AuditFinding(
                "WARN",
                "REMOTE_GGUF_EOF_CHECK_SKIPPED",
                file_path,
                "Tensor table did not fit into the fetched header prefix; exact EOF overlay check skipped "
                "(increase --max-header-bytes)",
                {"prefix_bytes": header_info.get("buffer_bytes")},
            )
        )
        return out
    unknown = header_info.get("unknown_ggml_types") or []
    if unknown:
        out.append(
            AuditFinding(
                "HIGH",
                "GGUF_UNKNOWN_TENSOR_TYPE",
                file_path,
                f"Unknown GGML tensor type(s) {unknown}; exact EOF check impossible (fail-closed)",
                {"unknown_types": unknown},
            )
        )
        return out
    expected_eof = header_info.get("expected_eof")
    unpadded_eof = header_info.get("unpadded_eof")
    if declared_size is None or expected_eof is None or unpadded_eof is None:
        out.append(
            AuditFinding(
                "WARN",
                "REMOTE_GGUF_SIZE_UNKNOWN",
                file_path,
                "Remote file size unknown (no tree size, no Content-Range); exact EOF overlay check skipped",
            )
        )
        return out
    if declared_size > expected_eof:
        out.append(
            AuditFinding(
                "CRITICAL",
                "REMOTE_GGUF_EOF_OVERLAY",
                file_path,
                (
                    f"Remote GGUF is {declared_size - expected_eof:,} bytes larger than its tensor table implies "
                    f"(size={declared_size}, expected_eof={expected_eof}): hidden EOF overlay"
                ),
                {"declared_size": declared_size, "expected_eof": expected_eof, "tail_bytes": declared_size - expected_eof},
            )
        )
    elif declared_size < unpadded_eof:
        out.append(
            AuditFinding(
                "HIGH",
                "REMOTE_GGUF_TRUNCATED",
                file_path,
                f"Remote GGUF is {unpadded_eof - declared_size:,} bytes shorter than its tensor table implies",
                {"declared_size": declared_size, "expected_min_eof": unpadded_eof},
            )
        )
    return out


def _remote_final_padding_findings(
    header_info: Dict[str, Any],
    declared_size: Optional[int],
    tail_buf: bytes,
    file_path: str,
) -> List[AuditFinding]:
    """M6: alignment padding after the last tensor must be zero bytes, like the padding between tensors."""
    if not header_info or declared_size is None:
        return []
    unpadded_eof = header_info.get("unpadded_eof")
    expected_eof = header_info.get("expected_eof")
    if unpadded_eof is None or expected_eof is None or not (unpadded_eof < declared_size <= expected_eof):
        return []
    pad_len = declared_size - unpadded_eof
    if pad_len > len(tail_buf):
        return [
            AuditFinding(
                "WARN",
                "REMOTE_GGUF_FINAL_PADDING_UNCHECKED",
                file_path,
                f"Final tensor padding ({pad_len} bytes) is longer than the tail probe ({len(tail_buf)} bytes)",
                {"pad_len": pad_len, "tail_probe_bytes": len(tail_buf)},
            )
        ]
    pad = tail_buf[-pad_len:]
    if pad.count(0) == len(pad):
        return []
    return [
        AuditFinding(
            "CRITICAL",
            "REMOTE_GGUF_NONZERO_FINAL_PADDING",
            file_path,
            f"Non-zero bytes in the {pad_len}-byte alignment padding after the last tensor",
            {"pad_len": pad_len, "signatures": _scan_tail_buffer_for_magic(pad)},
        )
    ]


def scan_hf_repo_ggufs(
    repo_id: str,
    *,
    revision: str = "main",
    max_header_bytes: int = 20 * 1024 * 1024,
    initial_header_bytes: int = _DEFAULT_INITIAL_HEADER_BYTES,
    tail_probe_bytes: int = 65536,
    hf_token: Optional[str] = None,
    timeout_s: float = 20.0,
    api_base: str = "https://huggingface.co",
    allow_custom_host: bool = False,
    file_filter: Optional[str] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    """Pre-download L0 scanner for ALL `.gguf` files in a Hugging Face repository via progressive HTTP Range requests."""
    t0 = time.monotonic()

    repo_id = _validate_repo_id(repo_id)
    revision = _validate_revision(revision)
    base_url = _validate_api_base(api_base, allow_custom_host=allow_custom_host)

    if not isinstance(max_header_bytes, int) or max_header_bytes < 64 or max_header_bytes > _MAX_HEADER_LIMIT_BYTES:
        raise GateError(
            "INVALID_RANGE_LIMIT",
            f"max_header_bytes must be between 64 and {_MAX_HEADER_LIMIT_BYTES} (got {max_header_bytes!r})",
        )
    if not isinstance(initial_header_bytes, int) or initial_header_bytes < 64 or initial_header_bytes > _MAX_HEADER_LIMIT_BYTES:
        raise GateError(
            "INVALID_RANGE_LIMIT",
            f"initial_header_bytes must be between 64 and {_MAX_HEADER_LIMIT_BYTES} (got {initial_header_bytes!r})",
        )
    if not isinstance(tail_probe_bytes, int) or tail_probe_bytes < 0 or tail_probe_bytes > _MAX_TAIL_LIMIT_BYTES:
        raise GateError(
            "INVALID_RANGE_LIMIT",
            f"tail_probe_bytes must be between 0 and {_MAX_TAIL_LIMIT_BYTES} (got {tail_probe_bytes!r})",
        )
    if not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
        raise GateError("INVALID_TIMEOUT", f"timeout_s must be positive (got {timeout_s!r})")

    _LOG.info(
        "scan_hf_repo_ggufs",
        "Starting remote Hugging Face GGUF scan",
        repo_id=repo_id,
        revision=revision,
        api_base=base_url,
        allow_custom_host=allow_custom_host,
        initial_header_bytes=min(initial_header_bytes, max_header_bytes),
        max_header_bytes=max_header_bytes,
        tail_probe_bytes=tail_probe_bytes,
        file_filter=file_filter,
    )

    opener = _build_opener(allow_custom_host=allow_custom_host)
    base_headers: Dict[str, str] = {"User-Agent": _USER_AGENT}
    if hf_token:
        base_headers["Authorization"] = f"Bearer {hf_token}"

    quoted_rev = urllib.parse.quote(revision, safe="/")
    tree_url = f"{base_url}/api/models/{repo_id}/tree/{quoted_rev}?recursive=true"

    tree_headers = {**base_headers, "Accept": "application/json"}
    tree_entries: List[Any] = []
    next_url: Optional[str] = tree_url
    pages = 0
    while next_url is not None:
        pages += 1
        if pages > _MAX_TREE_PAGES:
            raise GateError(
                "REMOTE_TREE_TOO_MANY_PAGES",
                f"Repo tree for {repo_id}@{revision} exceeds {_MAX_TREE_PAGES} pages; refusing a partial scan",
                {"max_pages": _MAX_TREE_PAGES},
            )
        try:
            _status, tree_raw, resp_hdrs = _http_get_bounded(
                opener,
                next_url,
                max_bytes=_MAX_TREE_JSON_BYTES,
                timeout_s=float(timeout_s),
                headers=tree_headers,
            )
        except GateError:
            raise
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
            _LOG.error("scan_hf_repo_ggufs", "Failed to fetch repo tree", repo_id=repo_id, error=str(exc))
            raise GateError("REMOTE_TREE_FETCH_FAILED", f"Failed to fetch repo tree for {repo_id}@{revision}: {exc}") from exc

        try:
            page_entries = json.loads(tree_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise GateError("REMOTE_TREE_INVALID_JSON", f"Invalid JSON returned from repo tree API: {exc}") from exc

        if not isinstance(page_entries, list):
            raise GateError("REMOTE_TREE_INVALID_SCHEMA", "Expected JSON list from Hugging Face tree API")
        tree_entries.extend(page_entries)
        if len(tree_entries) > _MAX_TREE_ENTRIES:
            raise GateError(
                "REMOTE_TREE_TOO_MANY_ENTRIES",
                f"Repo tree exceeds {_MAX_TREE_ENTRIES} entries; refusing a partial scan",
                {"max_entries": _MAX_TREE_ENTRIES},
            )
        next_url = _next_page_url(resp_hdrs.get("link", ""), next_url, base_url)

    gguf_entries: List[Tuple[str, Optional[int]]] = []
    for entry in tree_entries:
        if not isinstance(entry, dict):
            continue
        entry_type = entry.get("type", "file")
        raw_path = entry.get("path")
        if entry_type != "file" or not isinstance(raw_path, str):
            continue
        if not raw_path.lower().endswith(".gguf"):
            continue
        safe_path = _validate_remote_file_path(raw_path)
        size_val: Optional[int] = None
        if isinstance(entry.get("lfs"), dict) and isinstance(entry["lfs"].get("size"), int):
            size_val = int(entry["lfs"]["size"])
        elif isinstance(entry.get("size"), int):
            size_val = int(entry["size"])
        gguf_entries.append((safe_path, size_val))

    gguf_entries.sort(key=lambda item: item[0])
    if file_filter:
        gguf_entries = [
            (fp, sz)
            for fp, sz in gguf_entries
            if fnmatch.fnmatch(fp, file_filter) or fnmatch.fnmatch(fp.rsplit("/", 1)[-1], file_filter)
        ]

    all_findings: List[AuditFinding] = []
    file_reports: List[Dict[str, Any]] = []
    extracted_templates: Dict[str, str] = {}
    templates_by_file: Dict[str, Dict[str, str]] = {}

    if not gguf_entries:
        # M3: "nothing scanned" must never look like "everything clean"
        all_findings.append(
            AuditFinding(
                "HIGH",
                "NO_GGUF_FILES",
                f"{repo_id}@{revision}",
                (
                    f"No .gguf file matched --file-filter {file_filter!r} ({len(tree_entries)} tree entries)"
                    if file_filter
                    else f"Repository contains no .gguf files ({len(tree_entries)} tree entries); nothing was scanned"
                ),
                {"tree_entries": len(tree_entries), "file_filter": file_filter, "tree_pages": pages},
            )
        )

    total_files = len(gguf_entries)
    for file_idx, (file_path, declared_size) in enumerate(gguf_entries, start=1):
        if progress_cb is not None:
            progress_cb(file_idx, total_files, file_path)

        quoted_path = urllib.parse.quote(file_path, safe="/")
        resolve_url = f"{base_url}/{repo_id}/resolve/{quoted_rev}/{quoted_path}"
        file_findings: List[AuditFinding] = []
        file_templates: Dict[str, str] = {}

        # Step 1: Progressive bounded header prefix fetch (starts small, expands only if header truncated)
        targets = _build_progressive_targets(
            initial_bytes=initial_header_bytes,
            max_bytes=max_header_bytes,
            declared_size=declared_size,
        )
        prefix_buf = b""
        header_info: Dict[str, Any] = {}
        try:
            for step_idx, target_end in enumerate(targets):
                offset = len(prefix_buf)
                if offset >= target_end:
                    break
                want = target_end - offset
                range_hdr = f"bytes={offset}-{target_end - 1}"
                step_headers = {**base_headers, "Range": range_hdr}
                st, chunk, resp_hdrs = _http_get_bounded(
                    opener,
                    resolve_url,
                    max_bytes=want,
                    timeout_s=float(timeout_s),
                    headers=step_headers,
                )
                # Infer total size from Content-Range if not declared in tree
                if declared_size is None:
                    cr = resp_hdrs.get("content-range", "")
                    if "/" in cr:
                        total_part = cr.rsplit("/", 1)[1].strip()
                        if total_part.isdigit():
                            declared_size = int(total_part)

                if step_idx == 0:
                    prefix_buf = chunk
                else:
                    if st != 206:
                        # Server ignored offset Range on expansion; keep already-fetched prefix intact.
                        break
                    prefix_buf += chunk

                header_info = parse_gguf_header_bytes(prefix_buf, source_name=file_path)
                finding_codes = {f.get("code") for f in header_info.get("findings", [])}
                if finding_codes & _FATAL_HEADER_CODES:
                    break
                if header_info.get("metadata_complete") and not header_info.get("truncated"):
                    break
                if st == 200 or len(chunk) < want:
                    # Either server ignored Range (200) or we hit EOF already.
                    break
                if declared_size is not None and len(prefix_buf) >= declared_size:
                    break

            for fdict in header_info.get("findings", []):
                file_findings.append(AuditFinding(**fdict))
            file_findings.extend(_remote_eof_findings(header_info, declared_size, file_path))
            for tkey, tinfo in header_info.get("templates", {}).items():
                file_templates[tkey] = tinfo["text"]
                extracted_templates[f"{file_path}:{tkey}"] = tinfo["text"]
        except GateError:
            raise
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
            file_findings.append(
                AuditFinding(
                    "HIGH",
                    "REMOTE_PREFIX_FETCH_FAILED",
                    file_path,
                    f"Failed to fetch GGUF header prefix: {exc}",
                )
            )

        # Step 2: Fetch bounded suffix tail probe (ZIP EOCD, PE/ELF/Mach-O/PowerShell overlay)
        tail_buf = b""
        tail_is_file_end = False  # True only when tail_buf is known to end exactly at the file end
        if tail_probe_bytes > 0:
            tail_headers = {**base_headers, "Range": f"bytes=-{tail_probe_bytes}"}
            tail_max_read = max(tail_probe_bytes, 1024 * 1024)
            try:
                tail_status, tail_raw, tail_hdrs = _http_get_bounded(
                    opener,
                    resolve_url,
                    max_bytes=tail_max_read,
                    timeout_s=float(timeout_s),
                    headers=tail_headers,
                )
                if tail_status == 200:
                    cl_str = tail_hdrs.get("content-length", "").strip()
                    resp_total = int(cl_str) if cl_str.isdigit() else None
                    full_received = (
                        (declared_size is not None and len(tail_raw) >= declared_size)
                        or (resp_total is not None and len(tail_raw) >= resp_total and resp_total <= tail_max_read)
                    )
                    if full_received:
                        tail_buf = tail_raw[-tail_probe_bytes:]
                        tail_is_file_end = True
                    else:
                        tail_buf = b""
                        file_findings.append(
                            AuditFinding(
                                "WARN",
                                "REMOTE_RANGE_UNSUPPORTED_TAIL_SKIPPED",
                                file_path,
                                (
                                    f"Server ignored Range tail probe (HTTP 200) and response was truncated "
                                    f"at {len(tail_raw)} bytes (declared_size={declared_size}, content_length={resp_total}); "
                                    "EOF tail scan skipped"
                                ),
                                {
                                    "http_status": 200,
                                    "received_bytes": len(tail_raw),
                                    "declared_size": declared_size,
                                    "content_length": resp_total,
                                },
                            )
                        )
                else:
                    tail_buf = tail_raw
                    tail_is_file_end = tail_status == 206
            except GateError:
                raise
            except urllib.error.HTTPError as exc:
                if exc.code == 416 and prefix_buf:
                    tail_buf = prefix_buf[-tail_probe_bytes:]
                else:
                    file_findings.append(
                        AuditFinding(
                            "WARN",
                            "REMOTE_TAIL_PROBE_FAILED",
                            file_path,
                            f"Failed to fetch GGUF tail probe (HTTP {exc.code}): {exc}",
                        )
                    )
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                file_findings.append(
                    AuditFinding(
                        "WARN",
                        "REMOTE_TAIL_PROBE_FAILED",
                        file_path,
                        f"Failed to fetch GGUF tail probe: {exc}",
                    )
                )

        if tail_buf and tail_is_file_end:
            file_findings.extend(_remote_final_padding_findings(header_info, declared_size, tail_buf, file_path))
        if tail_buf:
            if b"PK\x05\x06" in tail_buf:
                file_findings.append(
                    AuditFinding(
                        "CRITICAL",
                        "REMOTE_GGUF_ZIP_EOCD",
                        file_path,
                        "ZIP End-of-Central-Directory (PK\\x05\\x06) detected in GGUF tail probe (GGUF+ZIP polyglot vector)",
                        {"tail_probe_bytes": len(tail_buf)},
                    )
                )
            magic_hits = _scan_tail_buffer_for_magic(tail_buf)
            if magic_hits:
                file_findings.append(
                    AuditFinding(
                        "CRITICAL",
                        "REMOTE_GGUF_TAIL_MAGIC_SIGNATURE",
                        file_path,
                        f"Suspicious executable/archive/script magic in GGUF tail probe: {magic_hits}",
                        {
                            "signatures": magic_hits,
                            "tail_probe_bytes": len(tail_buf),
                            "entropy": _shannon_entropy(tail_buf),
                        },
                    )
                )

        templates_by_file[file_path] = file_templates
        all_findings.extend(file_findings)

        file_reports.append(
            {
                "path": file_path,
                "size": declared_size if declared_size is not None else len(prefix_buf),
                "prefix_bytes_fetched": len(prefix_buf),
                "prefix_sha256": sha256_bytes(prefix_buf),
                "tail_bytes_fetched": len(tail_buf),
                "gguf_version": header_info.get("gguf_version"),
                "alignment": header_info.get("alignment"),
                "metadata_complete": header_info.get("metadata_complete", False),
                "expected_eof": header_info.get("expected_eof"),
                "templates": header_info.get("templates", {}),
                "findings": [f.to_dict() for f in file_findings],
            }
        )

    # Step 3: Cross-file template consistency check (catches multi-GGUF repo poisoning)
    mismatch_findings = _detect_template_mismatches(templates_by_file, f"{repo_id}@{revision}")
    all_findings.extend(mismatch_findings)

    severities = {f.severity for f in all_findings}
    if "CRITICAL" in severities or "HIGH" in severities:
        status = "BLOCKED"
    elif "WARN" in severities:
        status = "REVIEW"
    else:
        status = "PASS"

    _LOG.info(
        "scan_hf_repo_ggufs",
        "Completed remote Hugging Face GGUF scan",
        repo_id=repo_id,
        revision=revision,
        gguf_files_count=len(file_reports),
        status=status,
        findings_count=len(all_findings),
        duration_ms=round((time.monotonic() - t0) * 1000.0, 2),
    )

    return {
        "layer": "L0_REMOTE_HF",
        "repo_id": repo_id,
        "revision": revision,
        "status": status,
        "gguf_files_count": len(file_reports),
        "tree_entries_count": len(tree_entries),
        "tree_pages": pages,
        "files": file_reports,
        "extracted_templates": extracted_templates,
        "findings": [f.to_dict() for f in all_findings],
    }
