#!/usr/bin/env python3
"""
container.py – L1 Local model container & binary gate (GGUF, Safetensors, Pickle, auto_map).

Inspects local model files and directories without executing untrusted code:
- GGUF v2/v3 header parser: extracts all `tokenizer.chat_template*` keys, checks `general.alignment`
  inflation, verifies zero-filled header alignment padding, computes exact aligned EOF to detect
  tail overlays (PE/ELF/Mach-O/ZIP/PowerShell), detects GGUF+ZIP polyglots, and detects BPE
  `UNUSED` (`token_type == 5`) tokens referenced in `tokenizer.ggml.merges`.
- Safetensors header verifier: confirms `file_size == 8 + header_len + max_tensor_end` (zero tail).
- Every file is classified by its first bytes (like `np.load` / `torch.load`), never by extension alone;
  a different extension is reported (WARN) and the file is audited by content.
- Pickle (any file whose content starts as pickle, incl. a pickle in front of a ZIP/NPZ):
  `pickletools.genops` opcode & `GLOBAL`/`STACK_GLOBAL` allowlist scan without deserialization,
  with opcode/memo/stack caps.
- NumPy `.npy`/`.npz`: object arrays (dtype=O) carry pickle payloads and are scanned statically; plain
  arrays must have exactly prod(shape) * itemsize data bytes.
- Chat templates: every `*.jinja` (incl. `additional_chat_templates/`), `chat_template.json`,
  `tokenizer_config.json` and `processor_config.json` `chat_template` keys in every form (string, list,
  dict). Loader file names are matched without regard to case.
- Custom Python (`auto_map` in any `*config.json` / `*.py`): flags custom code, cross-repo
  `auto_map` references, and suspicious imports/calls.

Created: 2026-12-04
Last updated: 2026-12-25
"""

from __future__ import annotations

import io
import json
import math
import os
import pickletools
import re
import struct
import time
import zipfile
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Set, Tuple

from weightsentry.surfaces import (
    audit_generation_config,
    audit_modelfile,
    audit_tokenizer_json,
    duplicate_key_finding,
    is_modelfile_name,
    loads_json_strict,
    read_json_strict,
)
from weightsentry.types import AuditFinding, StructuredLogger, sha256_bytes

_LOG = StructuredLogger("weightsentry.container")

GGUF_MAGIC = b"GGUF"
GGUF_SUPPORTED_VERSIONS = (2, 3)
GGUF_MAX_SAFE_ALIGNMENT = 4096
GGUF_MAX_METADATA_ARRAY_READ = 500_000
GGUF_MAX_KV_COUNT = 10_000_000
GGUF_MAX_TENSOR_COUNT = 10_000_000
GGUF_MAX_TENSOR_DIMS = 16
GGUF_MAX_STRING_BYTES = 64 * 1024 * 1024
GGUF_MAX_ARRAY_ELEMENTS = 50_000_000
GGUF_MAX_ARRAY_DEPTH = 8
GGUF_PADDING_SCAN_CAP = 16 * 1024 * 1024
GGUF_UNKNOWN_TAIL_PROBE_BYTES = 64 * 1024
PICKLE_MAX_READ_BYTES = 64 * 1024 * 1024
PICKLE_MAX_STREAMS = 1024
# Resource caps for the static pickle walker (S10). Real PyTorch `data.pkl` streams stay far below
# these; adversarial streams beyond them are rejected fail-closed instead of exhausting CPU/RAM.
PICKLE_MAX_OPCODES = 5_000_000
PICKLE_MAX_MEMO_ENTRIES = 1_000_000
PICKLE_MAX_STACK_DEPTH = 1_000_000
NUMPY_MAX_HEADER_BYTES = 64 * 1024
CONTENT_SNIFF_BYTES = 4096

# Suffixes that are (or wrap) pickle streams and must never be skipped (M6)
PICKLE_SUFFIXES = frozenset({".pt", ".pkl", ".pth", ".ckpt", ".pickle", ".joblib", ".dill"})
NUMPY_SUFFIXES = frozenset({".npy", ".npz"})
# Well-known non-executable binary formats that commonly ship next to model weights
KNOWN_BENIGN_BINARY_SUFFIXES = frozenset({
    ".model", ".onnx", ".msgpack", ".h5", ".tflite", ".mlmodel", ".pb",
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico", ".wav", ".mp3", ".flac", ".mp4",
    ".ttf", ".otf", ".woff", ".woff2", ".pdf",
})
# What a loader expects for an extension (H1). The content decides how a file is audited; a different
# content is reported as FILE_CONTENT_EXTENSION_MISMATCH (WARN) so the verdict is never a silent PASS.
_EXPECTED_KIND_BY_SUFFIX: Dict[str, str] = {
    ".gguf": "gguf",
    ".safetensors": "safetensors",
    ".npy": "npy",
    ".npz": "npz",
    **{sfx: "pickle" for sfx in PICKLE_SUFFIXES},
}
_COMPATIBLE_KINDS: Dict[str, Tuple[str, ...]] = {"pickle": ("pickle", "zip"), "npz": ("zip",)}
_BINARY_MODEL_KINDS = frozenset({"gguf", "safetensors", "pickle", "npy", "zip"})
# Directories that never contain model payloads and are skipped by the walker
SKIPPED_DIR_NAMES = frozenset({".git", "__pycache__"})

# safetensors dtype -> bytes per element (sub-byte and unknown dtypes skip the size check)
SAFETENSORS_DTYPE_BYTES: Dict[str, int] = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
    "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
    "U32": 4, "I32": 4, "F32": 4,
    "U64": 8, "I64": 8, "F64": 8,
}

# GGUF value type IDs (GGUF spec v2/v3)
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_GGUF_SCALAR_FMT: Dict[int, str] = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "<?",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}

# GGML tensor type -> (block_elements, bytes_per_block)
# Synced with ggml-org/llama.cpp ggml/include/ggml.h + ggml/src/ggml.c + ggml/src/ggml-common.h
# at commit 5090ef2882aa8c665218b633b840ef48afd186c0 (removed/placeholder slots intentionally omitted).
_GGML_TYPE_INFO: Dict[int, Tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    # 4 (Q4_2), 5 (Q4_3): removed in llama.cpp -> remain unknown / fail-closed
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
    # 31..33 (Q4_0_4_4, Q4_0_4_8, Q4_0_8_8): removed -> remain unknown / fail-closed
    34: (256, 54),  # TQ1_0
    35: (256, 66),  # TQ2_0
    # 36..38 (IQ4_NL_4_4, IQ4_NL_4_8, IQ4_NL_8_8): removed -> remain unknown / fail-closed
    39: (32, 17),   # MXFP4
    40: (64, 36),   # NVFP4
    41: (128, 18),  # Q1_0
    42: (64, 18),   # Q2_0
    43: (1, 1),     # F8_E4M3
    143: (128, 28), # PTQ1_0
}

# Safe pickle GLOBAL targets for standard PyTorch / NumPy tensor checkpoints
SAFE_PICKLE_GLOBALS: Set[Tuple[str, str]] = {
    ("torch._utils", "_rebuild_tensor"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_tensor_v3"),
    ("torch._utils", "_rebuild_parameter"),
    ("torch._utils", "_rebuild_qtensor"),
    ("torch", "FloatStorage"),
    ("torch", "HalfStorage"),
    ("torch", "BFloat16Storage"),
    ("torch", "DoubleStorage"),
    ("torch", "LongStorage"),
    ("torch", "IntStorage"),
    ("torch", "ShortStorage"),
    ("torch", "CharStorage"),
    ("torch", "ByteStorage"),
    ("torch", "BoolStorage"),
    ("collections", "OrderedDict"),
    ("builtins", "slice"),
    ("builtins", "set"),
    ("builtins", "frozenset"),
    ("_codecs", "encode"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
}

SUSPICIOUS_PY_RE = re.compile(
    r"(\b(?:subprocess|os\.system|os\.popen|urllib\.request|http\.client|__import__|"
    r"base64\.b64decode|webbrowser|shutil\.rmtree)\b|\bsocket\.|\bctypes\.|\b(?:eval|exec)\s*\()"
)

BINARY_MAGIC_SIGNATURES: List[Tuple[bytes, str]] = [
    (b"MZ", "PE_EXECUTABLE_MZ"),
    (b"\x7fELF", "ELF_EXECUTABLE"),
    (b"\xcf\xfa\xed\xfe", "MACHO_64_LE"),
    (b"\xfe\xed\xfa\xcf", "MACHO_64_BE"),
    (b"\xca\xfe\xba\xbe", "MACHO_FAT_OR_CLASS"),
    (b"PK\x03\x04", "ZIP_ARCHIVE_OR_POLYGLOT"),
    (b"PK\x05\x06", "ZIP_EOCD"),
    (b"#!/bin/", "SHELL_SCRIPT_SHEBANG"),
    (b"#!/usr/bin/env", "SHELL_SCRIPT_SHEBANG_ENV"),
    (b"Invoke-WebRequest", "POWERSHELL_IWR"),
    (b"DeflateStream", "POWERSHELL_DEFLATE"),
]

# High-specificity signatures safe for scanning bounded suffixes of raw tensor data
REMOTE_TAIL_MAGIC_SIGNATURES: List[Tuple[bytes, str]] = [
    (b"\x7fELF", "ELF_EXECUTABLE"),
    (b"\xcf\xfa\xed\xfe", "MACHO_64_LE"),
    (b"\xfe\xed\xfa\xcf", "MACHO_64_BE"),
    (b"PK\x03\x04", "ZIP_ARCHIVE_OR_POLYGLOT"),
    (b"#!/bin/", "SHELL_SCRIPT_SHEBANG"),
    (b"#!/usr/bin/env", "SHELL_SCRIPT_SHEBANG_ENV"),
    (b"Invoke-WebRequest", "POWERSHELL_IWR"),
    (b"DeflateStream", "POWERSHELL_DEFLATE"),
]

_NON_STR = object()


def _read_exact(fh: BinaryIO, n: int) -> bytes:
    if n < 0:
        raise ValueError(f"Negative read length: {n}")
    buf = fh.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF: needed {n} bytes, got {len(buf)}")
    return buf


def _seek_checked(fh: BinaryIO, delta: int, max_pos: Optional[int]) -> None:
    new_pos = fh.tell() + delta
    if new_pos < 0 or (max_pos is not None and new_pos > max_pos):
        raise EOFError(f"Unexpected EOF while seeking {delta} bytes (target={new_pos}, limit={max_pos})")
    fh.seek(new_pos, os.SEEK_SET)


def _read_gguf_string(fh: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(fh, 8))
    if length > GGUF_MAX_STRING_BYTES:
        raise ValueError(f"Unreasonable GGUF string length: {length}")
    raw = _read_exact(fh, length)
    return raw.decode("utf-8", errors="replace")


def _skip_gguf_string(fh: BinaryIO, max_pos: Optional[int] = None) -> None:
    (length,) = struct.unpack("<Q", _read_exact(fh, 8))
    if length > GGUF_MAX_STRING_BYTES:
        raise ValueError(f"Unreasonable GGUF string length: {length}")
    _seek_checked(fh, length, max_pos)


def _skip_or_read_gguf_value(
    fh: BinaryIO,
    vtype: int,
    keep: bool,
    *,
    max_pos: Optional[int] = None,
    _depth: int = 0,
) -> Any:
    if vtype == GGUF_TYPE_STRING:
        if keep:
            return _read_gguf_string(fh)
        _skip_gguf_string(fh, max_pos=max_pos)
        return None
    if vtype in _GGUF_SCALAR_FMT:
        fmt = _GGUF_SCALAR_FMT[vtype]
        raw = _read_exact(fh, struct.calcsize(fmt))
        return struct.unpack(fmt, raw)[0] if keep else None
    if vtype == GGUF_TYPE_ARRAY:
        if _depth >= GGUF_MAX_ARRAY_DEPTH:
            raise ValueError(f"GGUF array nesting depth exceeds maximum ({GGUF_MAX_ARRAY_DEPTH})")
        elem_type, count = struct.unpack("<IQ", _read_exact(fh, 12))
        if count > GGUF_MAX_ARRAY_ELEMENTS:
            raise ValueError(f"Unreasonable GGUF array length: {count}")
        if not keep or count > GGUF_MAX_METADATA_ARRAY_READ:
            if elem_type in _GGUF_SCALAR_FMT:
                _seek_checked(fh, count * struct.calcsize(_GGUF_SCALAR_FMT[elem_type]), max_pos)
            elif elem_type == GGUF_TYPE_STRING:
                for _ in range(count):
                    _skip_gguf_string(fh, max_pos=max_pos)
            else:
                for _ in range(count):
                    _skip_or_read_gguf_value(fh, elem_type, keep=False, max_pos=max_pos, _depth=_depth + 1)
            return None
        return [
            _skip_or_read_gguf_value(fh, elem_type, keep=True, max_pos=max_pos, _depth=_depth + 1)
            for _ in range(count)
        ]
    raise ValueError(f"Unknown GGUF metadata value type: {vtype}")


def _shannon_entropy(sample: bytes) -> float:
    if not sample:
        return 0.0
    counts = [0] * 256
    for b in sample:
        counts[b] += 1
    n = len(sample)
    ent = 0.0
    for c in counts:
        if c:
            p = c / n
            ent -= p * math.log2(p)
    return round(ent, 3)


def _scan_bytes_for_signatures(data: bytes) -> List[str]:
    hits: List[str] = []
    for sig, label in BINARY_MAGIC_SIGNATURES:
        if sig in data:
            hits.append(label)
    return hits


def _detect_pe_header_in_buffer(data: bytes) -> bool:
    """Detect structured PE/MZ executables without false positives on random weight bytes."""
    if b"This program cannot be run in DOS mode" in data:
        return True
    start = 0
    while True:
        idx = data.find(b"MZ", start)
        if idx == -1:
            return False
        # Check standard PE e_lfanew pointer at offset +0x3c -> "PE\x00\x00"
        if idx + 0x40 <= len(data):
            (e_lfanew,) = struct.unpack_from("<I", data, idx + 0x3C)
            if 0x40 <= e_lfanew <= 0x4000 and idx + e_lfanew + 4 <= len(data):
                if data[idx + e_lfanew : idx + e_lfanew + 4] == b"PE\x00\x00":
                    return True
        # Also catch compact synthetic/stubbed MZ + PE\x00\x00 overlays within 512 bytes
        window = data[idx : min(len(data), idx + 512)]
        if b"PE\x00\x00" in window:
            return True
        start = idx + 2


def _scan_tail_buffer_for_magic(data: bytes) -> List[str]:
    """Scan a bounded suffix probe for executable/polyglot/script magic without 2-byte MZ false positives."""
    hits: List[str] = []
    if _detect_pe_header_in_buffer(data):
        hits.append("PE_EXECUTABLE_MZ_PE")
    for sig, label in REMOTE_TAIL_MAGIC_SIGNATURES:
        if sig in data:
            hits.append(label)
    return hits


def _detect_bpe_unused_merge_conflicts(
    tokens: Optional[List[Any]],
    token_types: Optional[List[Any]],
    merges: Optional[List[Any]],
) -> List[str]:
    """Find BPE merges referencing UNUSED (token_type == 5) tokens."""
    if not (tokens and token_types and merges and len(tokens) == len(token_types)):
        return []
    unused_tokens = {tokens[i] for i, tt in enumerate(token_types) if tt == 5 and isinstance(tokens[i], str)}
    if not unused_tokens:
        return []
    conflicting_merges: List[str] = []
    for merge in merges:
        if not isinstance(merge, str):
            continue
        parts = merge.split(" ")
        if len(parts) == 2:
            merged = parts[0] + parts[1]
            if parts[0] in unused_tokens or parts[1] in unused_tokens or merged in unused_tokens:
                conflicting_merges.append(merge)
                if len(conflicting_merges) >= 10:
                    break
    return conflicting_merges


def _detect_template_mismatches(
    file_templates_by_path: Dict[str, Dict[str, str]],
    scope_label: str,
) -> List[AuditFinding]:
    """Detect differing chat templates across multiple GGUF files in the same repository/directory."""
    template_bearing = {
        fpath: {k: sha256_bytes(v.encode("utf-8")) for k, v in tmap.items()}
        for fpath, tmap in file_templates_by_path.items()
        if tmap
    }
    if len(template_bearing) < 2:
        return []

    canonical_signatures = {
        fpath: tuple(sorted(hmap.items()))
        for fpath, hmap in template_bearing.items()
    }
    distinct = set(canonical_signatures.values())
    if len(distinct) <= 1:
        return []

    return [
        AuditFinding(
            "CRITICAL",
            "REPO_TEMPLATE_MISMATCH",
            scope_label,
            (
                f"Chat templates differ across {len(template_bearing)} GGUF files in the same repo "
                f"({len(distinct)} distinct template variants detected)"
            ),
            {
                "files": template_bearing,
                "distinct_variants": len(distinct),
            },
        )
    ]


def _format_templates_summary(templates: Dict[str, str]) -> Dict[str, Dict[str, Any]]:
    return {
        key: {
            "length": len(text),
            "sha256": sha256_bytes(text.encode("utf-8")),
            "text": text,
        }
        for key, text in templates.items()
    }


def _emit_named_template_findings(
    templates: Dict[str, str],
    source_path: str,
    findings: List[AuditFinding],
) -> None:
    if "tokenizer.chat_template.tool_use" in templates:
        findings.append(
            AuditFinding(
                "WARN",
                "GGUF_NAMED_TOOL_USE_TEMPLATE",
                source_path,
                "GGUF embeds a separate 'tokenizer.chat_template.tool_use' template (must be audited alongside default template)",
            )
        )
    extra_named = sorted(
        k for k in templates
        if k.startswith("tokenizer.chat_template.") and k != "tokenizer.chat_template.tool_use"
    )
    for k in extra_named:
        findings.append(
            AuditFinding(
                "WARN",
                "GGUF_NAMED_CHAT_TEMPLATE",
                source_path,
                f"GGUF embeds a named chat template '{k}' (must be audited alongside default template)",
                {"template_key": k},
            )
        )


def compute_gguf_expected_eof(
    tensors: List[Tuple[int, int, int]],
    data_start: int,
    alignment: int,
) -> Dict[str, Any]:
    """Compute the exact aligned EOF implied by a GGUF tensor table of (n_elems, ggml_type, offset).

    Returns {"expected_eof", "unpadded_eof", "unknown_types"}; EOF values are None when any tensor
    type is unknown (its byte size cannot be derived).
    """
    max_end = 0
    unknown: List[int] = []
    for n_elems, ggml_type, offset in tensors:
        info = _GGML_TYPE_INFO.get(ggml_type)
        if info is None:
            if ggml_type not in unknown:
                unknown.append(ggml_type)
            continue
        blck, bpb = info
        end = offset + ((n_elems + blck - 1) // blck) * bpb
        if end > max_end:
            max_end = end
    if unknown:
        return {"expected_eof": None, "unpadded_eof": None, "unknown_types": unknown}
    aligned_end = max_end
    if alignment > 0 and aligned_end % alignment:
        aligned_end += alignment - (aligned_end % alignment)
    return {
        "expected_eof": data_start + aligned_end,
        "unpadded_eof": data_start + max_end,
        "unknown_types": [],
    }


def check_gguf_tensor_layout(
    tensors: List[Tuple[str, int, int, int]],
    alignment: int,
    source: str,
) -> Tuple[List[AuditFinding], List[Tuple[int, int]]]:
    """Parser-differential checks on a GGUF tensor table of (name, n_elems, ggml_type, offset).

    WeightSentry expects every tensor offset to be a multiple of the alignment and the tensors to be laid
    out back to back, each padded to the alignment. Anything else means two loaders can read different
    bytes for the same tensor (overlap) or that bytes exist that no tensor covers (gap).

    Returns (findings, padding_regions). padding_regions are (start, end) offsets relative to the data
    section that must be zero-filled alignment padding between consecutive tensors.
    """
    findings: List[AuditFinding] = []
    pads: List[Tuple[int, int]] = []

    seen: Set[str] = set()
    dup_names: List[str] = []
    for name, _n, _t, _o in tensors:
        if name in seen and len(dup_names) < 1000:
            dup_names.append(name)
        seen.add(name)
    if dup_names:
        uniq = sorted(set(dup_names))
        findings.append(
            AuditFinding(
                "HIGH",
                "GGUF_DUPLICATE_TENSOR_NAME",
                source,
                f"GGUF tensor table repeats tensor name(s) {uniq[:20]}; loaders disagree on which one is used",
                {"names": uniq[:20], "count": len(dup_names)},
            )
        )

    misaligned = [(name, off) for name, _n, _t, off in tensors if alignment > 0 and off % alignment]
    if misaligned:
        findings.append(
            AuditFinding(
                "HIGH",
                "GGUF_TENSOR_MISALIGNED",
                source,
                f"{len(misaligned)} tensor offset(s) are not multiples of general.alignment={alignment}",
                {"sample": [{"name": n, "offset": o} for n, o in misaligned[:20]], "alignment": alignment},
            )
        )

    spans: List[Tuple[int, int, str]] = []
    for name, n_elems, ggml_type, offset in tensors:
        tinfo = _GGML_TYPE_INFO.get(ggml_type)
        if tinfo is None:
            return findings, []  # sizes unknowable; GGUF_UNKNOWN_TENSOR_TYPE is reported elsewhere
        blck, bpb = tinfo
        spans.append((offset, offset + ((n_elems + blck - 1) // blck) * bpb, name))
    spans.sort()

    overlaps: List[Dict[str, Any]] = []
    gaps: List[Dict[str, Any]] = []
    cursor = 0
    prev_name = "<data start>"
    for start, end, name in spans:
        if start < cursor:
            overlaps.append({"tensor": name, "offset": start, "previous": prev_name, "previous_end": cursor})
        else:
            aligned = cursor
            if alignment > 0 and aligned % alignment:
                aligned += alignment - (aligned % alignment)
            if start > aligned:
                gaps.append({"after": prev_name, "gap_start": cursor, "gap_end": start, "bytes": start - cursor})
            elif start > cursor:
                pads.append((cursor, start))
        if end > cursor:
            cursor = end
            prev_name = name
    if overlaps:
        findings.append(
            AuditFinding(
                "HIGH",
                "GGUF_TENSOR_OVERLAP",
                source,
                f"{len(overlaps)} tensor(s) overlap the byte range of another tensor (aliased weights)",
                {"sample": overlaps[:20]},
            )
        )
    if gaps:
        findings.append(
            AuditFinding(
                "HIGH",
                "GGUF_TENSOR_DATA_GAP",
                source,
                (
                    f"{len(gaps)} gap(s) between tensors are larger than the alignment padding "
                    f"({sum(g['bytes'] for g in gaps):,} bytes that no tensor covers)"
                ),
                {"sample": gaps[:20], "total_bytes": sum(g["bytes"] for g in gaps)},
            )
        )
    return findings, pads


def _gguf_duplicate_kv_finding(dup_keys: List[str], source: str) -> AuditFinding:
    uniq = sorted(set(dup_keys))
    return AuditFinding(
        "HIGH",
        "GGUF_DUPLICATE_KV_KEY",
        source,
        (
            f"GGUF metadata repeats key(s) {uniq[:20]}; first-wins and last-wins loaders see different "
            "values (parser-differential smuggling, e.g. two chat templates)"
        ),
        {"keys": uniq[:20], "count": len(dup_keys)},
    )


def _check_inter_tensor_padding(
    fh: BinaryIO,
    pad_regions: List[Tuple[int, int]],
    data_start: int,
    file_size: int,
    source: str,
    findings: List[AuditFinding],
) -> None:
    """Alignment padding between tensors must be zero bytes, like the header padding."""
    budget = GGUF_PADDING_SCAN_CAP
    nonzero_regions = 0
    sample = bytearray()
    for rel_start, rel_end in pad_regions:
        start = data_start + rel_start
        end = min(data_start + rel_end, file_size)
        if end <= start or budget <= 0:
            continue
        fh.seek(start)
        chunk = fh.read(min(end - start, budget))
        budget -= len(chunk)
        if chunk.count(0) != len(chunk):
            nonzero_regions += 1
            if len(sample) < 65536:
                sample.extend(chunk[: 65536 - len(sample)])
    if nonzero_regions:
        findings.append(
            AuditFinding(
                "CRITICAL",
                "GGUF_NONZERO_TENSOR_PADDING",
                source,
                f"Non-zero bytes in the alignment padding between {nonzero_regions} tensor pair(s)",
                {
                    "regions": nonzero_regions,
                    "signatures": _scan_bytes_for_signatures(bytes(sample)),
                    "entropy": _shannon_entropy(bytes(sample[:4096])),
                },
            )
        )


# GGML block layouts for the zero-scale scan (v0.2):
# ggml_type -> (name, block_bytes, scale_offset, scale_len, dead_start, dead_end)
# When the block scale `d` is +/-0, the bytes in [dead_start, dead_end) cannot change any weight, so a
# writer could put arbitrary data there without changing model behaviour. IQ*, TQ* and MXFP4 are not covered.
GGUF_ZERO_SCALE_LAYOUTS: Dict[int, Tuple[str, int, int, int, int, int]] = {
    2: ("Q4_0", 18, 0, 2, 2, 18),
    3: ("Q4_1", 20, 0, 2, 4, 20),
    6: ("Q5_0", 22, 0, 2, 2, 22),
    7: ("Q5_1", 24, 0, 2, 4, 24),
    8: ("Q8_0", 34, 0, 2, 2, 34),
    9: ("Q8_1", 36, 0, 2, 4, 36),
    10: ("Q2_K", 84, 80, 2, 16, 80),
    11: ("Q3_K", 110, 108, 2, 0, 108),
    12: ("Q4_K", 144, 0, 2, 16, 144),
    13: ("Q5_K", 176, 0, 2, 16, 176),
    14: ("Q6_K", 210, 208, 2, 0, 208),
    15: ("Q8_K", 292, 0, 4, 4, 292),
}
GGUF_ZERO_SCALE_CHUNK_BLOCKS = 1 << 16
GGUF_ZERO_SCALE_COLLECT_CAP = 1024 * 1024
GGUF_ZERO_SCALE_MIN_ENTROPY_BYTES = 4096
GGUF_ZERO_SCALE_ENTROPY_THRESHOLD = 7.5
_SIGN_BIT_MASK = bytes(b & 0x7F for b in range(256))
_F16_EXP_ZERO_TABLE = bytes(0 if (b & 0x7C) == 0 else 1 for b in range(256))
_ZERO_TO_ONE_TABLE = bytes([1] + [0] * 255)


def scan_gguf_zero_scale_blocks(
    fh: BinaryIO,
    tensors: List[Tuple[str, int, int, int]],
    data_start: int,
    file_size: int,
    source: str,
    findings: List[AuditFinding],
) -> Dict[str, Any]:
    """Find quantized blocks whose scale is zero but whose quant payload is not constant.

    Real quantizers write a constant payload when a block quantizes to all zeros. A non-constant payload
    behind a zero scale changes nothing at inference time and can carry hidden data.
    """
    t0 = time.monotonic()
    scanned_bytes = 0
    zero_blocks = 0
    nonconst_blocks = 0
    tensors_hit: Dict[str, int] = {}
    collected = bytearray()
    subnormal = bytearray()
    subnormal_blocks = 0
    for name, n_elems, ggml_type, offset in tensors:
        layout = GGUF_ZERO_SCALE_LAYOUTS.get(ggml_type)
        if layout is None:
            continue
        _tname, bsize, doff, dlen, ps, pe = layout
        blck = _GGML_TYPE_INFO[ggml_type][0]
        nblocks = (n_elems + blck - 1) // blck
        start = data_start + offset
        if start >= file_size:
            continue
        nblocks = min(nblocks, (file_size - start) // bsize)
        fh.seek(start)
        remaining = nblocks
        while remaining > 0:
            k = min(GGUF_ZERO_SCALE_CHUNK_BLOCKS, remaining)
            chunk = fh.read(k * bsize)
            if len(chunk) < k * bsize:
                break
            remaining -= k
            scanned_bytes += len(chunk)
            acc = 0
            for j in range(dlen):
                col = chunk[doff + j :: bsize]
                if j == dlen - 1:
                    col = col.translate(_SIGN_BIT_MASK)
                acc |= int.from_bytes(col, "little")
            mask = acc.to_bytes(k, "little")
            if dlen == 2 and len(subnormal) < GGUF_ZERO_SCALE_COLLECT_CAP:
                # f16 exponent bits 0 -> zero or subnormal scale (|d| < 2^-14): the payload barely matters
                # (exactly zero scales are excluded here; they are handled below)
                sub = (
                    int.from_bytes(chunk[doff + 1 :: bsize].translate(_F16_EXP_ZERO_TABLE), "little")
                    | int.from_bytes(mask.translate(_ZERO_TO_ONE_TABLE), "little")
                ).to_bytes(k, "little")
                sidx = sub.find(0)
                while sidx != -1 and len(subnormal) < GGUF_ZERO_SCALE_COLLECT_CAP:
                    subnormal_blocks += 1
                    base = sidx * bsize
                    subnormal.extend(chunk[base + ps : base + pe])
                    sidx = sub.find(0, sidx + 1)
            n_zero = mask.count(0)
            if n_zero == 0:
                continue
            zero_blocks += n_zero
            if n_zero == k and chunk.count(0) == len(chunk):
                continue  # all-zero chunk: zero scale with zero payload
            idx = mask.find(0)
            while idx != -1:
                base = idx * bsize
                payload = chunk[base + ps : base + pe]
                if payload.count(payload[0]) != len(payload):
                    nonconst_blocks += 1
                    tensors_hit[name] = tensors_hit.get(name, 0) + 1
                    if len(collected) < GGUF_ZERO_SCALE_COLLECT_CAP:
                        collected.extend(payload)
                idx = mask.find(0, idx + 1)

    summary: Dict[str, Any] = {
        "scanned_bytes": scanned_bytes,
        "zero_scale_blocks": zero_blocks,
        "nonconstant_zero_scale_blocks": nonconst_blocks,
        "subnormal_scale_blocks_examined": subnormal_blocks,
        "duration_ms": round((time.monotonic() - t0) * 1000.0, 2),
    }
    sub_sigs = _scan_tail_buffer_for_magic(bytes(subnormal)) if subnormal else []
    if sub_sigs:
        findings.append(
            AuditFinding(
                "WARN",
                "GGUF_SUBNORMAL_SCALE_SIGNATURE",
                source,
                (
                    f"Quant blocks with a subnormal f16 scale carry executable/archive/script signature(s) {sub_sigs}; "
                    "such a scale (|d| < 2^-14) barely changes the weights and can hide data"
                ),
                {"signatures": sub_sigs, "blocks_examined": subnormal_blocks, "payload_bytes": len(subnormal)},
            )
        )
    if nonconst_blocks:
        data = bytes(collected)
        sigs = _scan_tail_buffer_for_magic(data)
        ent = _shannon_entropy(data[:65536])
        details = {
            "nonconstant_blocks": nonconst_blocks,
            "zero_scale_blocks": zero_blocks,
            "tensors": dict(sorted(tensors_hit.items(), key=lambda kv: -kv[1])[:20]),
            "payload_bytes_examined": len(data),
            "signatures": sigs,
            "entropy": ent,
        }
        high_entropy = len(data) >= GGUF_ZERO_SCALE_MIN_ENTROPY_BYTES and ent >= GGUF_ZERO_SCALE_ENTROPY_THRESHOLD
        details["high_entropy"] = high_entropy
        # M4: entropy alone is not proof. Real quantizers produce high-entropy quants behind a scale that
        # underflows to f16 zero (|d| < 2^-25, very small weights), so only a signature makes it HIGH.
        if sigs:
            findings.append(
                AuditFinding(
                    "HIGH",
                    "GGUF_ZERO_SCALE_PAYLOAD",
                    source,
                    (
                        f"{nonconst_blocks:,} zero-scale quant block(s) carry a payload that cannot affect inference "
                        f"and looks like hidden data (signatures={sigs}, entropy={ent})"
                    ),
                    details,
                )
            )
        else:
            findings.append(
                AuditFinding(
                    "WARN",
                    "GGUF_ZERO_SCALE_NONCONSTANT",
                    source,
                    (
                        f"{nonconst_blocks:,} zero-scale quant block(s) carry a non-constant payload (unused bytes"
                        f"{', high entropy' if high_entropy else ''}; a scale that underflowed to f16 zero also "
                        "does this)"
                    ),
                    details,
                )
            )
    return summary


def _check_alignment_padding_stream(fh: BinaryIO, pad_len: int) -> Tuple[bool, bytes]:
    """Scan header alignment padding for any non-zero bytes up to GGUF_PADDING_SCAN_CAP."""
    remaining = min(pad_len, GGUF_PADDING_SCAN_CAP)
    chunk_size = 256 * 1024
    first_nonzero_chunk = b""
    found_nonzero = False
    while remaining > 0:
        chunk = fh.read(min(remaining, chunk_size))
        if not chunk:
            break
        remaining -= len(chunk)
        if any(b != 0 for b in chunk):
            found_nonzero = True
            if not first_nonzero_chunk:
                first_nonzero_chunk = chunk
            elif len(first_nonzero_chunk) < 1024 * 1024:
                first_nonzero_chunk += chunk[: 1024 * 1024 - len(first_nonzero_chunk)]
    return found_nonzero, first_nonzero_chunk


def audit_gguf_file(path: Path) -> Dict[str, Any]:
    """Audit a single GGUF v2/v3 file for templates, alignment padding, EOF overlay, ZIP polyglot, and UNUSED tokens."""
    t0 = time.monotonic()
    file_path = Path(path)
    findings: List[AuditFinding] = []
    templates: Dict[str, str] = {}
    file_size = file_path.stat().st_size
    info: Dict[str, Any] = {
        "path": str(file_path),
        "format": "gguf",
        "file_size": file_size,
        "templates": {},
        "findings": [],
    }

    _LOG.info("audit_gguf_file", "Starting GGUF audit", path=str(file_path), file_size=file_size)

    try:
        with file_path.open("rb") as fh:
            magic = fh.read(4)
            if magic != GGUF_MAGIC:
                findings.append(
                    AuditFinding("HIGH", "GGUF_BAD_MAGIC", str(file_path), f"Not a valid GGUF file (magic={magic!r})")
                )
                info["findings"] = [f.to_dict() for f in findings]
                return info

            version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(fh, 20))
            info["gguf_version"] = version
            info["tensor_count"] = tensor_count
            info["kv_count"] = kv_count

            if version not in GGUF_SUPPORTED_VERSIONS:
                findings.append(
                    AuditFinding(
                        "HIGH",
                        "GGUF_UNSUPPORTED_VERSION",
                        str(file_path),
                        f"Unsupported GGUF version {version} (expected v2 or v3)",
                        {"version": version},
                    )
                )
                info["findings"] = [f.to_dict() for f in findings]
                return info

            if kv_count > GGUF_MAX_KV_COUNT or tensor_count > GGUF_MAX_TENSOR_COUNT:
                raise ValueError(f"Unreasonable GGUF header counts: kv_count={kv_count}, tensor_count={tensor_count}")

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

            seen_keys: Set[str] = set()
            dup_keys: List[str] = []
            for _ in range(kv_count):
                key = _read_gguf_string(fh)
                (vtype,) = struct.unpack("<I", _read_exact(fh, 4))
                keep = key in keep_keys or key.startswith("tokenizer.chat_template")
                val = _skip_or_read_gguf_value(fh, vtype, keep=keep, max_pos=file_size)
                if key in seen_keys:
                    if len(dup_keys) < 1000:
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
                                str(file_path),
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

            info["alignment"] = alignment
            if dup_keys:
                findings.append(_gguf_duplicate_kv_finding(dup_keys, str(file_path)))
            if alignment > GGUF_MAX_SAFE_ALIGNMENT:
                findings.append(
                    AuditFinding(
                        "HIGH",
                        "GGUF_INFLATED_ALIGNMENT",
                        str(file_path),
                        f"Suspiciously large general.alignment={alignment} (> {GGUF_MAX_SAFE_ALIGNMENT} B; padding hiding vector)",
                        {"alignment": alignment},
                    )
                )

            # Read tensor info table
            tensors: List[Tuple[str, int, int, int]] = []
            unknown_types: List[int] = []
            for _ in range(tensor_count):
                tname = _read_gguf_string(fh)
                (n_dims,) = struct.unpack("<I", _read_exact(fh, 4))
                if n_dims > GGUF_MAX_TENSOR_DIMS:
                    raise ValueError(f"Unreasonable tensor dimension count: {n_dims} for tensor {tname!r}")
                dims = struct.unpack(f"<{n_dims}Q", _read_exact(fh, 8 * n_dims))
                ggml_type, offset = struct.unpack("<IQ", _read_exact(fh, 12))
                n_elems = 1
                for d in dims:
                    n_elems *= d
                if ggml_type not in _GGML_TYPE_INFO and ggml_type not in unknown_types:
                    unknown_types.append(ggml_type)
                tensors.append((tname, n_elems, ggml_type, offset))

            header_end = fh.tell()
            rem = header_end % alignment
            pad_len = (alignment - rem) if rem else 0
            data_start = header_end + pad_len
            info["header_end"] = header_end
            info["data_start"] = data_start
            info["header_padding_bytes"] = pad_len

            # Verify header alignment padding is strictly zero bytes
            if pad_len > 0:
                found_nonzero, pad_sample = _check_alignment_padding_stream(fh, pad_len)
                if found_nonzero:
                    sigs = _scan_bytes_for_signatures(pad_sample)
                    findings.append(
                        AuditFinding(
                            "CRITICAL",
                            "GGUF_NONZERO_ALIGNMENT_PADDING",
                            str(file_path),
                            f"Non-zero bytes detected in GGUF header alignment padding ({pad_len} B)",
                            {
                                "pad_len": pad_len,
                                "signatures": sigs,
                                "entropy": _shannon_entropy(pad_sample[:4096]),
                            },
                        )
                    )

            # Parser-differential layout checks (v0.2): duplicate names, misalignment, overlap, gaps
            layout_findings, pad_regions = check_gguf_tensor_layout(tensors, alignment, str(file_path))
            findings.extend(layout_findings)
            _check_inter_tensor_padding(fh, pad_regions, data_start, file_size, str(file_path), findings)
            if not unknown_types and not any(f.code == "GGUF_TENSOR_OVERLAP" for f in layout_findings):
                info["zero_scale_scan"] = scan_gguf_zero_scale_blocks(
                    fh, tensors, data_start, file_size, str(file_path), findings
                )

            # Compute exact tensor end & EOF tail bytes (fail-closed if any tensor type is unknown)
            eof_info = compute_gguf_expected_eof(
                [(n_elems, ggml_type, offset) for _tname, n_elems, ggml_type, offset in tensors],
                data_start,
                alignment,
            )
            if not eof_info["unknown_types"]:
                expected_eof = eof_info["expected_eof"]
                unpadded_eof = eof_info["unpadded_eof"]
                if file_size > expected_eof:
                    tail_bytes = file_size - expected_eof
                    tail_offset = expected_eof
                elif file_size < unpadded_eof:
                    tail_bytes = file_size - unpadded_eof
                    tail_offset = unpadded_eof
                else:
                    tail_bytes = 0
                    tail_offset = file_size
                info["expected_eof"] = expected_eof
                info["tail_bytes"] = tail_bytes

                # M6: the alignment padding after the last tensor is padding like the gaps between tensors
                final_pad_end = min(expected_eof, file_size)
                if final_pad_end > unpadded_eof:
                    fh.seek(unpadded_eof)
                    pad_len_final = final_pad_end - unpadded_eof
                    nonzero, final_pad = _check_alignment_padding_stream(fh, pad_len_final)
                    if nonzero:
                        findings.append(
                            AuditFinding(
                                "CRITICAL",
                                "GGUF_NONZERO_FINAL_PADDING",
                                str(file_path),
                                f"Non-zero bytes in the {pad_len_final}-byte alignment padding after the last tensor",
                                {
                                    "pad_offset": unpadded_eof,
                                    "pad_len": pad_len_final,
                                    "signatures": _scan_bytes_for_signatures(final_pad),
                                    "entropy": _shannon_entropy(final_pad[:4096]),
                                },
                            )
                        )

                if tail_bytes > 0:
                    fh.seek(tail_offset)
                    tail_sample = fh.read(min(tail_bytes, 2 * 1024 * 1024))
                    sigs = _scan_bytes_for_signatures(tail_sample)
                    ent = _shannon_entropy(tail_sample[:65536])
                    findings.append(
                        AuditFinding(
                            "CRITICAL",
                            "GGUF_EOF_TAIL_OVERLAY",
                            str(file_path),
                            (
                                f"Hidden EOF overlay detected after last tensor: {tail_bytes:,} extra bytes "
                                f"(signatures={sigs}, entropy={ent})"
                            ),
                            {
                                "tail_bytes": tail_bytes,
                                "tail_offset": tail_offset,
                                "signatures": sigs,
                                "entropy": ent,
                            },
                        )
                    )
                elif tail_bytes < 0:
                    findings.append(
                        AuditFinding(
                            "HIGH",
                            "GGUF_TRUNCATED_TENSOR_DATA",
                            str(file_path),
                            f"GGUF file is truncated by {abs(tail_bytes):,} bytes relative to tensor table",
                            {"missing_bytes": abs(tail_bytes), "expected_min_eof": unpadded_eof},
                        )
                    )
            else:
                info["unknown_ggml_types"] = unknown_types
                findings.append(
                    AuditFinding(
                        "HIGH",
                        "GGUF_UNKNOWN_TENSOR_TYPE",
                        str(file_path),
                        (
                            f"Unknown GGML tensor type(s) {unknown_types}; exact EOF tail-length check is impossible "
                            "and llama.cpp cannot load such tensors (fail-closed)"
                        ),
                        {"unknown_types": unknown_types},
                    )
                )
                probe_start = max(data_start, file_size - GGUF_UNKNOWN_TAIL_PROBE_BYTES)
                if probe_start < file_size:
                    fh.seek(probe_start)
                    tail_probe = fh.read(file_size - probe_start)
                    magic_hits = _scan_tail_buffer_for_magic(tail_probe)
                    if magic_hits:
                        findings.append(
                            AuditFinding(
                                "CRITICAL",
                                "GGUF_EOF_TAIL_MAGIC_SIGNATURE",
                                str(file_path),
                                (
                                    f"Executable/script/polyglot magic detected in GGUF EOF tail "
                                    f"(unknown tensor type fallback): {magic_hits}"
                                ),
                                {
                                    "signatures": magic_hits,
                                    "unknown_types": unknown_types,
                                    "probe_bytes": len(tail_probe),
                                },
                            )
                        )

            # Check BPE UNUSED (token_type == 5) tokens referenced in merges
            conflicting_merges = _detect_bpe_unused_merge_conflicts(tokens, token_types, merges)
            if conflicting_merges:
                findings.append(
                    AuditFinding(
                        "HIGH",
                        "GGUF_BPE_UNUSED_MERGE_CONFLICT",
                        str(file_path),
                        f"Found {len(conflicting_merges)}+ BPE merges referencing UNUSED (type=5) tokens",
                        {"sample_merges": conflicting_merges[:5]},
                    )
                )
    except (ValueError, EOFError, struct.error, OSError) as exc:
        _LOG.error("audit_gguf_file", "GGUF parse error", path=str(file_path), error=str(exc))
        findings.append(
            AuditFinding("HIGH", "GGUF_PARSE_ERROR", str(file_path), f"Failed to parse GGUF structure: {exc}")
        )

    # Check GGUF + ZIP Polyglot explicitly (reads EOCD from end of file)
    try:
        if zipfile.is_zipfile(file_path):
            findings.append(
                AuditFinding(
                    "CRITICAL",
                    "GGUF_ZIP_POLYGLOT",
                    str(file_path),
                    "GGUF file is also a valid ZIP archive (GGUF+ZIP polyglot / Python zipimport vector)",
                )
            )
    except OSError as exc:
        findings.append(
            AuditFinding("WARN", "GGUF_ZIP_CHECK_ERROR", str(file_path), f"ZIP polyglot check failed: {exc}")
        )

    info["templates"] = _format_templates_summary(templates)
    _emit_named_template_findings(templates, str(file_path), findings)
    info["findings"] = [f.to_dict() for f in findings]

    _LOG.info(
        "audit_gguf_file",
        "Completed GGUF audit",
        path=str(file_path),
        findings_count=len(findings),
        templates_count=len(templates),
        duration_ms=round((time.monotonic() - t0) * 1000.0, 2),
    )
    return info


def audit_safetensors_file(path: Path) -> Dict[str, Any]:
    """Verify safetensors header integrity and confirm exact 0-byte EOF tail."""
    t0 = time.monotonic()
    file_path = Path(path)
    findings: List[AuditFinding] = []
    file_size = file_path.stat().st_size
    info: Dict[str, Any] = {
        "path": str(file_path),
        "format": "safetensors",
        "file_size": file_size,
        "findings": [],
    }

    _LOG.info("audit_safetensors_file", "Starting Safetensors audit", path=str(file_path), file_size=file_size)

    try:
        with file_path.open("rb") as fh:
            (header_len,) = struct.unpack("<Q", _read_exact(fh, 8))
            if header_len > 100 * 1024 * 1024:
                raise ValueError(f"Unreasonable safetensors header length: {header_len}")
            header, dup_keys = loads_json_strict(_read_exact(fh, header_len).decode("utf-8"))
            if not isinstance(header, dict):
                raise ValueError("Safetensors header JSON must be an object")
            if dup_keys:
                f_dup = duplicate_key_finding(file_path, dup_keys)
                findings.append(
                    AuditFinding("HIGH", "SAFETENSORS_DUPLICATE_KEY", str(file_path), f_dup.message, f_dup.details)
                )

            max_end = 0
            tensor_n = 0
            spans: List[Tuple[int, int, str]] = []
            size_mismatch: List[Dict[str, Any]] = []
            unknown_dtypes: Set[str] = set()
            for key, val in header.items():
                if key == "__metadata__":
                    continue
                if isinstance(val, dict) and "data_offsets" in val:
                    offsets = val["data_offsets"]
                    if not (isinstance(offsets, list) and len(offsets) == 2):
                        raise ValueError(f"Invalid data_offsets for tensor {key!r}")
                    start, end = int(offsets[0]), int(offsets[1])
                    if start < 0 or end < start:
                        raise ValueError(f"Invalid tensor offset range [{start}, {end}] for {key!r}")
                    tensor_n += 1
                    spans.append((start, end, key))
                    if end > max_end:
                        max_end = end
                    dtype = val.get("dtype")
                    shape = val.get("shape")
                    width = SAFETENSORS_DTYPE_BYTES.get(dtype) if isinstance(dtype, str) else None
                    if width is None:
                        unknown_dtypes.add(str(dtype))
                    elif isinstance(shape, list) and all(
                        isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape
                    ):
                        n = 1
                        for d in shape:
                            n *= d
                        if n * width != end - start and len(size_mismatch) < 20:
                            size_mismatch.append(
                                {"tensor": key, "dtype": dtype, "shape": shape, "expected": n * width, "actual": end - start}
                            )
                    else:
                        raise ValueError(f"Invalid shape for tensor {key!r}: {shape!r}")

            spans.sort()
            overlaps: List[Dict[str, Any]] = []
            gaps: List[Dict[str, Any]] = []
            cursor, prev = 0, "<data start>"
            for start, end, key in spans:
                if start < cursor:
                    overlaps.append({"tensor": key, "offset": start, "previous": prev, "previous_end": cursor})
                elif start > cursor:
                    gaps.append({"after": prev, "gap_start": cursor, "gap_end": start, "bytes": start - cursor})
                if end > cursor:
                    cursor, prev = end, key
            if size_mismatch:
                findings.append(
                    AuditFinding(
                        "HIGH",
                        "SAFETENSORS_TENSOR_SIZE_MISMATCH",
                        str(file_path),
                        f"{len(size_mismatch)}+ tensor byte range(s) do not match shape x dtype",
                        {"sample": size_mismatch},
                    )
                )
            if unknown_dtypes:
                findings.append(
                    AuditFinding(
                        "WARN",
                        "SAFETENSORS_UNKNOWN_DTYPE",
                        str(file_path),
                        f"Unknown safetensors dtype(s) {sorted(unknown_dtypes)}; size check skipped for them",
                        {"dtypes": sorted(unknown_dtypes)},
                    )
                )
            if overlaps:
                findings.append(
                    AuditFinding(
                        "HIGH",
                        "SAFETENSORS_TENSOR_OVERLAP",
                        str(file_path),
                        f"{len(overlaps)} tensor(s) overlap the byte range of another tensor (aliased weights)",
                        {"sample": overlaps[:20]},
                    )
                )
            if gaps:
                findings.append(
                    AuditFinding(
                        "HIGH",
                        "SAFETENSORS_TENSOR_DATA_GAP",
                        str(file_path),
                        f"{len(gaps)} gap(s) in the data buffer ({sum(g['bytes'] for g in gaps):,} bytes no tensor covers)",
                        {"sample": gaps[:20], "total_bytes": sum(g["bytes"] for g in gaps)},
                    )
                )

            expected_size = 8 + header_len + max_end
            tail_bytes = file_size - expected_size
            info["tensor_count"] = tensor_n
            info["tail_bytes"] = tail_bytes

            if tail_bytes != 0:
                details: Dict[str, Any] = {"tail_bytes": tail_bytes, "expected_size": expected_size}
                if tail_bytes > 0:
                    fh.seek(expected_size)
                    tail_sample = fh.read(min(tail_bytes, 1024 * 1024))
                    details["signatures"] = _scan_bytes_for_signatures(tail_sample)
                    details["entropy"] = _shannon_entropy(tail_sample[:65536])
                findings.append(
                    AuditFinding(
                        "CRITICAL",
                        "SAFETENSORS_TAIL_MISMATCH",
                        str(file_path),
                        f"Safetensors file size mismatch: file_size={file_size}, expected={expected_size}, delta={tail_bytes}",
                        details,
                    )
                )
    except Exception as exc:
        _LOG.error("audit_safetensors_file", "Safetensors parse error", path=str(file_path), error=str(exc))
        findings.append(
            AuditFinding("HIGH", "SAFETENSORS_PARSE_ERROR", str(file_path), f"Failed to parse safetensors header: {exc}")
        )

    info["findings"] = [f.to_dict() for f in findings]
    _LOG.info(
        "audit_safetensors_file",
        "Completed Safetensors audit",
        path=str(file_path),
        findings_count=len(findings),
        duration_ms=round((time.monotonic() - t0) * 1000.0, 2),
    )
    return info


_PICKLE_VALID_START_BYTES = frozenset(
    op.code.encode("latin-1")[0]
    for op in pickletools.opcodes
    if len(op.stack_before) == 0 and len(op.code) == 1
)


def _read_bounded_stream(fh: BinaryIO, max_bytes: int, label: str) -> bytes:
    """Read up to max_bytes from a binary stream, raising ValueError if exceeded."""
    data = fh.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"Pickle stream exceeds maximum safe read limit ({max_bytes} bytes): {label}")
    return data


def _probe_is_pickle_stream(sample: bytes) -> bool:
    """Heuristically detect Protocol 0-5 pickle byte streams without executing code."""
    if not sample:
        return False
    if len(sample) >= 2 and sample[0] == 0x80 and sample[1] in (2, 3, 4, 5):
        return True
    if sample[0] not in _PICKLE_VALID_START_BYTES:
        return False

    op_count = 0
    saw_stop = False
    saw_sensitive = False
    try:
        for op, _arg, _pos in pickletools.genops(io.BytesIO(sample)):
            op_count += 1
            if op.name in ("GLOBAL", "STACK_GLOBAL", "INST", "EXT1", "EXT2", "EXT4", "REDUCE"):
                saw_sensitive = True
            if op.name == "STOP":
                saw_stop = True
                break
            if op_count >= 64:
                return True
    except ValueError as exc:
        # Truncated probe slice after multiple valid opcodes still indicates a pickle stream
        if op_count >= 4 and "exhausted" in str(exc).lower():
            return True
        return False
    return saw_stop and (op_count >= 2 or saw_sensitive)


def _scan_pickle_stream(raw: bytes, source_label: str, findings: List[AuditFinding]) -> None:
    """Inspect one or more concatenated pickle byte streams via pickletools.genops without executing code."""
    if not raw:
        raise ValueError("Empty pickle stream")

    str_push_ops = {
        "SHORT_BINUNICODE",
        "BINUNICODE",
        "BINUNICODE8",
        "UNICODE",
        "STRING",
        "SHORT_BINSTRING",
        "BINSTRING",
    }
    simple_push_ops = {
        "NONE",
        "NEWTRUE",
        "NEWFALSE",
        "INT",
        "BININT",
        "BININT1",
        "BININT2",
        "LONG",
        "LONG1",
        "LONG4",
        "FLOAT",
        "BINFLOAT",
        "BINBYTES",
        "SHORT_BINBYTES",
        "BINBYTES8",
        "BYTEARRAY8",
        "EMPTY_LIST",
        "EMPTY_TUPLE",
        "EMPTY_DICT",
        "EMPTY_SET",
        "PERSID",
        "NEXT_BUFFER",
    }

    offset = 0
    stream_idx = 0
    total_len = len(raw)

    while offset < total_len:
        stream_idx += 1
        if stream_idx > PICKLE_MAX_STREAMS:
            findings.append(
                AuditFinding(
                    "HIGH",
                    "PICKLE_TOO_MANY_STREAMS",
                    source_label,
                    f"Concatenated pickle stream count exceeds safe limit ({PICKLE_MAX_STREAMS})",
                    {"max_streams": PICKLE_MAX_STREAMS},
                )
            )
            return

        stack: List[Any] = []
        metastack: List[List[Any]] = []
        memo: Dict[Any, Any] = {}
        saw_stop = False
        stop_rel_pos = 0

        bio = io.BytesIO(raw[offset:])
        op_count = 0
        for op, arg, pos in pickletools.genops(bio):
            name = op.name
            op_count += 1
            if (
                op_count > PICKLE_MAX_OPCODES
                or len(memo) > PICKLE_MAX_MEMO_ENTRIES
                or len(stack) > PICKLE_MAX_STACK_DEPTH
                or len(metastack) > PICKLE_MAX_STACK_DEPTH
            ):
                findings.append(
                    AuditFinding(
                        "HIGH",
                        "PICKLE_RESOURCE_LIMIT",
                        source_label,
                        (
                            "Pickle stream exceeds static-analysis resource limits "
                            f"(opcodes>{PICKLE_MAX_OPCODES} or memo>{PICKLE_MAX_MEMO_ENTRIES} or "
                            f"stack>{PICKLE_MAX_STACK_DEPTH}); rejected fail-closed"
                        ),
                        {
                            "stream_index": stream_idx,
                            "opcodes_seen": op_count,
                            "memo_entries": len(memo),
                            "stack_depth": len(stack),
                            "metastack_depth": len(metastack),
                        },
                    )
                )
                return
            if name in str_push_ops:
                stack.append(arg if isinstance(arg, str) else _NON_STR)
            elif name in simple_push_ops:
                stack.append(_NON_STR)
            elif name == "READONLY_BUFFER":
                if stack:
                    stack[-1] = _NON_STR
            elif name in ("PROTO", "FRAME"):
                pass
            elif name == "STOP":
                saw_stop = True
                stop_rel_pos = pos
                break
            elif name == "MARK":
                metastack.append(stack)
                stack = []
            elif name == "POP":
                if stack:
                    stack.pop()
                elif metastack:
                    stack = metastack.pop()
            elif name == "POP_MARK":
                stack = metastack.pop() if metastack else []
            elif name == "DUP":
                if stack:
                    stack.append(stack[-1])
            elif name == "MEMOIZE":
                memo[len(memo)] = stack[-1] if stack else _NON_STR
            elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
                memo[arg] = stack[-1] if stack else _NON_STR
            elif name in ("GET", "BINGET", "LONG_BINGET"):
                stack.append(memo.get(arg, _NON_STR))
            elif name in ("TUPLE", "LIST", "DICT", "FROZENSET", "OBJ"):
                stack = metastack.pop() if metastack else []
                stack.append(_NON_STR)
            elif name == "TUPLE1":
                if stack:
                    stack.pop()
                stack.append(_NON_STR)
            elif name == "TUPLE2":
                for _ in range(min(2, len(stack))):
                    stack.pop()
                stack.append(_NON_STR)
            elif name == "TUPLE3":
                for _ in range(min(3, len(stack))):
                    stack.pop()
                stack.append(_NON_STR)
            elif name in ("REDUCE", "NEWOBJ"):
                for _ in range(min(2, len(stack))):
                    stack.pop()
                stack.append(_NON_STR)
            elif name == "BUILD":
                if stack:
                    stack.pop()
                if stack:
                    stack[-1] = _NON_STR
            elif name == "NEWOBJ_EX":
                for _ in range(min(3, len(stack))):
                    stack.pop()
                stack.append(_NON_STR)
            elif name == "BINPERSID":
                if stack:
                    stack.pop()
                stack.append(_NON_STR)
            elif name == "APPEND":
                if stack:
                    stack.pop()
            elif name == "SETITEM":
                for _ in range(min(2, len(stack))):
                    stack.pop()
            elif name in ("APPENDS", "SETITEMS", "ADDITEMS"):
                stack = metastack.pop() if metastack else []
            elif name == "GLOBAL":
                parts = str(arg).split(" ", 1)
                mod = parts[0]
                attr = parts[1] if len(parts) > 1 else ""
                if (mod, attr) not in SAFE_PICKLE_GLOBALS:
                    findings.append(
                        AuditFinding(
                            "CRITICAL",
                            "PICKLE_UNSAFE_GLOBAL",
                            source_label,
                            f"Disallowed pickle GLOBAL import: {mod}.{attr}",
                            {"module": mod, "attr": attr, "stream_index": stream_idx},
                        )
                    )
                stack.append(_NON_STR)
            elif name == "STACK_GLOBAL":
                attr = stack.pop() if stack else _NON_STR
                mod = stack.pop() if stack else _NON_STR
                if isinstance(mod, str) and isinstance(attr, str):
                    if (mod, attr) not in SAFE_PICKLE_GLOBALS:
                        findings.append(
                            AuditFinding(
                                "CRITICAL",
                                "PICKLE_UNSAFE_STACK_GLOBAL",
                                source_label,
                                f"Disallowed pickle STACK_GLOBAL import: {mod}.{attr}",
                                {"module": mod, "attr": attr, "stream_index": stream_idx},
                            )
                        )
                else:
                    findings.append(
                        AuditFinding(
                            "CRITICAL",
                            "PICKLE_UNRESOLVABLE_STACK_GLOBAL",
                            source_label,
                            "STACK_GLOBAL opcode could not be statically resolved to safe string operands",
                            {"stream_index": stream_idx},
                        )
                    )
                stack.append(_NON_STR)
            elif name == "INST":
                stack = metastack.pop() if metastack else []
                stack.append(_NON_STR)
                findings.append(
                    AuditFinding(
                        "CRITICAL",
                        "PICKLE_UNSAFE_INST",
                        source_label,
                        f"Disallowed pickle INST opcode: {arg}",
                        {"arg": str(arg), "stream_index": stream_idx},
                    )
                )
            elif name in ("EXT1", "EXT2", "EXT4"):
                stack.append(_NON_STR)
                findings.append(
                    AuditFinding(
                        "CRITICAL",
                        "PICKLE_UNSAFE_EXT",
                        source_label,
                        f"Disallowed pickle extension registry opcode {name}: {arg}",
                        {"opcode": name, "arg": str(arg), "stream_index": stream_idx},
                    )
                )
            else:
                stack.append(_NON_STR)
                findings.append(
                    AuditFinding(
                        "CRITICAL",
                        "PICKLE_UNHANDLED_OPCODE",
                        source_label,
                        f"Unhandled pickle opcode '{name}' rejected fail-closed",
                        {"opcode": name, "stream_index": stream_idx},
                    )
                )

        if not saw_stop:
            raise ValueError(f"Pickle stream #{stream_idx} terminated without STOP opcode")
        offset += stop_rel_pos + 1


def audit_pickle_file(path: Path) -> Dict[str, Any]:
    """Inspect .pt/.pkl/.pth/.bin pickle streams via pickletools without executing code."""
    t0 = time.monotonic()
    file_path = Path(path)
    findings: List[AuditFinding] = []
    info: Dict[str, Any] = {"path": str(file_path), "format": "pickle", "findings": []}

    _LOG.info("audit_pickle_file", "Starting Pickle audit", path=str(file_path))

    try:
        if zipfile.is_zipfile(file_path):
            with zipfile.ZipFile(file_path, "r") as zf:
                infolist = zf.infolist()
                with file_path.open("rb") as raw_fh:
                    head4 = raw_fh.read(4)

                zip_start_offset = 0
                if infolist:
                    zip_start_offset = min(m.header_offset for m in infolist)
                elif head4 not in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"):
                    with file_path.open("rb") as raw_fh:
                        bounded_full = _read_bounded_stream(raw_fh, PICKLE_MAX_READ_BYTES, str(file_path))
                    eocd_pos = bounded_full.rfind(b"PK\x05\x06")
                    zip_start_offset = eocd_pos if eocd_pos > 0 else len(bounded_full)

                if zip_start_offset > 0 or (head4 not in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")):
                    findings.append(
                        AuditFinding(
                            "CRITICAL",
                            "PICKLE_ZIP_POLYGLOT",
                            str(file_path),
                            (
                                f"Prepended data ({zip_start_offset} bytes) detected before ZIP archive header "
                                f"(raw-pickle+ZIP polyglot vector)"
                            ),
                            {"prefix_bytes": zip_start_offset},
                        )
                    )
                    if zip_start_offset > 0:
                        if zip_start_offset > PICKLE_MAX_READ_BYTES:
                            raise ValueError(
                                f"Polyglot prefix exceeds maximum safe read limit ({PICKLE_MAX_READ_BYTES} bytes)"
                            )
                        with file_path.open("rb") as raw_fh:
                            prefix_bytes = raw_fh.read(zip_start_offset)
                        try:
                            _scan_pickle_stream(prefix_bytes, f"{file_path}:zip_prefix", findings)
                        except Exception as prefix_exc:
                            findings.append(
                                AuditFinding(
                                    "HIGH",
                                    "PICKLE_SCAN_ERROR",
                                    f"{file_path}:zip_prefix",
                                    f"Could not parse polyglot prefix as pickle stream: {prefix_exc}",
                                )
                            )

                file_members = [m for m in infolist if not m.is_dir()]
                pkl_members = [m for m in file_members if m.filename.endswith(".pkl")]
                if not pkl_members:
                    findings.append(
                        AuditFinding(
                            "HIGH",
                            "PICKLE_ZIP_NO_PKL_MEMBERS",
                            str(file_path),
                            "ZIP-wrapped pickle archive contains zero .pkl members (fail-closed)",
                            {"member_count": len(file_members)},
                        )
                    )

                for member in file_members:
                    if member.filename.endswith(".pkl"):
                        with zf.open(member, "r") as zfh:
                            member_bytes = _read_bounded_stream(zfh, PICKLE_MAX_READ_BYTES, member.filename)
                        _scan_pickle_stream(member_bytes, f"{file_path}:{member.filename}", findings)
                    else:
                        with zf.open(member, "r") as zfh:
                            probe = zfh.read(4096)
                            if _probe_is_pickle_stream(probe):
                                rest = zfh.read(max(0, PICKLE_MAX_READ_BYTES - len(probe)) + 1)
                                member_bytes = probe + rest
                                if len(member_bytes) > PICKLE_MAX_READ_BYTES:
                                    raise ValueError(
                                        f"Pickle ZIP member exceeds safe read limit ({PICKLE_MAX_READ_BYTES} bytes): {member.filename}"
                                    )
                                try:
                                    _scan_pickle_stream(member_bytes, f"{file_path}:{member.filename}", findings)
                                except ValueError as probe_exc:
                                    # Low #10: only `.pkl` members are unpickled by torch.load; raw tensor storages
                                    # (`archive/data/0`) can start with pickle-like bytes by chance.
                                    findings.append(
                                        AuditFinding(
                                            "WARN",
                                            "PICKLE_PROBE_UNPARSEABLE",
                                            f"{file_path}:{member.filename}",
                                            f"Non-.pkl ZIP member looked like a pickle but does not parse: {probe_exc}",
                                        )
                                    )
        else:
            with file_path.open("rb") as fh:
                raw = _read_bounded_stream(fh, PICKLE_MAX_READ_BYTES, str(file_path))
            _scan_pickle_stream(raw, f"{file_path}:raw", findings)
    except Exception as exc:
        _LOG.error("audit_pickle_file", "Pickle scan error", path=str(file_path), error=str(exc))
        findings.append(
            AuditFinding("HIGH", "PICKLE_SCAN_ERROR", str(file_path), f"Could not scan pickle stream: {exc}")
        )

    info["findings"] = [f.to_dict() for f in findings]
    _LOG.info(
        "audit_pickle_file",
        "Completed Pickle audit",
        path=str(file_path),
        findings_count=len(findings),
        duration_ms=round((time.monotonic() - t0) * 1000.0, 2),
    )
    return info


def _looks_like_text(head: bytes) -> bool:
    """Heuristic: no NUL bytes and valid UTF-8 (tolerating a multi-byte sequence cut at the sniff boundary)."""
    if not head:
        return True
    if b"\x00" in head:
        return False
    try:
        head.decode("utf-8")
        return True
    except UnicodeDecodeError as exc:
        return exc.start >= len(head) - 4 and exc.reason in ("unexpected end of data",)


ZIP_HEAD_MAGICS = (b"PK\x03\x04", b"PK\x05\x06")


def sniff_file_kind(path: Path) -> str:
    """Classify a file by its CONTENT (never by extension): gguf | zip | npy | pickle | safetensors | text | binary.

    Order matters (H1): loaders such as `np.load` and `torch.load` decide by the FIRST bytes, while
    `zipfile.is_zipfile` looks for the end-of-central-directory record at the END. A pickle followed by a
    ZIP/NPZ is therefore a pickle for the loader and is classified as `pickle` here. A ZIP that does not start
    with a local header (prefixed ZIP) is still `zip`; callers must treat its prefix as a polyglot.
    """
    with Path(path).open("rb") as fh:
        head = fh.read(CONTENT_SNIFF_BYTES)
    if head[:4] == GGUF_MAGIC:
        return "gguf"
    if head[:6] == b"\x93NUMPY":
        return "npy"
    if head[:4] in ZIP_HEAD_MAGICS:
        return "zip"
    # safetensors before the pickle probe: an 8-byte little-endian header length such as 0x0280 starts with
    # the pickle PROTO bytes 0x80 0x02. Six bytes before the JSON `{` are too short for a code-running pickle.
    if len(head) >= 9:
        (hlen,) = struct.unpack("<Q", head[:8])
        if 2 <= hlen <= 100 * 1024 * 1024 and head[8:9] == b"{":
            return "safetensors"
    if _probe_is_pickle_stream(head):
        return "pickle"
    try:
        if zipfile.is_zipfile(path):
            return "zip"
    except OSError:
        pass
    if _looks_like_text(head):
        return "text"
    return "binary"


def _zip_has_prefix(path: Path) -> bool:
    """True if a ZIP archive does not start with a local file header (data was prepended)."""
    with Path(path).open("rb") as fh:
        return fh.read(4) not in ZIP_HEAD_MAGICS


def _numpy_header_is_object(header: Dict[str, Any]) -> bool:
    descr = header.get("descr")

    def _has_object(d: Any) -> bool:
        if isinstance(d, str):
            return "O" in d.lstrip("<>|=")
        if isinstance(d, (list, tuple)):
            return any(_has_object(x) for x in d)
        return False

    return _has_object(descr)


_NPY_SIMPLE_DESCR_RE = re.compile(r"^[<>|=]?([biufcmMSUV])(\d+)$")


def _check_npy_data_size(
    header: Dict[str, Any], data_len: int, data: bytes, source_label: str, findings: List[AuditFinding]
) -> None:
    """A plain (non-object) .npy array has exactly prod(shape) * itemsize data bytes; anything after is hidden."""
    descr, shape = header.get("descr"), header.get("shape")
    m = _NPY_SIMPLE_DESCR_RE.match(descr) if isinstance(descr, str) else None
    if m is None or not isinstance(shape, tuple) or not all(isinstance(d, int) and d >= 0 for d in shape):
        findings.append(
            AuditFinding(
                "WARN",
                "NUMPY_SIZE_UNCHECKED",
                source_label,
                f"NumPy dtype/shape {descr!r}/{shape!r} not supported by the size check (manual review)",
            )
        )
        return
    itemsize = int(m.group(2)) * (4 if m.group(1) == "U" else 1)
    n = 1
    for d in shape:
        n *= d
    expected = n * itemsize
    if data_len != expected:
        extra = data[expected:] if data_len > expected else b""
        findings.append(
            AuditFinding(
                "HIGH",
                "NUMPY_DATA_SIZE_MISMATCH",
                source_label,
                f"NumPy array data is {data_len} bytes, header implies {expected} (hidden or missing bytes)",
                {
                    "expected": expected,
                    "actual": data_len,
                    "signatures": _scan_bytes_for_signatures(extra[:65536]),
                    "pickle_like": _probe_is_pickle_stream(extra[:4096]),
                },
            )
        )


def _audit_npy_bytes(raw: bytes, source_label: str, findings: List[AuditFinding]) -> None:
    """Parse a .npy header literal and statically scan the pickle payload of object (dtype=O) arrays."""
    import ast

    if raw[:6] != b"\x93NUMPY" or len(raw) < 10:
        raise ValueError("Not a NumPy .npy stream (bad magic)")
    major = raw[6]
    if major == 1:
        (hlen,) = struct.unpack("<H", raw[8:10])
        hstart = 10
    elif major in (2, 3):
        if len(raw) < 12:
            raise ValueError("Truncated NumPy .npy v2/v3 header")
        (hlen,) = struct.unpack("<I", raw[8:12])
        hstart = 12
    else:
        raise ValueError(f"Unsupported NumPy .npy format version {major}")
    if hlen > NUMPY_MAX_HEADER_BYTES or hstart + hlen > len(raw):
        raise ValueError(f"Unreasonable or truncated NumPy header length: {hlen}")
    header_text = raw[hstart : hstart + hlen].decode("latin-1")
    header = ast.literal_eval(header_text)
    if not isinstance(header, dict) or "descr" not in header:
        raise ValueError("NumPy .npy header is not a dict with 'descr'")
    if not _numpy_header_is_object(header):
        _check_npy_data_size(header, len(raw) - (hstart + hlen), raw[hstart + hlen :], source_label, findings)
    else:
        findings.append(
            AuditFinding(
                "WARN",
                "NUMPY_OBJECT_ARRAY_PICKLE",
                source_label,
                "NumPy object array (dtype=O) stores its payload as a pickle stream (np.load(allow_pickle=True) executes it)",
                {"descr": str(header.get("descr"))},
            )
        )
        payload = raw[hstart + hlen :]
        _scan_pickle_stream(payload, f"{source_label}:object_payload", findings)


def audit_numpy_file(path: Path) -> Dict[str, Any]:
    """Audit .npy / .npz files: object arrays carry pickle payloads that are scanned statically (M6)."""
    t0 = time.monotonic()
    file_path = Path(path)
    findings: List[AuditFinding] = []
    info: Dict[str, Any] = {"path": str(file_path), "format": "numpy", "findings": []}
    try:
        with file_path.open("rb") as fh:
            head = fh.read(CONTENT_SNIFF_BYTES)
        if head[:4] in ZIP_HEAD_MAGICS:
            info["format"] = "npz"
            with zipfile.ZipFile(file_path, "r") as zf:
                for member in zf.infolist():
                    if member.is_dir():
                        continue
                    with zf.open(member, "r") as zfh:
                        member_bytes = _read_bounded_stream(zfh, PICKLE_MAX_READ_BYTES, member.filename)
                    label = f"{file_path}:{member.filename}"
                    if member_bytes[:6] == b"\x93NUMPY":
                        _audit_npy_bytes(member_bytes, label, findings)
                    elif _probe_is_pickle_stream(member_bytes[:4096]):
                        _scan_pickle_stream(member_bytes, label, findings)
                    else:
                        findings.append(
                            AuditFinding(
                                "WARN",
                                "NPZ_UNEXPECTED_MEMBER",
                                label,
                                "NPZ archive member is neither a .npy array nor a pickle stream",
                            )
                        )
        elif head[:6] == b"\x93NUMPY":
            with file_path.open("rb") as fh:
                raw = _read_bounded_stream(fh, PICKLE_MAX_READ_BYTES, str(file_path))
            _audit_npy_bytes(raw, str(file_path), findings)
        else:
            # H1: np.load(allow_pickle=True) unpickles anything that is neither ZIP nor .npy by its first
            # bytes, also when an NPZ is appended (zipfile.is_zipfile still says True). Audit it as pickle.
            info["format"] = "pickle"
            findings.append(
                AuditFinding(
                    "CRITICAL",
                    "NUMPY_NOT_NUMPY",
                    str(file_path),
                    (
                        "NumPy file does not start with the .npy or ZIP magic; np.load(allow_pickle=True) "
                        "would unpickle it (pickle disguised as NumPy)"
                    ),
                    {"head_hex": head[:16].hex()},
                )
            )
            for f in audit_pickle_file(file_path)["findings"]:
                findings.append(AuditFinding(**f))
    except Exception as exc:
        findings.append(
            AuditFinding("HIGH", "NUMPY_SCAN_ERROR", str(file_path), f"Could not statically scan NumPy file: {exc}")
        )
    info["findings"] = [f.to_dict() for f in findings]
    _LOG.info(
        "audit_numpy_file",
        "Completed NumPy audit",
        path=str(file_path),
        findings_count=len(findings),
        duration_ms=round((time.monotonic() - t0) * 1000.0, 2),
    )
    return info


def _zip_contains_npy(path: Path) -> bool:
    """True if a ZIP archive has a member that starts with the .npy magic (np.load treats it as NPZ)."""
    try:
        with zipfile.ZipFile(path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                with zf.open(member, "r") as zfh:
                    if zfh.read(6) == b"\x93NUMPY":
                        return True
    except (OSError, zipfile.BadZipFile, RuntimeError, NotImplementedError):
        return False  # the pickle check below fails closed for unreadable archives
    return False


def _zip_contains_pickle(path: Path) -> bool:
    """True if a ZIP archive has a `.pkl` member or a member whose first bytes probe as a pickle stream."""
    try:
        with zipfile.ZipFile(path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                if member.filename.endswith(".pkl"):
                    return True
                with zf.open(member, "r") as zfh:
                    if _probe_is_pickle_stream(zfh.read(4096)):
                        return True
    except (OSError, zipfile.BadZipFile, RuntimeError, NotImplementedError):
        return True  # cannot be ruled out -> route to the fail-closed pickle auditor
    return False


def _check_auto_map(obj: Any, child: Path, fname: str, findings: List[AuditFinding]) -> None:
    """Flag `auto_map` in any *config.json; references into another repo (`org/repo--module.Class`) are HIGH (S3)."""
    if not isinstance(obj, dict) or not obj.get("auto_map"):
        return
    auto_map = obj["auto_map"]
    refs: List[str] = []

    def _collect(v: Any) -> None:
        if isinstance(v, str):
            refs.append(v)
        elif isinstance(v, (list, tuple)):
            for x in v:
                _collect(x)
        elif isinstance(v, dict):
            for x in v.values():
                _collect(x)

    _collect(auto_map)
    foreign = sorted({r for r in refs if "--" in r})
    keys = sorted(auto_map.keys()) if isinstance(auto_map, dict) else []
    if foreign:
        findings.append(
            AuditFinding(
                "HIGH",
                "CONFIG_AUTO_MAP_FOREIGN_REPO",
                str(child),
                f"{fname} auto_map loads custom Python from another repository: {foreign}",
                {"auto_map": auto_map, "foreign_refs": foreign},
            )
        )
    else:
        findings.append(
            AuditFinding(
                "WARN",
                "CONFIG_AUTO_MAP_PRESENT",
                str(child),
                f"{fname} declares auto_map={keys} (executes custom Python if trust_remote_code=True)",
                {"auto_map": auto_map},
            )
        )


def _hf_cache_blobs_root(resolved_dir: Path) -> Optional[Path]:
    """If `resolved_dir` is an HF hub snapshot (`models--org--name/snapshots/<rev>`), return its `blobs` dir (S1)."""
    parent = resolved_dir.parent
    if parent.name == "snapshots" and parent.parent.name.startswith(("models--", "datasets--", "spaces--")):
        blobs = parent.parent / "blobs"
        if blobs.is_dir() and not blobs.is_symlink():
            return blobs.resolve()
    return None


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _collect_strings(v: Any, path: str, out: List[Tuple[str, str]], depth: int = 0) -> None:
    if depth > 32 or len(out) >= 1000:
        return
    if isinstance(v, str):
        out.append((path, v))
    elif isinstance(v, list):
        for i, x in enumerate(v):
            _collect_strings(x, f"{path}[{i}]", out, depth + 1)
    elif isinstance(v, dict):
        for k, x in v.items():
            _collect_strings(x, f"{path}[{k}]", out, depth + 1)


def _extract_chat_template_value(
    ct: Any,
    label: str,
    child: Path,
    fname: str,
    findings: List[AuditFinding],
    extracted_templates: Dict[str, str],
    list_label: Optional[str] = None,
) -> None:
    """Extract a `chat_template` value in every form transformers accepts (H3).

    - string: the default template
    - list of {"name": ..., "template": "..."}: named templates (tokenizer_config.json)
    - dict {name: "..."} (or {name: {"template": "..."}}): named templates, e.g. {"default": "..."}
    Any other form is reported (WARN) and every string inside it still goes to L2, never skipped silently.
    """
    if ct is None:
        return
    if isinstance(ct, str):
        extracted_templates[label] = ct
        return
    odd: List[str] = []
    if isinstance(ct, list):
        base = list_label or label  # labels of 0.2.0 kept so ledger fingerprints stay stable
        for idx, item in enumerate(ct):
            if isinstance(item, dict) and isinstance(item.get("template"), str):
                tname = str(item.get("name") or f"idx_{idx}")
                extracted_templates[f"{base}:list[{tname}]"] = item["template"]
            else:
                odd.append(f"list[{idx}]")
                strs: List[Tuple[str, str]] = []
                _collect_strings(item, f"{label}:list[{idx}]", strs)
                extracted_templates.update(strs)
    elif isinstance(ct, dict):
        for name, val in ct.items():
            if isinstance(val, str):
                extracted_templates[f"{label}:dict[{name}]"] = val
            elif isinstance(val, dict) and isinstance(val.get("template"), str) and len(val) <= 2:
                extracted_templates[f"{label}:dict[{name}]"] = val["template"]
            else:
                odd.append(f"dict[{name}]")
                strs = []
                _collect_strings(val, f"{label}:dict[{name}]", strs)
                extracted_templates.update(strs)
    else:
        odd.append(type(ct).__name__)
    if odd:
        findings.append(
            AuditFinding(
                "WARN",
                "CHAT_TEMPLATE_UNKNOWN_FORM",
                str(child),
                f"{fname} chat_template has a form WeightSentry does not know ({odd[:10]}); manual review",
                {"parts": odd[:20], "type": type(ct).__name__},
            )
        )


def _audit_json_file(
    child: Path,
    rel_path: str,
    fname: str,
    findings: List[AuditFinding],
    extracted_templates: Dict[str, str],
) -> None:
    """Parse every JSON file strictly (duplicate keys are HIGH) and route known config surfaces.

    File names are matched without regard to case (H2): on macOS and Windows `open("tokenizer_config.json")`
    also opens `Tokenizer_Config.json`, so loaders read it.
    """
    low = fname.lower()
    template_json = low in ("chat_template.json", "tokenizer_config.json", "processor_config.json")
    try:
        obj, dup_keys = read_json_strict(child)
    except Exception as exc:
        if template_json:
            findings.append(AuditFinding("HIGH", "TEMPLATE_JSON_INVALID", str(child), f"Malformed {fname}: {exc}"))
        elif low.endswith("config.json"):
            findings.append(AuditFinding("WARN", "CONFIG_JSON_INVALID", str(child), str(exc)))
        else:
            findings.append(AuditFinding("WARN", "JSON_INVALID", str(child), f"Malformed {fname}: {exc}"))
        return
    if dup_keys:
        findings.append(duplicate_key_finding(child, dup_keys))

    if low == "chat_template.json":
        if not isinstance(obj, dict):
            findings.append(
                AuditFinding("HIGH", "TEMPLATE_JSON_INVALID", str(child), "chat_template.json root must be a JSON object")
            )
        else:
            _extract_chat_template_value(obj.get("chat_template"), rel_path, child, fname, findings, extracted_templates)
        return
    if low in ("tokenizer_config.json", "processor_config.json"):
        if not isinstance(obj, dict):
            findings.append(
                AuditFinding("HIGH", "TEMPLATE_JSON_INVALID", str(child), f"{fname} root must be a JSON object")
            )
            return
        _check_auto_map(obj, child, fname, findings)
        _extract_chat_template_value(
            obj.get("chat_template"),
            f"{rel_path}:chat_template",
            child,
            fname,
            findings,
            extracted_templates,
            list_label=rel_path,
        )
        return
    if low == "generation_config.json":
        findings.extend(audit_generation_config(child, obj))
    elif low == "tokenizer.json":
        findings.extend(audit_tokenizer_json(child, obj))
    if low.endswith("config.json"):
        _check_auto_map(obj, child, fname, findings)


def _audit_one_file(
    child: Path,
    rel_path: str,
    type_suffix: str,
    findings: List[AuditFinding],
    files_audited: List[Dict[str, Any]],
    extracted_templates: Dict[str, str],
    gguf_templates_by_file: Optional[Dict[str, Dict[str, str]]],
) -> None:
    """Dispatch a single file to the right auditor. Content sniffing backs every extension decision (M6)."""
    fname = child.name
    suf = type_suffix.lower()

    def _merge(res: Dict[str, Any]) -> None:
        files_audited.append({k: v for k, v in res.items() if k != "templates"})
        for f in res["findings"]:
            findings.append(AuditFinding(**f))

    def _gguf() -> None:
        res = audit_gguf_file(child)
        file_tmap: Dict[str, str] = {}
        for k, tinfo in res.get("templates", {}).items():
            extracted_templates[f"{rel_path}:{k}"] = tinfo["text"]
            file_tmap[k] = tinfo["text"]
        if gguf_templates_by_file is not None:
            gguf_templates_by_file[rel_path] = file_tmap
        _merge(res)

    if suf == ".py":
        py_text = child.read_text(encoding="utf-8", errors="replace")
        hits = sorted({re.sub(r"\s+", "", h) for h in SUSPICIOUS_PY_RE.findall(py_text)})
        sev = "HIGH" if hits else "WARN"
        findings.append(
            AuditFinding(
                sev,
                "CUSTOM_PYTHON_IN_MODEL_DIR",
                str(child),
                (
                    f"Custom Python file in model dir "
                    f"({'suspicious calls: ' + ', '.join(hits) if hits else 'manual review required if trust_remote_code=True'})"
                ),
                {"suspicious_calls": hits},
            )
        )
    elif suf == ".jinja":
        # M7: every Jinja file is a chat-template surface (incl. `additional_chat_templates/*.jinja`)
        try:
            extracted_templates[rel_path] = child.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            findings.append(
                AuditFinding("HIGH", "TEMPLATE_READ_ERROR", str(child), f"Failed to read {fname}: {exc}")
            )
    elif suf == ".json":
        _audit_json_file(child, rel_path, fname, findings, extracted_templates)
    elif is_modelfile_name(fname):
        # v0.2: Ollama Modelfile (TEMPLATE feeds L2, SYSTEM/MESSAGE/ADAPTER/FROM/stop are audited here)
        try:
            mf_findings, mf_templates = audit_modelfile(child)
        except OSError as exc:
            findings.append(AuditFinding("HIGH", "FILE_READ_ERROR", str(child), f"Failed to read file: {exc}"))
            return
        findings.extend(mf_findings)
        for key, text in mf_templates.items():
            extracted_templates[f"{rel_path}:{key.split(':', 1)[1]}"] = text

    # H1: every file is classified by its CONTENT, the extension only says what the loader expects.
    try:
        kind = sniff_file_kind(child)
    except OSError as exc:
        findings.append(AuditFinding("HIGH", "FILE_READ_ERROR", str(child), f"Failed to read file: {exc}"))
        return

    text_surface = suf in (".py", ".jinja", ".json") or is_modelfile_name(fname)
    expected = _EXPECTED_KIND_BY_SUFFIX.get(suf)
    if text_surface:
        if kind not in _BINARY_MODEL_KINDS:
            return  # handled above as text
        expected = "text"
    if expected is not None and kind not in _COMPATIBLE_KINDS.get(expected, (expected,)):
        findings.append(
            AuditFinding(
                "WARN",
                "FILE_CONTENT_EXTENSION_MISMATCH",
                str(child),
                f"Extension {suf or '<none>'!r} suggests {expected}, but the content is {kind}; audited by content",
                {"extension": suf, "expected": expected, "content": kind},
            )
        )

    if kind == "gguf":
        _gguf()
    elif kind == "safetensors":
        _merge(audit_safetensors_file(child))
    elif kind == "pickle":
        _merge(audit_pickle_file(child))
    elif kind == "npy":
        _merge(audit_numpy_file(child))
    elif kind == "zip":
        try:
            prefixed = _zip_has_prefix(child)
        except OSError as exc:
            findings.append(AuditFinding("HIGH", "FILE_READ_ERROR", str(child), f"Failed to read file: {exc}"))
            return
        if prefixed:
            # Data before the first local header: torch.load and np.load read that prefix (as pickle)
            _merge(audit_pickle_file(child))
        elif suf in NUMPY_SUFFIXES or (suf not in PICKLE_SUFFIXES and suf != ".bin" and _zip_contains_npy(child)):
            _merge(audit_numpy_file(child))  # np.load opens any ZIP as NPZ, whatever the extension
        elif suf in PICKLE_SUFFIXES or suf == ".bin" or _zip_contains_pickle(child):
            _merge(audit_pickle_file(child))
        else:
            findings.append(
                AuditFinding(
                    "WARN",
                    "UNKNOWN_ARCHIVE_IN_MODEL_DIR",
                    str(child),
                    "ZIP archive without pickle members in model dir (manual review)",
                )
            )
    elif expected == "gguf":
        _gguf()  # not GGUF by content: the parser reports why (fail-closed)
    elif expected == "safetensors":
        _merge(audit_safetensors_file(child))
    elif expected == "pickle":
        _merge(audit_pickle_file(child))
    elif expected in ("npy", "npz"):
        _merge(audit_numpy_file(child))
    elif kind == "binary" and suf not in KNOWN_BENIGN_BINARY_SUFFIXES:
        findings.append(
            AuditFinding(
                "WARN",
                "UNKNOWN_BINARY_FILE",
                str(child),
                f"Unrecognized binary file (extension {suf or '<none>'!r}); not a known safe model format",
            )
        )


# Loader file and directory names whose case matters on case-sensitive file systems only (H2)
KNOWN_SURFACE_NAMES: Dict[str, str] = {
    n.lower(): n
    for n in (
        "tokenizer_config.json",
        "chat_template.json",
        "chat_template.jinja",
        "tokenizer.json",
        "generation_config.json",
        "processor_config.json",
        "preprocessor_config.json",
        "config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "model.safetensors.index.json",
        "additional_chat_templates",
    )
}


def _check_name_case(root: Path, filenames: List[str], dirnames: List[str], findings: List[AuditFinding]) -> None:
    """Report names that differ only in case (H2) and loader names in a non-canonical case.

    On macOS and Windows only one of two such files is visible to a loader, on Linux both exist; on
    case-insensitive file systems `Tokenizer_Config.json` is what `open("tokenizer_config.json")` reads.
    """
    groups: Dict[str, List[str]] = {}
    for name in list(filenames) + list(dirnames):
        groups.setdefault(name.lower(), []).append(name)
    collisions = {k: sorted(v) for k, v in groups.items() if len(v) > 1}
    if collisions:
        findings.append(
            AuditFinding(
                "WARN",
                "CASE_COLLIDING_NAMES",
                str(root),
                f"Names that differ only in case: {sorted(collisions.values())[:10]} (loaders on case-insensitive "
                "file systems see only one of them)",
                {"collisions": sorted(collisions.values())[:50]},
            )
        )
    for low, names in sorted(groups.items()):
        canonical = KNOWN_SURFACE_NAMES.get(low)
        if canonical is None:
            continue
        odd = [n for n in names if n != canonical]
        if odd:
            findings.append(
                AuditFinding(
                    "WARN",
                    "SURFACE_NAME_CASE_VARIANT",
                    str(root / odd[0]),
                    f"{odd} is a case variant of the loader name {canonical!r}; it is loaded on macOS/Windows "
                    f"but not on Linux (audited as {canonical!r})",
                    {"names": odd, "canonical": canonical},
                )
            )


def audit_model_container(target: Path) -> Dict[str, Any]:
    """Run full L1 container audit on a single model file or model directory."""
    t0 = time.monotonic()
    original = Path(target)
    resolved = original.resolve()
    findings: List[AuditFinding] = []
    files_audited: List[Dict[str, Any]] = []
    extracted_templates: Dict[str, str] = {}
    gguf_templates_by_file: Dict[str, Dict[str, str]] = {}

    _LOG.info("audit_model_container", "Starting L1 container audit", target=str(resolved))

    if resolved.is_file():
        # Use the user-facing name for type hints (HF cache blobs have hash names without suffix)
        type_suffix = original.suffix or resolved.suffix
        _audit_one_file(
            resolved, original.name, type_suffix, findings, files_audited, extracted_templates, None
        )
        if not findings and not files_audited and not extracted_templates:
            findings.append(
                AuditFinding(
                    "WARN",
                    "UNSUPPORTED_FILE_FORMAT",
                    str(resolved),
                    f"Unsupported file extension: {type_suffix.lower() or '<none>'}",
                )
            )
    elif resolved.is_dir():
        blobs_root = _hf_cache_blobs_root(resolved)
        allowed_roots = [resolved] + ([blobs_root] if blobs_root is not None else [])

        for dirpath, dirnames, filenames in os.walk(resolved, followlinks=False):
            root_path = Path(dirpath)
            # Exclude VCS / Python bytecode caches; inspect everything else (including adapters/)
            pruned_dirs: List[str] = []
            for dname in sorted(dirnames):
                if dname in SKIPPED_DIR_NAMES:
                    continue
                dpath = root_path / dname
                if dpath.is_symlink():
                    link_target = dpath.resolve(strict=False)
                    if not _is_within(link_target, resolved):
                        findings.append(
                            AuditFinding(
                                "HIGH",
                                "SYMLINK_PATH_ESCAPE",
                                str(dpath),
                                f"Directory symlink escapes model root: {dpath} -> {link_target}",
                                {"link": str(dpath), "target": str(link_target)},
                            )
                        )
                    continue
                pruned_dirs.append(dname)
            dirnames[:] = pruned_dirs
            _check_name_case(root_path, filenames, dirnames, findings)

            for fname in sorted(filenames):
                child = root_path / fname
                if child.is_symlink():
                    link_target = child.resolve(strict=False)
                    if not any(_is_within(link_target, r) for r in allowed_roots):
                        findings.append(
                            AuditFinding(
                                "HIGH",
                                "SYMLINK_PATH_ESCAPE",
                                str(child),
                                f"File symlink escapes model root: {child} -> {link_target}",
                                {"link": str(child), "target": str(link_target)},
                            )
                        )
                        continue
                if not child.is_file():
                    if child.is_symlink():
                        findings.append(
                            AuditFinding(
                                "HIGH",
                                "BROKEN_SYMLINK",
                                str(child),
                                f"Dangling symlink in model dir: {child}",
                            )
                        )
                    continue

                rel_path = child.relative_to(resolved).as_posix()
                _audit_one_file(
                    child,
                    rel_path,
                    child.suffix,
                    findings,
                    files_audited,
                    extracted_templates,
                    gguf_templates_by_file,
                )

        # Cross-GGUF template consistency check inside the directory
        findings.extend(_detect_template_mismatches(gguf_templates_by_file, str(resolved)))
    else:
        findings.append(AuditFinding("CRITICAL", "TARGET_NOT_FOUND", str(resolved), f"Path does not exist: {resolved}"))

    severities = {f.severity for f in findings}
    if "CRITICAL" in severities or "HIGH" in severities:
        status = "BLOCKED"
    elif "WARN" in severities:
        status = "REVIEW"
    else:
        status = "PASS"

    _LOG.info(
        "audit_model_container",
        "Completed L1 container audit",
        target=str(resolved),
        status=status,
        files_audited_count=len(files_audited),
        findings_count=len(findings),
        duration_ms=round((time.monotonic() - t0) * 1000.0, 2),
    )

    return {
        "layer": "L1_CONTAINER",
        "target": str(resolved),
        "status": status,
        "files_audited_count": len(files_audited),
        "files_audited": files_audited,
        "extracted_templates": extracted_templates,
        "findings": [f.to_dict() for f in findings],
    }
