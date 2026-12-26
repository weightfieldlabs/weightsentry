#!/usr/bin/env python3
"""
test_ggml_types.py – Tests for GGML tensor type table, exact EOF checks, and fail-closed unknown types.

Created: 2026-12-25
Last updated: 2026-12-25
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import List, Tuple

import pytest

from weightsentry.container import (
    _GGML_TYPE_INFO,
    audit_gguf_file,
    audit_model_container,
    compute_gguf_expected_eof,
)
from weightsentry.remote import _remote_eof_findings, parse_gguf_header_bytes


def _pack_gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _build_typed_gguf(
    tensors: List[Tuple[str, int, int, int]],
    *,
    alignment: int = 32,
    payload: bytes = b"",
    eof_overlay: bytes = b"",
    pad_final: bool = True,
) -> bytes:
    """Build a minimal v3 GGUF file from (name, n_elems, ggml_type, offset) specs."""
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, len(tensors), 0)
    for name, n_elems, ggml_type, offset in tensors:
        buf += _pack_gguf_str(name)
        buf += struct.pack("<I", 1)
        buf += struct.pack("<Q", n_elems)
        buf += struct.pack("<IQ", ggml_type, offset)
    rem = len(buf) % alignment
    if rem:
        buf += b"\x00" * (alignment - rem)
    buf += payload
    if pad_final:
        tail_rem = len(payload) % alignment
        if tail_rem:
            buf += b"\x00" * (alignment - tail_rem)
    buf += eof_overlay
    return bytes(buf)


def _tensor_nbytes(n_elems: int, ggml_type: int) -> int:
    blck, bpb = _GGML_TYPE_INFO[ggml_type]
    return ((n_elems + blck - 1) // blck) * bpb


def _codes(result: dict) -> set[str]:
    return {f["code"] for f in result.get("findings", [])}


# ---------------------------------------------------------------------------
# Type 42 (Q2_0) and newly synced / corrected GGML types
# ---------------------------------------------------------------------------


def test_type_42_q2_0_exact_eof_passes_local_and_remote(tmp_path: Path) -> None:
    """GGML type 42 (Q2_0: 64 elems / 18 bytes) gets an exact EOF check with no unknown-type finding."""
    n_elems = 128  # 2 blocks -> 36 bytes, padded to 64 bytes at alignment=32
    raw_len = _tensor_nbytes(n_elems, 42)
    assert raw_len == 36
    payload = bytes((i * 13 + 7) % 251 for i in range(raw_len))
    data = _build_typed_gguf([("blk.0.attn_q.weight", n_elems, 42, 0)], payload=payload)

    path = tmp_path / "type42.gguf"
    path.write_bytes(data)

    local_info = audit_gguf_file(path)
    assert "GGUF_UNKNOWN_TENSOR_TYPE" not in _codes(local_info)
    assert local_info["expected_eof"] == len(data)
    assert local_info["tail_bytes"] == 0
    assert local_info["findings"] == []

    container_res = audit_model_container(path)
    assert container_res["status"] == "PASS"
    assert "GGUF_UNKNOWN_TENSOR_TYPE" not in _codes(container_res)

    header = parse_gguf_header_bytes(data, source_name="type42.gguf")
    assert header["unknown_ggml_types"] == []
    assert header["expected_eof"] == len(data)
    assert _remote_eof_findings(header, len(data), "type42.gguf") == []


def test_type_42_appended_bytes_detected_local_and_remote(tmp_path: Path) -> None:
    """Appended bytes after a type-42 tensor are caught as an EOF overlay."""
    n_elems = 64  # 1 block -> 18 bytes, aligned to 32 bytes
    payload = b"\x11" * _tensor_nbytes(n_elems, 42)
    overlay = b"SECRET_TAIL_PAYLOAD_123456"
    data = _build_typed_gguf(
        [("blk.0.ffn_down.weight", n_elems, 42, 0)],
        payload=payload,
        eof_overlay=overlay,
    )

    path = tmp_path / "type42_overlay.gguf"
    path.write_bytes(data)

    container_res = audit_model_container(path)
    assert container_res["status"] == "BLOCKED"
    codes = _codes(container_res)
    assert "GGUF_EOF_TAIL_OVERLAY" in codes
    assert "GGUF_UNKNOWN_TENSOR_TYPE" not in codes

    header = parse_gguf_header_bytes(data, source_name="type42_overlay.gguf")
    remote_findings = _remote_eof_findings(header, len(data), "type42_overlay.gguf")
    assert {f.code for f in remote_findings} == {"REMOTE_GGUF_EOF_OVERLAY"}


def test_type_42_truncated_tensor_data_detected(tmp_path: Path) -> None:
    """Shortening a type-42 tensor payload by even 1 byte is flagged as truncated."""
    n_elems = 128  # 36 bytes required
    short_payload = b"\x22" * (_tensor_nbytes(n_elems, 42) - 1)
    data = _build_typed_gguf(
        [("blk.0.ffn_up.weight", n_elems, 42, 0)],
        payload=short_payload,
        pad_final=False,
    )
    path = tmp_path / "type42_trunc.gguf"
    path.write_bytes(data)

    container_res = audit_model_container(path)
    assert container_res["status"] == "BLOCKED"
    assert "GGUF_TRUNCATED_TENSOR_DATA" in _codes(container_res)

    header = parse_gguf_header_bytes(data, source_name="type42_trunc.gguf")
    remote_findings = _remote_eof_findings(header, len(data), "type42_trunc.gguf")
    assert {f.code for f in remote_findings} == {"REMOTE_GGUF_TRUNCATED"}


@pytest.mark.parametrize(
    ("ggml_type", "n_elems", "expected_bytes"),
    [
        (16, 256, 66),   # IQ2_XXS (corrected from 54)
        (17, 256, 74),   # IQ2_XS (corrected from 66)
        (40, 64, 36),    # NVFP4
        (41, 128, 18),   # Q1_0
        (42, 64, 18),    # Q2_0
        (43, 64, 64),    # F8_E4M3
        (143, 128, 28),  # PTQ1_0
    ],
)
def test_newly_synced_and_fixed_types_exact_eof_and_overlay(
    tmp_path: Path,
    ggml_type: int,
    n_elems: int,
    expected_bytes: int,
) -> None:
    """Every newly added and size-corrected GGML type passes exact EOF and flags overlays."""
    assert _tensor_nbytes(n_elems, ggml_type) == expected_bytes
    payload = b"\x33" * expected_bytes

    ok_bytes = _build_typed_gguf([("w", n_elems, ggml_type, 0)], payload=payload)
    ok_path = tmp_path / f"type_{ggml_type}_ok.gguf"
    ok_path.write_bytes(ok_bytes)
    res_ok = audit_model_container(ok_path)
    assert res_ok["status"] == "PASS"
    assert "GGUF_UNKNOWN_TENSOR_TYPE" not in _codes(res_ok)

    bad_bytes = _build_typed_gguf(
        [("w", n_elems, ggml_type, 0)],
        payload=payload,
        eof_overlay=b"\xde\xad\xbe\xef",
    )
    bad_path = tmp_path / f"type_{ggml_type}_bad.gguf"
    bad_path.write_bytes(bad_bytes)
    res_bad = audit_model_container(bad_path)
    assert res_bad["status"] == "BLOCKED"
    assert "GGUF_EOF_TAIL_OVERLAY" in _codes(res_bad)


# ---------------------------------------------------------------------------
# Fail-closed checks for unknown and removed/placeholder GGML type IDs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_type", [4, 5, 31, 32, 33, 36, 37, 38, 44, 142, 144, 250])
def test_unknown_and_removed_types_fail_closed(tmp_path: Path, bad_type: int) -> None:
    """Removed llama.cpp slots and truly unknown type IDs stay BLOCKED with GGUF_UNKNOWN_TENSOR_TYPE."""
    assert bad_type not in _GGML_TYPE_INFO

    data = _build_typed_gguf([("blk.0.mystery", 64, bad_type, 0)], payload=b"\x00" * 64)
    path = tmp_path / f"unknown_{bad_type}.gguf"
    path.write_bytes(data)

    res = audit_model_container(path)
    assert res["status"] == "BLOCKED"
    assert "GGUF_UNKNOWN_TENSOR_TYPE" in _codes(res)

    header = parse_gguf_header_bytes(data, source_name=path.name)
    assert header["expected_eof"] is None
    assert header["unknown_ggml_types"] == [bad_type]
    remote_findings = _remote_eof_findings(header, len(data), path.name)
    assert {f.code for f in remote_findings} == {"GGUF_UNKNOWN_TENSOR_TYPE"}


def test_unknown_type_before_higher_offset_known_tensor_still_fails_closed(tmp_path: Path) -> None:
    """An unknown tensor anywhere in the table must fail closed, even when not the highest offset."""
    # Put a known F32 tensor at offset 64 first, then an unknown type-250 tensor at offset 0.
    data = _build_typed_gguf(
        [
            ("blk.0.known", 16, 0, 64),
            ("blk.0.unknown", 16, 250, 0),
        ],
        payload=b"\x00" * 128,
    )
    path = tmp_path / "reordered_unknown.gguf"
    path.write_bytes(data)

    res = audit_model_container(path)
    assert res["status"] == "BLOCKED"
    assert "GGUF_UNKNOWN_TENSOR_TYPE" in _codes(res)

    eof = compute_gguf_expected_eof([(16, 0, 64), (16, 250, 0)], data_start=128, alignment=32)
    assert eof["expected_eof"] is None
    assert eof["unknown_types"] == [250]


# ---------------------------------------------------------------------------
# Table sanity & cross-check against installed gguf package
# ---------------------------------------------------------------------------


def test_ggml_type_table_sanity() -> None:
    """Every entry in _GGML_TYPE_INFO has positive integer (block_elements, bytes_per_block)."""
    assert len(_GGML_TYPE_INFO) >= 37
    for tid, entry in _GGML_TYPE_INFO.items():
        assert isinstance(tid, int) and tid >= 0
        assert isinstance(entry, tuple) and len(entry) == 2
        blck, bpb = entry
        assert isinstance(blck, int) and blck > 0
        assert isinstance(bpb, int) and bpb > 0

    # Removed llama.cpp enum slots must never be present in the active table
    for removed in (4, 5, 31, 32, 33, 36, 37, 38):
        assert removed not in _GGML_TYPE_INFO


@pytest.mark.parametrize(
    ("ggml_type", "type_name", "block_elements", "bytes_per_block"),
    [
        # Source: llama.cpp commit 5090ef2882aa8c665218b633b840ef48afd186c0 (gguf-py/gguf/constants.py)
        (9, "Q8_1", 32, 2 + 2 + 32),                  # d (fp16) + s (fp16) + 32 int8 quants
        (16, "IQ2_XXS", 256, 2 + 256 // 4),           # d (fp16) + QK_K/4 packed grid/sign bytes
        (17, "IQ2_XS", 256, 2 + 256 // 4 + 256 // 32),  # d (fp16) + QK_K/4 qs + QK_K/32 scales
        (40, "NVFP4", 64, 4 + 32),                    # 4-byte E4M3 sub-block scales + 64 * 4-bit weights
        (41, "Q1_0", 128, 2 + 16),                    # d (fp16) + 128 * 1-bit weights
        (42, "Q2_0", 64, 2 + 16),                     # d (fp16) + 64 * 2-bit weights
        (43, "F8_E4M3", 1, 1),                        # scalar 1-byte FP8 E4M3
        (143, "PTQ1_0", 128, 2 + 24 + 2),             # d (fp16) + 24-byte packed weights + 2-byte aux
    ],
)
def test_ggml_type_byte_derivations(
    ggml_type: int,
    type_name: str,
    block_elements: int,
    bytes_per_block: int,
) -> None:
    """Verify per-field byte derivations for synced/fixed GGML block types."""
    assert _GGML_TYPE_INFO[ggml_type] == (block_elements, bytes_per_block), (
        f"GGML type {ggml_type} ({type_name}) expected {(block_elements, bytes_per_block)}, "
        f"got {_GGML_TYPE_INFO.get(ggml_type)}"
    )


def test_ggml_type_table_agrees_with_gguf_package() -> None:
    """Cross-check _GGML_TYPE_INFO against gguf.constants.GGML_QUANT_SIZES where both know a type.

    Known upstream discrepancy: gguf<=0.19.0 lists Q8_1 (9) as (32, 40) from the legacy float-scale
    struct, whereas llama.cpp ggml-common.h (block_q8_1) and current llama.cpp gguf-py use half
    scales -> (32, 36). Every other shared type must match identically.
    """
    gguf_constants = pytest.importorskip("gguf.constants")
    quant_sizes = {int(k): v for k, v in gguf_constants.GGML_QUANT_SIZES.items()}

    shared = sorted(set(_GGML_TYPE_INFO) & set(quant_sizes))
    assert len(shared) >= 30
    for tid in shared:
        if tid == 9:  # Q8_1: llama.cpp block_q8_1 is 2*sizeof(ggml_half) + 32 = 36 bytes
            assert _GGML_TYPE_INFO[tid] == (32, 36)
            assert quant_sizes[tid] in ((32, 36), (32, 40))
            continue
        assert _GGML_TYPE_INFO[tid] == quant_sizes[tid], (
            f"GGML type {tid} mismatch: container={_GGML_TYPE_INFO[tid]} vs gguf={quant_sizes[tid]}"
        )
