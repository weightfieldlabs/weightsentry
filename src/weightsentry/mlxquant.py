#!/usr/bin/env python3
"""
File: src/weightsentry/mlxquant.py
Description: Pure-numpy affine dequantization for MLX-quantized safetensors weights (uint32 packed words
             with companion `.scales` and `.biases` tensors), streamed in row blocks so memory stays
             bounded. Supports MLX affine bit widths (2, 3, 4, 5, 6, 8) and group sizes (32, 64, 128);
             non-affine modes (e.g. mxfp4, mxfp8, nvfp4) and unsupported bit widths fail closed.

             Optional dependency: numpy (imported lazily so the core package stays dependency-free).
Created: 2026-12-25
Last updated: 2026-12-25
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterator, Optional, Tuple

SUPPORTED_BITS = frozenset({2, 3, 4, 5, 6, 8})
SUPPORTED_GROUP_SIZES = frozenset({32, 64, 128})
SUPPORTED_MODES = frozenset({"affine"})

_FLOAT_DTYPES: Dict[str, Tuple[str, int]] = {
    "F32": ("<f4", 4),
    "F16": ("<f2", 2),
    "BF16": ("<u2", 2),
    "F64": ("<f8", 8),
}


class MlxQuantError(ValueError):
    """Unsupported or inconsistent MLX quantization parameters or tensor shapes."""


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def validate_params(bits: Any, group_size: Any, mode: Any = "affine") -> Tuple[int, int, str]:
    """Validate MLX quantization parameters; raise MlxQuantError on any unsupported mode, bits, or group size."""
    if not isinstance(mode, str) or mode not in SUPPORTED_MODES:
        raise MlxQuantError(f"unsupported MLX quantization mode {mode!r} (only 'affine' is supported)")
    if not _is_int(bits) or bits not in SUPPORTED_BITS:
        raise MlxQuantError(f"unsupported MLX bit width {bits!r} (supported: {sorted(SUPPORTED_BITS)})")
    if not _is_int(group_size) or group_size not in SUPPORTED_GROUP_SIZES:
        raise MlxQuantError(
            f"unsupported MLX group_size {group_size!r} (supported: {sorted(SUPPORTED_GROUP_SIZES)})"
        )
    return int(bits), int(group_size), mode


def extract_quant_config(cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Return the MLX quantization dictionary from a model's config.json, or None if absent.
    Checks top-level `quantization`, then `text_config.quantization`, then `quantization_config`
    (only if it does not carry a foreign `quant_method` such as gptq/awq/bitsandbytes).
    """
    if not isinstance(cfg, dict):
        return None
    qcfg = cfg.get("quantization")
    if isinstance(qcfg, dict):
        return qcfg
    tcfg = cfg.get("text_config")
    if isinstance(tcfg, dict) and isinstance(tcfg.get("quantization"), dict):
        return tcfg["quantization"]
    qc = cfg.get("quantization_config")
    if isinstance(qc, dict):
        qmethod = qc.get("quant_method")
        if qmethod in (None, "mlx", "affine") and ("bits" in qc or "group_size" in qc or "mode" in qc):
            return qc
    return None


def resolve_quant_params(qcfg: Dict[str, Any], tensor_name: str) -> Tuple[int, int, str]:
    """
    Resolve `(bits, group_size, mode)` for `tensor_name` from a config.json `quantization` block,
    respecting per-module overrides keyed by the module path (tensor name without `.weight`).
    Raises MlxQuantError if the override disables quantization or parameters are unsupported.
    """
    if not isinstance(qcfg, dict):
        raise MlxQuantError("missing quantization configuration")
    mod = tensor_name[:-7] if tensor_name.endswith(".weight") else tensor_name
    bits = qcfg.get("bits")
    group_size = qcfg.get("group_size")
    mode = qcfg.get("mode", "affine")

    if mod in qcfg:
        override = qcfg[mod]
        if override is False:
            raise MlxQuantError(f"{tensor_name}: quantization disabled in config override for uint32 tensor")
        if not isinstance(override, dict):
            raise MlxQuantError(f"{tensor_name}: invalid quantization override {override!r}")
        if "bits" in override:
            bits = override["bits"]
        if "group_size" in override:
            group_size = override["group_size"]
        if "mode" in override:
            mode = override["mode"]

    return validate_params(bits, group_size, mode)


def logical_shape(
    packed_shape: Tuple[int, ...],
    scales_shape: Tuple[int, ...],
    biases_shape: Tuple[int, ...],
    bits: int,
    group_size: int,
    mode: str = "affine",
) -> Tuple[int, ...]:
    """
    Compute and validate the unpacked logical shape of an MLX affine-quantized tensor.
    Raises MlxQuantError if shapes are inconsistent with `bits` and `group_size`.
    """
    bits, group_size, _ = validate_params(bits, group_size, mode)
    if len(packed_shape) < 2:
        raise MlxQuantError(f"packed weight must be at least 2-D, got shape {packed_shape}")
    if scales_shape != biases_shape:
        raise MlxQuantError(f"scales shape {scales_shape} does not match biases shape {biases_shape}")
    if len(scales_shape) != len(packed_shape) or packed_shape[:-1] != scales_shape[:-1]:
        raise MlxQuantError(
            f"packed shape {packed_shape} incompatible with scales shape {scales_shape}"
        )
    if any(d <= 0 for d in packed_shape) or scales_shape[-1] <= 0:
        raise MlxQuantError(f"non-positive dimension in packed={packed_shape} scales={scales_shape}")

    w_packed = packed_shape[-1]
    n_groups = scales_shape[-1]
    cols = n_groups * group_size
    if (cols * bits) % 32 != 0 or (cols * bits) // 32 != w_packed:
        raise MlxQuantError(
            f"packed last dim {w_packed} does not match {cols} elements at {bits} bits "
            f"(group_size={group_size}, groups={n_groups})"
        )
    return packed_shape[:-1] + (cols,)


def unpack_bits(words_u32: Any, bits: int) -> Any:
    """
    Unpack little-endian `bits`-wide unsigned integers from uint32 words of shape `(..., W)`
    into an integer array of shape `(..., (W * 32) // bits)`.
    """
    import numpy as np

    if not _is_int(bits) or bits not in SUPPORTED_BITS:
        raise MlxQuantError(f"unsupported MLX bit width {bits!r}")
    arr = np.ascontiguousarray(words_u32, dtype="<u4")
    if arr.ndim < 1 or arr.shape[-1] == 0:
        raise MlxQuantError(f"invalid packed uint32 shape {arr.shape}")
    n_words = arr.shape[-1]
    total_bits = n_words * 32
    if total_bits % bits != 0:
        raise MlxQuantError(f"{total_bits} packed bits not divisible by {bits}")
    cols = total_bits // bits
    raw_bytes = arr.view(np.uint8).reshape(-1, n_words * 4)

    if bits == 8:
        out = raw_bytes
    elif bits in (2, 4):
        shifts = np.arange(0, 8, bits, dtype=np.uint8)
        mask = np.uint8((1 << bits) - 1)
        out = ((raw_bytes[:, :, None] >> shifts[None, None, :]) & mask).reshape(-1, cols)
    else:
        # 3, 5, 6 bits cross byte/word boundaries: unpack little-endian bitstream.
        bit_arr = np.unpackbits(raw_bytes, axis=-1, bitorder="little").reshape(-1, cols, bits)
        weights = (1 << np.arange(bits, dtype=np.uint8))
        out = (bit_arr * weights).sum(axis=-1, dtype=np.uint16)

    return out.reshape(*arr.shape[:-1], cols)


def _slice_to_float32(flat_view: Any, dtype: str, r0: int, r1: int) -> Any:
    import numpy as np

    chunk = flat_view[r0:r1]
    if dtype == "BF16":
        return (chunk.astype(np.uint32) << 16).view(np.float32)
    return chunk.astype(np.float32)


def dequantize_block(
    q_u32_rows: Any,
    scales_f32_rows: Any,
    biases_f32_rows: Any,
    *,
    bits: int,
    group_size: int,
    mode: str = "affine",
) -> Any:
    """
    Dequantize a 2-D row block: `q_u32_rows` [R, W] uint32, `scales_f32_rows` [R, G] float32,
    `biases_f32_rows` [R, G] float32 -> float32 array [R, G * group_size].
    """
    import numpy as np

    bits, group_size, _ = validate_params(bits, group_size, mode)
    q = unpack_bits(q_u32_rows, bits).astype(np.float32)
    rows, n_groups = scales_f32_rows.shape
    cols = n_groups * group_size
    if q.shape != (rows, cols) or biases_f32_rows.shape != (rows, n_groups):
        raise MlxQuantError(
            f"block shape mismatch: unpacked={q.shape} scales={scales_f32_rows.shape} "
            f"biases={biases_f32_rows.shape}"
        )
    s = np.asarray(scales_f32_rows, dtype=np.float32)
    b = np.asarray(biases_f32_rows, dtype=np.float32)
    out = q.reshape(rows, n_groups, group_size) * s[:, :, None] + b[:, :, None]
    return out.reshape(rows, cols)


def dequantize(
    q_u32: Any,
    scales: Any,
    biases: Any,
    *,
    bits: int,
    group_size: int,
    mode: str = "affine",
) -> Any:
    """Dequantize a whole MLX affine-quantized numpy array (2-D or higher) into float32."""
    import numpy as np

    q_arr = np.asarray(q_u32, dtype="<u4")
    s_arr = np.asarray(scales, dtype=np.float32)
    b_arr = np.asarray(biases, dtype=np.float32)
    lshape = logical_shape(q_arr.shape, s_arr.shape, b_arr.shape, bits, group_size, mode)
    rows = int(math.prod(q_arr.shape[:-1]))
    out = dequantize_block(
        q_arr.reshape(rows, q_arr.shape[-1]),
        s_arr.reshape(rows, s_arr.shape[-1]),
        b_arr.reshape(rows, b_arr.shape[-1]),
        bits=bits,
        group_size=group_size,
        mode=mode,
    )
    return out.reshape(lshape)


def _raw_views(
    weight_buf: bytes,
    scales_buf: bytes,
    biases_buf: bytes,
    *,
    packed_shape: Tuple[int, ...],
    scales_shape: Tuple[int, ...],
    biases_shape: Tuple[int, ...],
    scales_dtype: str,
    biases_dtype: str,
    bits: int,
    group_size: int,
    mode: str = "affine",
) -> Tuple[Any, Any, Any, int]:
    import numpy as np

    logical_shape(packed_shape, scales_shape, biases_shape, bits, group_size, mode)
    if scales_dtype not in _FLOAT_DTYPES:
        raise MlxQuantError(f"unsupported scales dtype {scales_dtype!r}")
    if biases_dtype not in _FLOAT_DTYPES:
        raise MlxQuantError(f"unsupported biases dtype {biases_dtype!r}")

    rows = int(math.prod(packed_shape[:-1]))
    w_packed = packed_shape[-1]
    n_groups = scales_shape[-1]
    s_np, s_item = _FLOAT_DTYPES[scales_dtype]
    b_np, b_item = _FLOAT_DTYPES[biases_dtype]

    if len(weight_buf) != rows * w_packed * 4:
        raise MlxQuantError(
            f"weight buffer size {len(weight_buf)} does not match shape {packed_shape}"
        )
    if len(scales_buf) != rows * n_groups * s_item:
        raise MlxQuantError(
            f"scales buffer size {len(scales_buf)} does not match shape {scales_shape} ({scales_dtype})"
        )
    if len(biases_buf) != rows * n_groups * b_item:
        raise MlxQuantError(
            f"biases buffer size {len(biases_buf)} does not match shape {biases_shape} ({biases_dtype})"
        )

    q_view = np.frombuffer(weight_buf, dtype="<u4").reshape(rows, w_packed)
    s_view = np.frombuffer(scales_buf, dtype=s_np).reshape(rows, n_groups)
    b_view = np.frombuffer(biases_buf, dtype=b_np).reshape(rows, n_groups)
    return q_view, s_view, b_view, rows


def dequantize_row_slice(
    weight_buf: bytes,
    scales_buf: bytes,
    biases_buf: bytes,
    *,
    packed_shape: Tuple[int, ...],
    scales_shape: Tuple[int, ...],
    biases_shape: Tuple[int, ...],
    scales_dtype: str,
    biases_dtype: str,
    bits: int,
    group_size: int,
    r0: int,
    r1: int,
    mode: str = "affine",
) -> Any:
    """Dequantize a contiguous flat-row slice `[r0:r1]` directly from raw safetensors buffers."""
    q_view, s_view, b_view, rows = _raw_views(
        weight_buf,
        scales_buf,
        biases_buf,
        packed_shape=packed_shape,
        scales_shape=scales_shape,
        biases_shape=biases_shape,
        scales_dtype=scales_dtype,
        biases_dtype=biases_dtype,
        bits=bits,
        group_size=group_size,
        mode=mode,
    )
    if r0 < 0 or r1 < r0 or r1 > rows:
        raise MlxQuantError(f"row slice [{r0}:{r1}] out of range for {rows} rows")
    s_f32 = _slice_to_float32(s_view, scales_dtype, r0, r1)
    b_f32 = _slice_to_float32(b_view, biases_dtype, r0, r1)
    return dequantize_block(q_view[r0:r1], s_f32, b_f32, bits=bits, group_size=group_size, mode=mode)


def dequantize_rows(
    weight_buf: bytes,
    scales_buf: bytes,
    biases_buf: bytes,
    *,
    packed_shape: Tuple[int, ...],
    scales_shape: Tuple[int, ...],
    biases_shape: Tuple[int, ...],
    scales_dtype: str,
    biases_dtype: str,
    bits: int,
    group_size: int,
    mode: str = "affine",
    block: int = 512,
) -> Iterator[Any]:
    """
    Stream float32 row blocks `[<=block, cols]` from raw safetensors buffers of an MLX
    affine-quantized tensor, unpacking only one block at a time.
    """
    if block <= 0:
        raise MlxQuantError(f"block size must be positive, got {block}")
    q_view, s_view, b_view, rows = _raw_views(
        weight_buf,
        scales_buf,
        biases_buf,
        packed_shape=packed_shape,
        scales_shape=scales_shape,
        biases_shape=biases_shape,
        scales_dtype=scales_dtype,
        biases_dtype=biases_dtype,
        bits=bits,
        group_size=group_size,
        mode=mode,
    )

    def _gen() -> Iterator[Any]:
        for r0 in range(0, rows, block):
            r1 = min(rows, r0 + block)
            s_f32 = _slice_to_float32(s_view, scales_dtype, r0, r1)
            b_f32 = _slice_to_float32(b_view, biases_dtype, r0, r1)
            yield dequantize_block(
                q_view[r0:r1], s_f32, b_f32, bits=bits, group_size=group_size, mode=mode
            )

    return _gen()
