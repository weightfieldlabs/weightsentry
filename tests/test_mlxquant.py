#!/usr/bin/env python3
"""
test_mlxquant.py – Pure-numpy MLX affine dequantization vs mlx.core.dequantize.

Verifies bit-unpacking and affine dequantization across supported bit widths (2, 3, 4, 5, 6, 8)
and group sizes (32, 64, 128), row-block streaming, config overrides, and fail-closed errors
on unsupported bit widths, modes, group sizes, and malformed shapes.

Created: 2026-12-25
Last updated: 2026-12-25
"""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from weightsentry import mlxquant  # noqa: E402


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_dequant_matches_mlx_core_f32(bits: int, group_size: int) -> None:
    mx = pytest.importorskip("mlx.core")

    rng = np.random.default_rng(bits * 1000 + group_size)
    w = rng.normal(0.0, 0.5, (5, 256)).astype(np.float32)
    q_mx, s_mx, b_mx = mx.quantize(mx.array(w), group_size=group_size, bits=bits, mode="affine")
    dq_mx = np.array(
        mx.dequantize(q_mx, s_mx, b_mx, group_size=group_size, bits=bits, mode="affine")
    )

    q_np = np.array(q_mx)
    s_np = np.array(s_mx)
    b_np = np.array(b_mx)
    dq_np = mlxquant.dequantize(q_np, s_np, b_np, bits=bits, group_size=group_size)

    assert dq_np.dtype == np.float32
    assert dq_np.shape == w.shape
    np.testing.assert_allclose(dq_np, dq_mx, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8])
@pytest.mark.parametrize("scale_dtype", ["F16", "BF16"])
def test_dequant_rows_streaming_3d_matches_mlx(bits: int, scale_dtype: str) -> None:
    mx = pytest.importorskip("mlx.core")

    group_size = 64
    rng = np.random.default_rng(77 + bits)
    w = rng.normal(0.0, 0.5, (3, 7, 128)).astype(np.float32)
    mx_dt = mx.float16 if scale_dtype == "F16" else mx.bfloat16
    q_mx, s_mx, b_mx = mx.quantize(
        mx.array(w).astype(mx_dt), group_size=group_size, bits=bits, mode="affine"
    )
    dq_mx = np.array(
        mx.dequantize(q_mx, s_mx, b_mx, group_size=group_size, bits=bits, mode="affine").astype(
            mx.float32
        )
    )

    q_np = np.array(q_mx, dtype="<u4")
    s_f32 = np.array(s_mx.astype(mx.float32))
    b_f32 = np.array(b_mx.astype(mx.float32))
    if scale_dtype == "BF16":
        s_buf = (s_f32.view(np.uint32) >> 16).astype("<u2").tobytes()
        b_buf = (b_f32.view(np.uint32) >> 16).astype("<u2").tobytes()
        atol = 1e-2
    else:
        s_buf = s_f32.astype("<f2").tobytes()
        b_buf = b_f32.astype("<f2").tobytes()
        atol = 2e-3

    # block=5 straddles the expert boundary (7 rows per expert)
    blocks = list(
        mlxquant.dequantize_rows(
            q_np.tobytes(),
            s_buf,
            b_buf,
            packed_shape=q_np.shape,
            scales_shape=s_f32.shape,
            biases_shape=b_f32.shape,
            scales_dtype=scale_dtype,
            biases_dtype=scale_dtype,
            bits=bits,
            group_size=group_size,
            block=5,
        )
    )
    assert [len(blk) for blk in blocks] == [5, 5, 5, 5, 1]
    reconstructed = np.concatenate(blocks, axis=0).reshape(3, 7, 128)
    np.testing.assert_allclose(reconstructed, dq_mx, rtol=1e-2, atol=atol)


@pytest.mark.parametrize("bad_bits", [0, 1, 7, 9, 16, True, "4"])
def test_unsupported_bits_raises(bad_bits: object) -> None:
    with pytest.raises(mlxquant.MlxQuantError, match="bit width"):
        mlxquant.validate_params(bad_bits, 64, "affine")


@pytest.mark.parametrize("bad_mode", ["mxfp4", "mxfp8", "nvfp4", "gptq", "", None])
def test_unsupported_mode_raises(bad_mode: object) -> None:
    with pytest.raises(mlxquant.MlxQuantError, match="mode"):
        mlxquant.validate_params(4, 64, bad_mode)


@pytest.mark.parametrize("bad_gs", [0, 16, 48, 256, False])
def test_unsupported_group_size_raises(bad_gs: object) -> None:
    with pytest.raises(mlxquant.MlxQuantError, match="group_size"):
        mlxquant.validate_params(4, bad_gs, "affine")


def test_logical_shape_validation() -> None:
    assert mlxquant.logical_shape((128, 768, 256), (128, 768, 32), (128, 768, 32), 4, 64) == (
        128,
        768,
        2048,
    )
    assert mlxquant.logical_shape((4, 12), (4, 4), (4, 4), 3, 32) == (4, 128)
    with pytest.raises(mlxquant.MlxQuantError, match="does not match"):
        mlxquant.logical_shape((4, 15), (4, 4), (4, 4), 4, 32)
    with pytest.raises(mlxquant.MlxQuantError, match="biases shape"):
        mlxquant.logical_shape((4, 16), (4, 4), (4, 2), 4, 32)
    with pytest.raises(mlxquant.MlxQuantError, match="2-D"):
        mlxquant.logical_shape((16,), (4,), (4,), 4, 32)


def test_resolve_quant_params_and_overrides() -> None:
    cfg = {
        "quantization": {
            "group_size": 64,
            "bits": 4,
            "model.layers.0.mlp.gate": {"bits": 8, "group_size": 32},
            "model.layers.0.mlp.down_proj": {"bits": 6},
            "model.layers.1.mlp.gate": False,
            "model.layers.2.mlp.gate": {"mode": "mxfp4"},
        }
    }
    qcfg = mlxquant.extract_quant_config(cfg)
    assert qcfg is not None
    assert mlxquant.resolve_quant_params(qcfg, "model.layers.0.mlp.up_proj.weight") == (4, 64, "affine")
    assert mlxquant.resolve_quant_params(qcfg, "model.layers.0.mlp.gate.weight") == (8, 32, "affine")
    assert mlxquant.resolve_quant_params(qcfg, "model.layers.0.mlp.down_proj.weight") == (6, 64, "affine")
    with pytest.raises(mlxquant.MlxQuantError, match="disabled"):
        mlxquant.resolve_quant_params(qcfg, "model.layers.1.mlp.gate.weight")
    with pytest.raises(mlxquant.MlxQuantError, match="mode"):
        mlxquant.resolve_quant_params(qcfg, "model.layers.2.mlp.gate.weight")


def test_extract_quant_config_ignores_foreign_quant_method() -> None:
    assert mlxquant.extract_quant_config({"quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 128}}) is None
    assert mlxquant.extract_quant_config({"quantization_config": {"bits": 4, "group_size": 64}}) == {
        "bits": 4,
        "group_size": 64,
    }
