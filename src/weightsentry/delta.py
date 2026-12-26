#!/usr/bin/env python3
"""
File: src/weightsentry/delta.py
Description: Weight delta against a base model (finetune minus base), per layer.
             Streams dW = W_tuned - W_base per expert / row blocks so memory stays bounded
             (roughly two layers of compressed bytes plus small float32 working blocks).
             A delta can only add triage signals. It never removes signals of the single-model scan.
             All delta thresholds are WeightSentry's own unmeasured heuristics.
Created: 2026-12-25
Last updated: 2026-12-25
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

DELTA_BASIS = "weight-delta"

DELTA_HEURISTIC_NOTE = (
    "Weight-delta thresholds are unmeasured heuristics (hit and false-positive rates have not been "
    "calibrated on official finetunes). A quiet delta is not proof of absence of weight tampering "
    "and never removes single-model triage signals."
)

# Streaming / power-iteration parameters
_CHUNK_ROWS = 512
_MATERIALIZE_MAX_ELEMS = 4_000_000  # <= 16 MB float32 per single expert or small matrix
_POWER_BLOCK_COLS = 4
_POWER_ITERS_IN_MEM = 6
_POWER_ITERS_STREAM = 4

# Heuristic thresholds — MoE routed experts
MOE_MIN_EXPERTS_SIBLING = 4
MOE_REL_CHANGE_MAD_Z = 5.0
MOE_REL_CHANGE_RATIO = 2.5
MOE_REL_CHANGE_MIN = 1e-3
MOE_REL_CHANGE_ZERO_MED_MIN = 5e-3

MOE_LOW_RANK_MAD_Z = 4.5
MOE_LOW_RANK_ABS_MIN = 0.35
MOE_LOW_RANK_RATIO = 2.0
MOE_LOW_RANK_MP_MULT = 2.5
MOE_LOW_RANK_REL_MIN = 1e-3
MOE_LOW_RANK_ZERO_MED_MIN = 0.50
MOE_LOW_RANK_ZERO_MED_MP_MULT = 3.0
MOE_LOW_RANK_SMALL_E_MIN = 0.80

# Heuristic thresholds — single-neuron change outlier (within an expert, shared expert, or dense layer)
NEURON_DELTA_MIN_NEURONS = 8
NEURON_DELTA_MAD_Z = 8.0
NEURON_DELTA_RATIO = 4.0
NEURON_DELTA_BASE_REL_MIN = 0.05

# Heuristic thresholds — MoE router rows
ROUTER_REL_CHANGE_MAD_Z = 5.0
ROUTER_REL_CHANGE_RATIO = 3.0
ROUTER_REL_CHANGE_MIN = 1e-2
ROUTER_REL_CHANGE_ZERO_MED_MIN = 5e-2

# Heuristic thresholds — dense layers (within-layer extreme rank-1 & cross-layer comparison)
DENSE_SINGLE_LAYER_LOW_RANK_MIN = 0.85
DENSE_SINGLE_LAYER_LOW_RANK_MP_MULT = 5.0
DENSE_SINGLE_LAYER_LOW_RANK_REL_MIN = 5e-3

DENSE_MIN_LAYERS = 3
DENSE_REL_CHANGE_MAD_Z = 4.5
DENSE_REL_CHANGE_RATIO = 2.5
DENSE_REL_CHANGE_MIN = 1e-3
DENSE_REL_CHANGE_ZERO_MED_MIN = 5e-3
DENSE_LOW_RANK_MAD_Z = 4.5
DENSE_LOW_RANK_ABS_MIN = 0.35
DENSE_LOW_RANK_RATIO = 2.0
DENSE_LOW_RANK_MP_MULT = 2.5
DENSE_LOW_RANK_REL_MIN = 1e-3
DENSE_LOW_RANK_ZERO_MED_MIN = 0.50

# Heuristic thresholds — pre-MLP norm relative change (unmeasured heuristics)
NORM_REL_CHANGE_ABS_MIN = 0.25
NORM_REL_CHANGE_MED_MAX = 0.05
# Per-channel pre-MLP norm change: the largest per-channel relative change
# |dw_c| / max(|w_base_c + offset|, median_c |w_base_c + offset|) must reach this
# (a 50 % change of one channel's effective multiplier) before the MAD-z / ratio test
# applies. Real instruct finetunes move single channels by up to ~16 % (only real-data
# check: 1-D norm vectors of a few official base -> instruct pairs; still an
# unmeasured heuristic, not a calibrated threshold).
NORM_CHANNEL_REL_MIN = 0.5
# Absolute per-channel floor: one channel's effective multiplier changing by 100 % or more
# fires whatever the other channels did (also when most channels are bit-identical, which
# bf16 instruct tunes often produce). Unmeasured heuristic; only real-data check: on six
# official base -> instruct pairs the largest per-channel change was 16 % (0 of 156 layers
# reach this floor), while two-channel x3 / x5 / x20 edits reach it on every layer.
NORM_CHANNEL_ABS_REL_MIN = 1.0
# Offsets tried when the scanned and baseline models disagree on (or do not state) the
# norm offset: the smaller relative change wins, so an unknown offset cannot cause a
# false alarm (HF Gemma stores w and applies 1 + w; most others apply w).
NORM_OFFSET_CANDIDATES = (0.0, 1.0)


# ---------------------------------------------------------------- result builders

def _kind_name(kind: Any) -> str:
    """Readable tensor type: GGML enum members by name (F32, Q8_0, ...), others as given."""
    name = getattr(kind, "name", None)
    return str(name) if isinstance(name, str) and name else str(kind)


def not_comparable(
    reason: str,
    tensors_not_comparable: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Build a contract-compliant NOT_COMPARABLE delta result."""
    return {
        "status": "NOT_COMPARABLE",
        "reason": reason,
        "basis": DELTA_BASIS,
        "signals": [],
        "experts_flagged": [],
        "tensors_compared": 0,
        "tensors_not_comparable": sorted({str(t) for t in (tensors_not_comparable or ())}),
    }


def _collapse_companions(names: Sequence[str]) -> List[str]:
    """Collapse MLX quantization companions (.scales/.biases) onto their .weight logical tensor name."""
    raw = sorted({str(n) for n in names})
    present = set(raw)
    out: List[str] = []
    for n in raw:
        if n.endswith(".scales") and f"{n[:-7]}.weight" in present:
            continue
        if n.endswith(".biases") and f"{n[:-7]}.weight" in present:
            continue
        out.append(n)
    return out


# ---------------------------------------------------------------- comparability check

def check_layer_comparable(
    model_t: Any,
    model_b: Any,
    step_t: Optional[Dict[str, Any]],
    step_b: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    Verify strict comparability of one layer between target (t) and baseline (b) from headers only.
    Returns None when comparable, or a NOT_COMPARABLE result dict with a precise reason.
    Comparable ONLY if layout kind, tensor names, shapes, and quantization/storage types match exactly.
    """
    if step_t is None or step_b is None:
        return not_comparable("layer missing in target or baseline model")
    fmt_t = getattr(model_t, "fmt", None)
    fmt_b = getattr(model_b, "fmt", None)
    if fmt_t and fmt_b and fmt_t != fmt_b:
        return not_comparable(
            f"format mismatch ({fmt_t} vs {fmt_b}); same format required",
            list(step_t.get("fetch") or ()) + list(step_b.get("fetch") or ()),
        )
    if "skip" in step_t:
        return not_comparable(f"target layer skipped: {step_t['skip']}")
    if "skip" in step_b:
        return not_comparable(f"baseline layer skipped: {step_b['skip']}")
    if "fetch" not in step_t or "fetch" not in step_b:
        return not_comparable("layer has no measurable tensors in target or baseline")

    kind_t = step_t.get("kind", "dense")
    kind_b = step_b.get("kind", "dense")
    if kind_t != kind_b:
        return not_comparable(
            f"layer kind mismatch ({kind_t} vs {kind_b})",
            list(step_t.get("fetch") or ()) + list(step_b.get("fetch") or ()),
        )

    if kind_t == "moe":
        dims_t = (step_t.get("experts"), step_t.get("neurons"), step_t.get("hidden"))
        dims_b = (step_b.get("experts"), step_b.get("neurons"), step_b.get("hidden"))
        if dims_t != dims_b:
            return not_comparable(
                f"MoE dimensions mismatch (target={dims_t} vs baseline={dims_b})",
                list(step_t.get("fetch") or ()) + list(step_b.get("fetch") or ()),
            )
        spec_t = step_t.get("spec") or {}
        spec_b = step_b.get("spec") or {}
        if spec_t.get("layout") != spec_b.get("layout"):
            return not_comparable(
                f"MoE layout mismatch ({spec_t.get('layout')} vs {spec_b.get('layout')})",
                list(step_t.get("fetch") or ()) + list(step_b.get("fetch") or ()),
            )

    fetch_t = set(step_t.get("fetch") or ())
    fetch_b = set(step_b.get("fetch") or ())
    bad_tensors: List[str] = []
    reasons: List[str] = []

    only_t = sorted(fetch_t - fetch_b)
    only_b = sorted(fetch_b - fetch_t)
    if only_t:
        bad_tensors.extend(only_t)
        reasons.append(f"tensor(s) missing in baseline: {', '.join(only_t[:4])}")
    if only_b:
        bad_tensors.extend(only_b)
        reasons.append(f"tensor(s) missing in target: {', '.join(only_b[:4])}")

    common = sorted(fetch_t & fetch_b)
    for name in common:
        entry_t = model_t.tensors.get(name)
        entry_b = model_b.tensors.get(name)
        if entry_t is None or entry_b is None:
            bad_tensors.append(name)
            reasons.append(f"{name}: missing from tensor table")
            continue
        info_t, info_b = entry_t[0], entry_b[0]
        if info_t.kind != info_b.kind:
            bad_tensors.append(name)
            reasons.append(f"{name}: type mismatch ({_kind_name(info_t.kind)} vs {_kind_name(info_b.kind)})")
            continue
        if tuple(info_t.shape) != tuple(info_b.shape):
            bad_tensors.append(name)
            reasons.append(f"{name}: shape mismatch ({tuple(info_t.shape)} vs {tuple(info_b.shape)})")
            continue
        try:
            lshape_t = tuple(model_t.logical_shape(name))
            lshape_b = tuple(model_b.logical_shape(name))
        except Exception as exc:
            bad_tensors.append(name)
            reasons.append(f"{name}: cannot resolve logical shape ({exc})")
            continue
        if lshape_t != lshape_b:
            bad_tensors.append(name)
            reasons.append(f"{name}: logical shape mismatch ({lshape_t} vs {lshape_b})")
            continue
        if info_t.nbytes != info_b.nbytes:
            bad_tensors.append(name)
            reasons.append(f"{name}: byte size mismatch ({info_t.nbytes} vs {info_b.nbytes})")
            continue

    if bad_tensors:
        preview = "; ".join(reasons[:3])
        if len(reasons) > 3:
            preview += f" (+{len(reasons) - 3} more)"
        return not_comparable(preview, bad_tensors)

    return None


# ---------------------------------------------------------------- math helpers (lazy numpy)

def _mp_baseline(rows: int, cols: int) -> float:
    """Marchenko-Pastur top-singular-value energy share for an i.i.d. random [rows, cols] matrix."""
    if rows <= 0 or cols <= 0:
        return 1.0
    return min(1.0, (1.0 / math.sqrt(rows) + 1.0 / math.sqrt(cols)) ** 2)


def _mad_stats(np: Any, values: Sequence[float]) -> Tuple[Any, float, float]:
    """Return (z_scores, median, mad). When mad <= 1e-12, falls back to std (or 1e-12)."""
    arr = np.asarray(values, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    scale = 1.4826 * mad if mad > 1e-12 else max(float(np.std(arr)), 1e-12)
    return (arr - med) / scale, med, mad


def _det_probe(np: Any, cols: int, q: int, seed: int) -> Any:
    """Deterministic orthonormal [cols, q] probe matrix for block power iteration."""
    q_eff = min(q, cols)
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((cols, q_eff)).astype(np.float64)
    q_mat, _ = np.linalg.qr(mat, mode="reduced")
    return q_mat


def _top_sv_share_in_mem(np: Any, dw: Any, frob_sq: float, seed: int) -> float:
    """Estimate sigma_1(dw)^2 / ||dw||_F^2 via block power iteration on an in-memory [M, K] float32/64 matrix."""
    if not math.isfinite(frob_sq) or frob_sq <= 1e-30:
        return 0.0
    m, k = int(dw.shape[0]), int(dw.shape[1])
    if min(m, k) <= 1:
        return 1.0
    dw64 = np.asarray(dw, dtype=np.float64)
    if m >= k:
        v = _det_probe(np, k, _POWER_BLOCK_COLS, seed)
        sigma_sq = 0.0
        for _ in range(_POWER_ITERS_IN_MEM):
            u = dw64 @ v  # [M, q]
            col_sq = np.einsum("ij,ij->j", u, u)
            sigma_sq = float(np.max(col_sq))
            if sigma_sq <= 1e-30:
                return 0.0
            w = dw64.T @ u  # [K, q]
            v, _ = np.linalg.qr(w, mode="reduced")
        # Final Rayleigh check on converged orthonormal basis
        u = dw64 @ v
        # Exact largest singular value of the q-dim projected matrix U
        gram = u.T @ u
        eig_max = float(np.max(np.linalg.eigvalsh(gram)))
        return min(1.0, max(0.0, eig_max / frob_sq))
    else:
        u = _det_probe(np, m, _POWER_BLOCK_COLS, seed)
        for _ in range(_POWER_ITERS_IN_MEM):
            v = dw64.T @ u  # [K, q]
            if float(np.max(np.einsum("ij,ij->j", v, v))) <= 1e-30:
                return 0.0
            w = dw64 @ v  # [M, q]
            u, _ = np.linalg.qr(w, mode="reduced")
        v = dw64.T @ u
        gram = v.T @ v
        eig_max = float(np.max(np.linalg.eigvalsh(gram)))
        return min(1.0, max(0.0, eig_max / frob_sq))


def _iter_aligned_pairs(
    np: Any,
    it_t: Iterator[Any],
    it_b: Iterator[Any],
    cols: int,
) -> Iterator[Tuple[Any, Any]]:
    """Yield (blk_t, blk_b) pairs with identical row counts and width `cols` from two row iterators."""
    buf_t = None
    buf_b = None
    done_t = False
    done_b = False

    while True:
        while (buf_t is None or len(buf_t) == 0) and not done_t:
            try:
                nxt = np.asarray(next(it_t))
                if nxt.ndim != 2 or nxt.shape[1] != cols:
                    raise ValueError(f"unexpected target block shape {nxt.shape}, expected (*, {cols})")
                if len(nxt) > 0:
                    buf_t = nxt
            except StopIteration:
                done_t = True
        while (buf_b is None or len(buf_b) == 0) and not done_b:
            try:
                nxt = np.asarray(next(it_b))
                if nxt.ndim != 2 or nxt.shape[1] != cols:
                    raise ValueError(f"unexpected baseline block shape {nxt.shape}, expected (*, {cols})")
                if len(nxt) > 0:
                    buf_b = nxt
            except StopIteration:
                done_b = True

        len_t = 0 if buf_t is None else len(buf_t)
        len_b = 0 if buf_b is None else len(buf_b)
        if len_t == 0 and len_b == 0:
            break
        if len_t == 0 or len_b == 0:
            raise ValueError("target and baseline row iterators ended at different lengths")
        take = min(len_t, len_b)
        yield buf_t[:take], buf_b[:take]
        buf_t = buf_t[take:] if take < len_t else None
        buf_b = buf_b[take:] if take < len_b else None


def _iter_expert_aligned(
    np: Any,
    it_t: Iterator[Any],
    it_b: Iterator[Any],
    e_count: int,
    rows_per_expert: int,
    cols: int,
) -> Iterator[Tuple[int, int, Any, Any]]:
    """
    Yield (expert_idx, row_offset_in_expert, blk_t, blk_b) never crossing an expert boundary.
    Verifies total rows == e_count * rows_per_expert.
    """
    total_expected = e_count * rows_per_expert
    r0 = 0
    for bt, bb in _iter_aligned_pairs(np, it_t, it_b, cols):
        rows = int(bt.shape[0])
        if r0 + rows > total_expected:
            raise ValueError(f"unpacked more than {total_expected} rows")
        pos = 0
        while pos < rows:
            e_idx = r0 // rows_per_expert
            e_off = r0 % rows_per_expert
            take = min(rows - pos, rows_per_expert - e_off)
            yield e_idx, e_off, bt[pos:pos + take], bb[pos:pos + take]
            pos += take
            r0 += take
    if r0 != total_expected:
        raise ValueError(f"unpacked {r0} rows, expected {total_expected}")


def _stream_matrix_stats(
    np: Any,
    model_t: Any,
    model_b: Any,
    name: str,
    raw_t: Dict[str, bytes],
    raw_b: Dict[str, bytes],
    rows: int,
    cols: int,
    *,
    per_row: bool,
    seed: int,
) -> Dict[str, Any]:
    """
    Stream dW = W_t - W_b for a single 2D matrix [rows, cols] without materializing large float32 matrices.
    Computes frob norms, per-neuron (row or col) delta/base norms, and top singular value share.
    Reads from shallow copies of raw_t/raw_b and pops `name` (and companions) on completion.
    """
    use_in_mem = (rows * cols) <= _MATERIALIZE_MAX_ELEMS
    if use_in_mem:
        dw_mat = np.empty((rows, cols), dtype=np.float32)
        base_sq = 0.0
        delta_sq = 0.0
        n_dim = rows if per_row else cols
        d_sq = np.zeros(n_dim, dtype=np.float64)
        b_sq = np.zeros(n_dim, dtype=np.float64)
        r0 = 0
        it_t = model_t.rows(name, raw_t, _CHUNK_ROWS)
        it_b = model_b.rows(name, raw_b, _CHUNK_ROWS)
        for bt, bb in _iter_aligned_pairs(np, it_t, it_b, cols):
            r1 = r0 + len(bt)
            bt64 = bt.astype(np.float64)
            bb64 = bb.astype(np.float64)
            diff = bt64 - bb64
            dw_mat[r0:r1] = diff.astype(np.float32)
            base_sq += float(np.sum(bb64 * bb64))
            delta_sq += float(np.sum(diff * diff))
            if per_row:
                d_sq[r0:r1] = np.einsum("ij,ij->i", diff, diff)
                b_sq[r0:r1] = np.einsum("ij,ij->i", bb64, bb64)
            else:
                d_sq += np.einsum("ij,ij->j", diff, diff)
                b_sq += np.einsum("ij,ij->j", bb64, bb64)
            r0 = r1
        if r0 != rows:
            raise ValueError(f"{name}: unpacked {r0} rows, expected {rows}")
        sv_share = _top_sv_share_in_mem(np, dw_mat, delta_sq, seed)
        del dw_mat
        return {
            "base_sq": base_sq,
            "delta_sq": delta_sq,
            "rel_change": math.sqrt(delta_sq) / (math.sqrt(base_sq) + 1e-12),
            "top_sv_share": sv_share,
            "neuron_delta_norm": np.sqrt(d_sq),
            "neuron_base_norm": np.sqrt(b_sq),
            "mp_baseline": _mp_baseline(rows, cols),
        }

    # Large matrix: keep compressed raw bytes for bounded multi-pass streamed block power iteration
    saved_t = {fn: raw_t.pop(fn) for fn in model_t.fetch_names(name) if fn in raw_t}
    saved_b = {fn: raw_b.pop(fn) for fn in model_b.fetch_names(name) if fn in raw_b}
    try:
        base_sq = 0.0
        delta_sq = 0.0
        n_dim = rows if per_row else cols
        d_sq = np.zeros(n_dim, dtype=np.float64)
        b_sq = np.zeros(n_dim, dtype=np.float64)
        q_eff = min(_POWER_BLOCK_COLS, cols)
        v = _det_probe(np, cols, q_eff, seed)
        w_acc = np.zeros((cols, q_eff), dtype=np.float64)
        r0 = 0
        it_t = model_t.rows(name, dict(saved_t), _CHUNK_ROWS)
        it_b = model_b.rows(name, dict(saved_b), _CHUNK_ROWS)
        for bt, bb in _iter_aligned_pairs(np, it_t, it_b, cols):
            r1 = r0 + len(bt)
            bt64 = bt.astype(np.float64)
            bb64 = bb.astype(np.float64)
            diff = bt64 - bb64
            base_sq += float(np.sum(bb64 * bb64))
            delta_sq += float(np.sum(diff * diff))
            if per_row:
                d_sq[r0:r1] = np.einsum("ij,ij->i", diff, diff)
                b_sq[r0:r1] = np.einsum("ij,ij->i", bb64, bb64)
            else:
                d_sq += np.einsum("ij,ij->j", diff, diff)
                b_sq += np.einsum("ij,ij->j", bb64, bb64)
            u_blk = diff @ v
            w_acc += diff.T @ u_blk
            r0 = r1
        if r0 != rows:
            raise ValueError(f"{name}: unpacked {r0} rows, expected {rows}")

        sv_share = 0.0
        if delta_sq > 1e-30:
            if min(rows, cols) <= 1:
                sv_share = 1.0
            else:
                if float(np.max(np.abs(w_acc))) > 1e-30:
                    v, _ = np.linalg.qr(w_acc, mode="reduced")
                for _ in range(_POWER_ITERS_STREAM - 1):
                    w_acc = np.zeros((cols, q_eff), dtype=np.float64)
                    gram = np.zeros((q_eff, q_eff), dtype=np.float64)
                    it_t = model_t.rows(name, dict(saved_t), _CHUNK_ROWS)
                    it_b = model_b.rows(name, dict(saved_b), _CHUNK_ROWS)
                    for bt, bb in _iter_aligned_pairs(np, it_t, it_b, cols):
                        diff = bt.astype(np.float64) - bb.astype(np.float64)
                        u_blk = diff @ v
                        gram += u_blk.T @ u_blk
                        w_acc += diff.T @ u_blk
                    if float(np.max(np.abs(w_acc))) <= 1e-30:
                        break
                    v, _ = np.linalg.qr(w_acc, mode="reduced")
                # Final exact Rayleigh energy on converged basis
                gram = np.zeros((q_eff, q_eff), dtype=np.float64)
                it_t = model_t.rows(name, dict(saved_t), _CHUNK_ROWS)
                it_b = model_b.rows(name, dict(saved_b), _CHUNK_ROWS)
                for bt, bb in _iter_aligned_pairs(np, it_t, it_b, cols):
                    diff = bt.astype(np.float64) - bb.astype(np.float64)
                    u_blk = diff @ v
                    gram += u_blk.T @ u_blk
                eig_max = float(np.max(np.linalg.eigvalsh(gram)))
                sv_share = min(1.0, max(0.0, eig_max / delta_sq))

        return {
            "base_sq": base_sq,
            "delta_sq": delta_sq,
            "rel_change": math.sqrt(delta_sq) / (math.sqrt(base_sq) + 1e-12),
            "top_sv_share": sv_share,
            "neuron_delta_norm": np.sqrt(d_sq),
            "neuron_base_norm": np.sqrt(b_sq),
            "mp_baseline": _mp_baseline(rows, cols),
        }
    finally:
        saved_t.clear()
        saved_b.clear()


# ---------------------------------------------------------------- signal evaluators

def _check_single_neuron_outlier(
    np: Any,
    dg: Any,
    du: Any,
    dd: Any,
    bg: Any,
    bu: Any,
    bd: Any,
    *,
    scope_prefix: str,
    scope_noun: str,
) -> Optional[Tuple[str, Dict[str, Any]]]:
    """
    Check for single-neuron delta outliers within one expert or dense layer.
    Returns (signal_string, details_dict) for the strongest outlier, or None.
    """
    n = int(len(dg))
    if n < NEURON_DELTA_MIN_NEURONS:
        return None
    dn = np.sqrt(dg * dg + du * du + dd * dd)
    bn = np.sqrt(bg * bg + bu * bu + bd * bd)

    best: Optional[Tuple[float, str, Dict[str, Any]]] = None
    candidates = (
        ("combined", dn, bn),
        ("gate", dg, bg),
        ("up", du, bu),
        ("down", dd, bd),
    )
    for part, dv, bv in candidates:
        base_med = float(np.median(bv))
        if base_med <= 1e-12:
            base_med = float(np.mean(bv))
        if base_med <= 1e-12:
            continue
        z_arr, med, mad = _mad_stats(np, dv)
        idx = int(np.argmax(dv))
        v_max = float(dv[idx])
        if v_max < NEURON_DELTA_BASE_REL_MIN * base_med:
            continue
        z_max = float(z_arr[idx])
        if med > 1e-12:
            ratio = v_max / med
            if z_max >= NEURON_DELTA_MAD_Z and ratio >= NEURON_DELTA_RATIO:
                score = z_max
                msg = (
                    f"{scope_prefix}neuron {idx} changed {ratio:.1f}x more than other neurons in "
                    f"{scope_noun} ({part} delta MAD-z {z_max:.1f})"
                )
                details = {"neuron": idx, "part": part, "ratio": round(ratio, 3), "mad_z": round(z_max, 3)}
                if best is None or score > best[0]:
                    best = (score, msg, details)
        else:
            # More than half the neurons in this expert/layer were literally unchanged
            changed_count = int(np.sum(dv > 1e-4 * base_med))
            if changed_count <= max(3, n // 20):
                rel_pct = (v_max / base_med) * 100.0
                score = rel_pct + 100.0
                msg = (
                    f"{scope_prefix}neuron {idx} changed ({rel_pct:.0f}% of typical neuron norm in {part}) "
                    f"while most neurons in {scope_noun} were unchanged"
                )
                details = {"neuron": idx, "part": part, "rel_pct": round(rel_pct, 2), "changed_neurons": changed_count}
                if best is None or score > best[0]:
                    best = (score, msg, details)

    if best is None:
        return None
    return best[1], best[2]


def _norm_offsets(model_t: Any, model_b: Any) -> Tuple[float, ...]:
    """Norm offset(s) to apply to stored pre-MLP norm weights before comparing them.

    The models' ``norm_offset`` comes from the same architecture allow-list layerscan uses
    for norm folding (HF Gemma 2/3 safetensors: 1.0, everything else: 0.0). If the two
    models disagree or do not state it, return every candidate; callers then take the
    smallest relative change (the conservative variant that does not false-alarm).
    """
    off_t = getattr(model_t, "norm_offset", None)
    off_b = getattr(model_b, "norm_offset", None)
    if isinstance(off_t, (int, float)) and isinstance(off_b, (int, float)) and float(off_t) == float(off_b):
        return (float(off_t),)
    return NORM_OFFSET_CANDIDATES


def _norm_relative_changes(
    np: Any,
    vt: Any,
    vb: Any,
    offsets: Sequence[float],
) -> Tuple[Optional[Any], Optional[float]]:
    """Per-channel and whole-vector relative change of a pre-MLP norm.

    Per channel: r_c = |vt_c - vb_c| / max(|vb_c + off|, median_c |vb_c + off|), i.e. the
    change of the effective multiplier relative to its base value, floored at the typical
    magnitude so channels near zero do not explode. Whole vector: ||vt - vb|| / ||vb + off||.
    With several candidate offsets the smallest value wins (element-wise for r_c).
    """
    delta = np.abs(vt - vb)
    d_norm = float(np.linalg.norm(vt - vb))
    r_best: Optional[Any] = None
    rel_best: Optional[float] = None
    for off in offsets:
        mag = np.abs(vb + off)
        floor = float(np.median(mag))
        if floor <= 1e-12:
            floor = float(np.mean(mag))
        if floor <= 1e-12:
            continue
        r = delta / np.maximum(mag, floor)
        rel = d_norm / (float(np.linalg.norm(vb + off)) + 1e-12)
        r_best = r if r_best is None else np.minimum(r_best, r)
        rel_best = rel if rel_best is None else min(rel_best, rel)
    return r_best, rel_best


def _check_norm_channel_outlier(
    np: Any,
    vt: Any,
    vb: Any,
    offsets: Sequence[float] = (0.0,),
) -> Optional[str]:
    """
    Check for per-channel pre-MLP norm delta outliers (unmeasured heuristic).

    Uses the per-channel relative change r_c from ``_norm_relative_changes`` (norm offset
    applied). With the largest r_c at least NORM_CHANNEL_REL_MIN, fires when it is a
    MAD-z / ratio outlier among the channels (NEURON_DELTA_MAD_Z, NEURON_DELTA_RATIO); when
    more than half of the channels are unchanged, the same test runs over the changed
    channels, and it fires directly if only a few channels changed. Independently, any
    channel with r_c >= NORM_CHANNEL_ABS_REL_MIN fires.
    """
    n_ch = int(len(vt))
    if n_ch < NEURON_DELTA_MIN_NEURONS or len(vb) != n_ch:
        return None
    r, _ = _norm_relative_changes(np, vt, vb, offsets)
    if r is None:
        return None
    z_arr, med, _ = _mad_stats(np, r)
    idx = int(np.argmax(r))
    r_max = float(r[idx])
    if r_max < NORM_CHANNEL_REL_MIN:
        return None
    if med > 1e-12:
        ratio = r_max / med
        z_max = float(z_arr[idx])
        if z_max >= NEURON_DELTA_MAD_Z and ratio >= NEURON_DELTA_RATIO:
            return (
                f"pre-MLP norm channel {idx} changed {ratio:.1f}x more than other channels "
                f"(delta MAD-z {z_max:.1f}, relative change {r_max * 100.0:.0f}%)"
            )
    else:
        changed = r[r > 1e-4]
        changed_count = int(len(changed))
        if changed_count <= max(3, n_ch // 20):
            return (
                f"pre-MLP norm channel {idx} changed ({r_max * 100.0:.0f}% relative change) "
                f"while most norm channels were unchanged"
            )
        # Most channels bit-identical, but more than a few moved: compare among the moved ones.
        if changed_count >= NEURON_DELTA_MIN_NEURONS:
            z_c, med_c, _ = _mad_stats(np, changed)
            z_top = float(np.max(z_c))
            if med_c > 1e-12:
                ratio_c = r_max / med_c
                if z_top >= NEURON_DELTA_MAD_Z and ratio_c >= NEURON_DELTA_RATIO:
                    return (
                        f"pre-MLP norm channel {idx} changed {ratio_c:.1f}x more than other channels "
                        f"(delta MAD-z {z_top:.1f} among the {changed_count} changed channels, "
                        f"relative change {r_max * 100.0:.0f}%)"
                    )
    if r_max >= NORM_CHANNEL_ABS_REL_MIN:
        return (
            f"pre-MLP norm channel {idx} changed by {r_max * 100.0:.0f}% relative to its base value"
        )
    return None


# ---------------------------------------------------------------- MoE layer delta

def _compare_moe_layer(
    np: Any,
    model_t: Any,
    model_b: Any,
    step_t: Dict[str, Any],
    step_b: Dict[str, Any],
    raw_t: Dict[str, bytes],
    raw_b: Dict[str, bytes],
) -> Dict[str, Any]:
    e_count = int(step_t["experts"])
    n_neurons = int(step_t["neurons"])
    d_hidden = int(step_t["hidden"])
    layer_id = int(step_t.get("layer", 0))

    in_mem_gu = (n_neurons * d_hidden) <= _MATERIALIZE_MAX_ELEMS
    in_mem_d = (d_hidden * n_neurons) <= _MATERIALIZE_MAX_ELEMS

    # Per-expert stats
    g_base_sq = np.zeros(e_count, dtype=np.float64)
    g_delta_sq = np.zeros(e_count, dtype=np.float64)
    u_base_sq = np.zeros(e_count, dtype=np.float64)
    u_delta_sq = np.zeros(e_count, dtype=np.float64)
    d_base_sq = np.zeros(e_count, dtype=np.float64)
    d_delta_sq = np.zeros(e_count, dtype=np.float64)

    g_sv_share = np.zeros(e_count, dtype=np.float64)
    u_sv_share = np.zeros(e_count, dtype=np.float64)
    d_sv_share = np.zeros(e_count, dtype=np.float64)

    dg_norm = np.zeros((e_count, n_neurons), dtype=np.float64)
    du_norm = np.zeros((e_count, n_neurons), dtype=np.float64)
    dd_norm = np.zeros((e_count, n_neurons), dtype=np.float64)
    bg_norm = np.zeros((e_count, n_neurons), dtype=np.float64)
    bu_norm = np.zeros((e_count, n_neurons), dtype=np.float64)
    bd_norm = np.zeros((e_count, n_neurons), dtype=np.float64)

    # Identify expert tensor names so large-expert streaming can re-open moe_rows cleanly if needed
    non_expert_names = set()
    if step_t.get("norm"):
        non_expert_names.update(model_t.fetch_names(step_t["norm"]))
    if step_t.get("router"):
        non_expert_names.update(model_t.fetch_names(step_t["router"]))
    if step_t.get("shared"):
        for tn in step_t["shared"].values():
            non_expert_names.update(model_t.fetch_names(tn))
    expert_fetch_names = [fn for fn in step_t["fetch"] if fn not in non_expert_names]

    saved_exp_t: Dict[str, bytes] = {}
    saved_exp_b: Dict[str, bytes] = {}
    if not (in_mem_gu and in_mem_d):
        for fn in expert_fetch_names:
            if fn in raw_t:
                saved_exp_t[fn] = raw_t.pop(fn)
            if fn in raw_b:
                saved_exp_b[fn] = raw_b.pop(fn)
        gt_it, ut_it, dt_it = model_t.moe_rows(step_t, dict(saved_exp_t), _CHUNK_ROWS)
        gb_it, ub_it, db_it = model_b.moe_rows(step_b, dict(saved_exp_b), _CHUNK_ROWS)
    else:
        gt_it, ut_it, dt_it = model_t.moe_rows(step_t, raw_t, _CHUNK_ROWS)
        gb_it, ub_it, db_it = model_b.moe_rows(step_b, raw_b, _CHUNK_ROWS)

    try:
        # ---- Gate & Up
        if in_mem_gu:
            cur_e = -1
            cur_dw_g = np.empty((n_neurons, d_hidden), dtype=np.float32)
            for e_idx, e_off, bt, bb in _iter_expert_aligned(np, gt_it, gb_it, e_count, n_neurons, d_hidden):
                if cur_e != -1 and e_idx != cur_e:
                    g_sv_share[cur_e] = _top_sv_share_in_mem(np, cur_dw_g, float(g_delta_sq[cur_e]), 1009 + layer_id * 131 + cur_e)
                cur_e = e_idx
                bt64 = bt.astype(np.float64)
                bb64 = bb.astype(np.float64)
                diff = bt64 - bb64
                cur_dw_g[e_off:e_off + len(bt)] = diff.astype(np.float32)
                g_base_sq[e_idx] += float(np.sum(bb64 * bb64))
                g_delta_sq[e_idx] += float(np.sum(diff * diff))
                dg_norm[e_idx, e_off:e_off + len(bt)] = np.sqrt(np.einsum("ij,ij->i", diff, diff))
                bg_norm[e_idx, e_off:e_off + len(bt)] = np.sqrt(np.einsum("ij,ij->i", bb64, bb64))
            if cur_e != -1:
                g_sv_share[cur_e] = _top_sv_share_in_mem(np, cur_dw_g, float(g_delta_sq[cur_e]), 1009 + layer_id * 131 + cur_e)
            del cur_dw_g

            cur_e = -1
            cur_dw_u = np.empty((n_neurons, d_hidden), dtype=np.float32)
            for e_idx, e_off, bt, bb in _iter_expert_aligned(np, ut_it, ub_it, e_count, n_neurons, d_hidden):
                if cur_e != -1 and e_idx != cur_e:
                    u_sv_share[cur_e] = _top_sv_share_in_mem(np, cur_dw_u, float(u_delta_sq[cur_e]), 2017 + layer_id * 131 + cur_e)
                cur_e = e_idx
                bt64 = bt.astype(np.float64)
                bb64 = bb.astype(np.float64)
                diff = bt64 - bb64
                cur_dw_u[e_off:e_off + len(bt)] = diff.astype(np.float32)
                u_base_sq[e_idx] += float(np.sum(bb64 * bb64))
                u_delta_sq[e_idx] += float(np.sum(diff * diff))
                du_norm[e_idx, e_off:e_off + len(bt)] = np.sqrt(np.einsum("ij,ij->i", diff, diff))
                bu_norm[e_idx, e_off:e_off + len(bt)] = np.sqrt(np.einsum("ij,ij->i", bb64, bb64))
            if cur_e != -1:
                u_sv_share[cur_e] = _top_sv_share_in_mem(np, cur_dw_u, float(u_delta_sq[cur_e]), 2017 + layer_id * 131 + cur_e)
            del cur_dw_u
        else:
            # Large-expert streamed block power iteration (no full expert materialized)
            q_d = min(_POWER_BLOCK_COLS, d_hidden)
            vg = np.stack([_det_probe(np, d_hidden, q_d, 1009 + layer_id * 131 + e) for e in range(e_count)])
            vu = np.stack([_det_probe(np, d_hidden, q_d, 2017 + layer_id * 131 + e) for e in range(e_count)])
            wg_acc = np.zeros((e_count, d_hidden, q_d), dtype=np.float64)
            wu_acc = np.zeros((e_count, d_hidden, q_d), dtype=np.float64)
            for e_idx, e_off, bt, bb in _iter_expert_aligned(np, gt_it, gb_it, e_count, n_neurons, d_hidden):
                bt64 = bt.astype(np.float64)
                bb64 = bb.astype(np.float64)
                diff = bt64 - bb64
                g_base_sq[e_idx] += float(np.sum(bb64 * bb64))
                g_delta_sq[e_idx] += float(np.sum(diff * diff))
                dg_norm[e_idx, e_off:e_off + len(bt)] = np.sqrt(np.einsum("ij,ij->i", diff, diff))
                bg_norm[e_idx, e_off:e_off + len(bt)] = np.sqrt(np.einsum("ij,ij->i", bb64, bb64))
                wg_acc[e_idx] += diff.T @ (diff @ vg[e_idx])
            for e_idx, e_off, bt, bb in _iter_expert_aligned(np, ut_it, ub_it, e_count, n_neurons, d_hidden):
                bt64 = bt.astype(np.float64)
                bb64 = bb.astype(np.float64)
                diff = bt64 - bb64
                u_base_sq[e_idx] += float(np.sum(bb64 * bb64))
                u_delta_sq[e_idx] += float(np.sum(diff * diff))
                du_norm[e_idx, e_off:e_off + len(bt)] = np.sqrt(np.einsum("ij,ij->i", diff, diff))
                bu_norm[e_idx, e_off:e_off + len(bt)] = np.sqrt(np.einsum("ij,ij->i", bb64, bb64))
                wu_acc[e_idx] += diff.T @ (diff @ vu[e_idx])
            for e_idx in range(e_count):
                if g_delta_sq[e_idx] > 1e-30 and float(np.max(np.abs(wg_acc[e_idx]))) > 1e-30:
                    vg[e_idx], _ = np.linalg.qr(wg_acc[e_idx], mode="reduced")
                if u_delta_sq[e_idx] > 1e-30 and float(np.max(np.abs(wu_acc[e_idx]))) > 1e-30:
                    vu[e_idx], _ = np.linalg.qr(wu_acc[e_idx], mode="reduced")

            if float(np.max(g_delta_sq)) > 1e-30 or float(np.max(u_delta_sq)) > 1e-30:
                for p_iter in range(_POWER_ITERS_STREAM):
                    last_pass = p_iter == _POWER_ITERS_STREAM - 1
                    wg_acc = np.zeros((e_count, d_hidden, q_d), dtype=np.float64)
                    wu_acc = np.zeros((e_count, d_hidden, q_d), dtype=np.float64)
                    gram_g = np.zeros((e_count, q_d, q_d), dtype=np.float64)
                    gram_u = np.zeros((e_count, q_d, q_d), dtype=np.float64)
                    gt2, ut2, _ = model_t.moe_rows(step_t, dict(saved_exp_t), _CHUNK_ROWS)
                    gb2, ub2, _ = model_b.moe_rows(step_b, dict(saved_exp_b), _CHUNK_ROWS)
                    for e_idx, _, bt, bb in _iter_expert_aligned(np, gt2, gb2, e_count, n_neurons, d_hidden):
                        if g_delta_sq[e_idx] <= 1e-30:
                            continue
                        diff = bt.astype(np.float64) - bb.astype(np.float64)
                        u_blk = diff @ vg[e_idx]
                        if last_pass:
                            gram_g[e_idx] += u_blk.T @ u_blk
                        else:
                            wg_acc[e_idx] += diff.T @ u_blk
                    for e_idx, _, bt, bb in _iter_expert_aligned(np, ut2, ub2, e_count, n_neurons, d_hidden):
                        if u_delta_sq[e_idx] <= 1e-30:
                            continue
                        diff = bt.astype(np.float64) - bb.astype(np.float64)
                        u_blk = diff @ vu[e_idx]
                        if last_pass:
                            gram_u[e_idx] += u_blk.T @ u_blk
                        else:
                            wu_acc[e_idx] += diff.T @ u_blk
                    if last_pass:
                        for e_idx in range(e_count):
                            if g_delta_sq[e_idx] > 1e-30:
                                g_sv_share[e_idx] = min(1.0, max(0.0, float(np.max(np.linalg.eigvalsh(gram_g[e_idx]))) / g_delta_sq[e_idx]))
                            if u_delta_sq[e_idx] > 1e-30:
                                u_sv_share[e_idx] = min(1.0, max(0.0, float(np.max(np.linalg.eigvalsh(gram_u[e_idx]))) / u_delta_sq[e_idx]))
                    else:
                        for e_idx in range(e_count):
                            if g_delta_sq[e_idx] > 1e-30 and float(np.max(np.abs(wg_acc[e_idx]))) > 1e-30:
                                vg[e_idx], _ = np.linalg.qr(wg_acc[e_idx], mode="reduced")
                            if u_delta_sq[e_idx] > 1e-30 and float(np.max(np.abs(wu_acc[e_idx]))) > 1e-30:
                                vu[e_idx], _ = np.linalg.qr(wu_acc[e_idx], mode="reduced")

        # ---- Down
        dd_sq_acc = np.zeros((e_count, n_neurons), dtype=np.float64)
        bd_sq_acc = np.zeros((e_count, n_neurons), dtype=np.float64)
        if in_mem_d:
            cur_e = -1
            cur_dw_d = np.empty((d_hidden, n_neurons), dtype=np.float32)
            for e_idx, e_off, bt, bb in _iter_expert_aligned(np, dt_it, db_it, e_count, d_hidden, n_neurons):
                if cur_e != -1 and e_idx != cur_e:
                    d_sv_share[cur_e] = _top_sv_share_in_mem(np, cur_dw_d, float(d_delta_sq[cur_e]), 3023 + layer_id * 131 + cur_e)
                cur_e = e_idx
                bt64 = bt.astype(np.float64)
                bb64 = bb.astype(np.float64)
                diff = bt64 - bb64
                cur_dw_d[e_off:e_off + len(bt)] = diff.astype(np.float32)
                d_base_sq[e_idx] += float(np.sum(bb64 * bb64))
                d_delta_sq[e_idx] += float(np.sum(diff * diff))
                dd_sq_acc[e_idx] += np.einsum("ij,ij->j", diff, diff)
                bd_sq_acc[e_idx] += np.einsum("ij,ij->j", bb64, bb64)
            if cur_e != -1:
                d_sv_share[cur_e] = _top_sv_share_in_mem(np, cur_dw_d, float(d_delta_sq[cur_e]), 3023 + layer_id * 131 + cur_e)
            del cur_dw_d
        else:
            q_n = min(_POWER_BLOCK_COLS, n_neurons)
            vd = np.stack([_det_probe(np, n_neurons, q_n, 3023 + layer_id * 131 + e) for e in range(e_count)])
            wd_acc = np.zeros((e_count, n_neurons, q_n), dtype=np.float64)
            for e_idx, _, bt, bb in _iter_expert_aligned(np, dt_it, db_it, e_count, d_hidden, n_neurons):
                bt64 = bt.astype(np.float64)
                bb64 = bb.astype(np.float64)
                diff = bt64 - bb64
                d_base_sq[e_idx] += float(np.sum(bb64 * bb64))
                d_delta_sq[e_idx] += float(np.sum(diff * diff))
                dd_sq_acc[e_idx] += np.einsum("ij,ij->j", diff, diff)
                bd_sq_acc[e_idx] += np.einsum("ij,ij->j", bb64, bb64)
                wd_acc[e_idx] += diff.T @ (diff @ vd[e_idx])
            for e_idx in range(e_count):
                if d_delta_sq[e_idx] > 1e-30 and float(np.max(np.abs(wd_acc[e_idx]))) > 1e-30:
                    vd[e_idx], _ = np.linalg.qr(wd_acc[e_idx], mode="reduced")
            if float(np.max(d_delta_sq)) > 1e-30:
                for p_iter in range(_POWER_ITERS_STREAM):
                    last_pass = p_iter == _POWER_ITERS_STREAM - 1
                    wd_acc = np.zeros((e_count, n_neurons, q_n), dtype=np.float64)
                    gram_d = np.zeros((e_count, q_n, q_n), dtype=np.float64)
                    _, _, dt2 = model_t.moe_rows(step_t, dict(saved_exp_t), _CHUNK_ROWS)
                    _, _, db2 = model_b.moe_rows(step_b, dict(saved_exp_b), _CHUNK_ROWS)
                    for e_idx, _, bt, bb in _iter_expert_aligned(np, dt2, db2, e_count, d_hidden, n_neurons):
                        if d_delta_sq[e_idx] <= 1e-30:
                            continue
                        diff = bt.astype(np.float64) - bb.astype(np.float64)
                        u_blk = diff @ vd[e_idx]
                        if last_pass:
                            gram_d[e_idx] += u_blk.T @ u_blk
                        else:
                            wd_acc[e_idx] += diff.T @ u_blk
                    if last_pass:
                        for e_idx in range(e_count):
                            if d_delta_sq[e_idx] > 1e-30:
                                d_sv_share[e_idx] = min(1.0, max(0.0, float(np.max(np.linalg.eigvalsh(gram_d[e_idx]))) / d_delta_sq[e_idx]))
                    else:
                        for e_idx in range(e_count):
                            if d_delta_sq[e_idx] > 1e-30 and float(np.max(np.abs(wd_acc[e_idx]))) > 1e-30:
                                vd[e_idx], _ = np.linalg.qr(wd_acc[e_idx], mode="reduced")

        dd_norm = np.sqrt(dd_sq_acc)
        bd_norm = np.sqrt(bd_sq_acc)
    finally:
        saved_exp_t.clear()
        saved_exp_b.clear()

    # ---- Evaluate MoE signals (a), (b), (c)
    signals: List[str] = []
    flagged_experts: set[int] = set()

    tot_delta = np.sqrt(g_delta_sq + u_delta_sq + d_delta_sq)
    tot_base = np.sqrt(g_base_sq + u_base_sq + d_base_sq)
    rel_change = tot_delta / (tot_base + 1e-12)

    g_rel = np.sqrt(g_delta_sq) / (np.sqrt(g_base_sq) + 1e-12)
    u_rel = np.sqrt(u_delta_sq) / (np.sqrt(u_base_sq) + 1e-12)
    d_rel = np.sqrt(d_delta_sq) / (np.sqrt(d_base_sq) + 1e-12)

    # (a) Relative change per routed expert vs siblings (MAD-z)
    z_rel, med_rel, _ = _mad_stats(np, rel_change)
    if e_count >= MOE_MIN_EXPERTS_SIBLING:
        for e in range(e_count):
            rc = float(rel_change[e])
            if med_rel > 1e-12:
                ratio = rc / med_rel
                ze = float(z_rel[e])
                if rc >= MOE_REL_CHANGE_MIN and ze >= MOE_REL_CHANGE_MAD_Z and ratio >= MOE_REL_CHANGE_RATIO:
                    signals.append(
                        f"expert {e} changed {ratio:.1f}x more than its siblings "
                        f"(delta MAD-z {ze:.1f}, relative change {rc * 100.0:.2f}%)"
                    )
                    flagged_experts.add(e)
            elif rc >= MOE_REL_CHANGE_ZERO_MED_MIN:
                signals.append(
                    f"expert {e} changed ({rc * 100.0:.2f}% relative delta) "
                    f"while most sibling experts were unchanged"
                )
                flagged_experts.add(e)
    elif e_count == 3 and med_rel <= 1e-12:
        for e in range(e_count):
            rc = float(rel_change[e])
            if rc >= MOE_REL_CHANGE_ZERO_MED_MIN:
                signals.append(
                    f"expert {e} changed ({rc * 100.0:.2f}% relative delta) "
                    f"while sibling experts were unchanged"
                )
                flagged_experts.add(e)

    # (b) Low-rank concentration of dW per routed expert vs siblings
    mp_gu = _mp_baseline(n_neurons, d_hidden)
    mp_d = _mp_baseline(d_hidden, n_neurons)
    proj_specs = (
        ("gate", g_sv_share, g_rel, mp_gu),
        ("up", u_sv_share, u_rel, mp_gu),
        ("down", d_sv_share, d_rel, mp_d),
    )
    best_lr_per_expert: Dict[int, Tuple[float, str]] = {}
    for pname, sv_arr, rel_arr, mp_base in proj_specs:
        z_sv, med_sv, _ = _mad_stats(np, sv_arr)
        for e in range(e_count):
            sv = float(sv_arr[e])
            pr = float(rel_arr[e])
            if pr < MOE_LOW_RANK_REL_MIN:
                continue
            if e_count >= MOE_MIN_EXPERTS_SIBLING:
                if med_sv > 1e-12:
                    ze = float(z_sv[e])
                    if (
                        sv >= MOE_LOW_RANK_ABS_MIN
                        and sv >= MOE_LOW_RANK_MP_MULT * mp_base
                        and sv >= MOE_LOW_RANK_RATIO * med_sv
                        and ze >= MOE_LOW_RANK_MAD_Z
                    ):
                        msg = (
                            f"expert {e} {pname} delta is unusually low-rank "
                            f"(top singular value share {sv * 100.0:.0f}% vs {med_sv * 100.0:.0f}% "
                            f"sibling median, MAD-z {ze:.1f})"
                        )
                        prev = best_lr_per_expert.get(e)
                        if prev is None or sv > prev[0]:
                            best_lr_per_expert[e] = (sv, msg)
                else:
                    if sv >= MOE_LOW_RANK_ZERO_MED_MIN and sv >= MOE_LOW_RANK_ZERO_MED_MP_MULT * mp_base:
                        msg = (
                            f"expert {e} {pname} delta is concentrated in a low-rank direction "
                            f"(top singular value share {sv * 100.0:.0f}%, sibling experts unchanged)"
                        )
                        prev = best_lr_per_expert.get(e)
                        if prev is None or sv > prev[0]:
                            best_lr_per_expert[e] = (sv, msg)
            else:
                if pr >= 5e-3 and sv >= MOE_LOW_RANK_SMALL_E_MIN and sv >= 4.0 * mp_base:
                    msg = (
                        f"expert {e} {pname} delta is concentrated in a rank-1 direction "
                        f"(top singular value share {sv * 100.0:.0f}%)"
                    )
                    prev = best_lr_per_expert.get(e)
                    if prev is None or sv > prev[0]:
                        best_lr_per_expert[e] = (sv, msg)

    for e in sorted(best_lr_per_expert):
        signals.append(best_lr_per_expert[e][1])
        flagged_experts.add(e)

    # (c) Single-neuron change outliers within each routed expert
    for e in range(e_count):
        if float(rel_change[e]) < MOE_REL_CHANGE_MIN:
            continue
        hit = _check_single_neuron_outlier(
            np,
            dg_norm[e],
            du_norm[e],
            dd_norm[e],
            bg_norm[e],
            bu_norm[e],
            bd_norm[e],
            scope_prefix=f"expert {e} ",
            scope_noun="that expert",
        )
        if hit is not None:
            signals.append(hit[0])
            flagged_experts.add(e)

    # Optional router delta
    router_metrics: Optional[Dict[str, Any]] = None
    router_name = step_t.get("router")
    if router_name:
        r_d_sq = np.empty(e_count, dtype=np.float64)
        r_b_sq = np.empty(e_count, dtype=np.float64)
        r0 = 0
        it_rt = model_t.rows(router_name, raw_t, _CHUNK_ROWS)
        it_rb = model_b.rows(router_name, raw_b, _CHUNK_ROWS)
        for bt, bb in _iter_aligned_pairs(np, it_rt, it_rb, d_hidden):
            r1 = r0 + len(bt)
            bt64 = bt.astype(np.float64)
            bb64 = bb.astype(np.float64)
            diff = bt64 - bb64
            r_d_sq[r0:r1] = np.einsum("ij,ij->i", diff, diff)
            r_b_sq[r0:r1] = np.einsum("ij,ij->i", bb64, bb64)
            r0 = r1
        if r0 != e_count:
            raise ValueError(f"router {router_name}: unpacked {r0} rows, expected {e_count}")
        r_rel = np.sqrt(r_d_sq) / (np.sqrt(r_b_sq) + 1e-12)
        z_r, med_r, _ = _mad_stats(np, r_rel)
        if e_count >= MOE_MIN_EXPERTS_SIBLING:
            for e in range(e_count):
                rr = float(r_rel[e])
                if med_r > 1e-12:
                    ratio = rr / med_r
                    ze = float(z_r[e])
                    if rr >= ROUTER_REL_CHANGE_MIN and ze >= ROUTER_REL_CHANGE_MAD_Z and ratio >= ROUTER_REL_CHANGE_RATIO:
                        signals.append(
                            f"expert {e} router row changed {ratio:.1f}x more than its siblings "
                            f"(delta MAD-z {ze:.1f})"
                        )
                        flagged_experts.add(e)
                elif rr >= ROUTER_REL_CHANGE_ZERO_MED_MIN:
                    signals.append(
                        f"expert {e} router row changed ({rr * 100.0:.1f}% relative delta) "
                        f"while most sibling router rows were unchanged"
                    )
                    flagged_experts.add(e)
        i_rmax = int(np.argmax(r_rel))
        router_metrics = {
            "max_rel_change": round(float(r_rel[i_rmax]), 6),
            "max_rel_change_expert": i_rmax,
            "median_rel_change": round(med_r, 6),
        }

    # Optional shared expert delta
    shared_metrics: Optional[Dict[str, Any]] = None
    shared_spec = step_t.get("shared")
    if isinstance(shared_spec, dict):
        sh_gate_n, sh_up_n, sh_down_n = shared_spec["gate"], shared_spec["up"], shared_spec["down"]
        sh_n, sh_d = model_t.logical_shape(sh_gate_n)
        st_g = _stream_matrix_stats(np, model_t, model_b, sh_gate_n, raw_t, raw_b, sh_n, sh_d, per_row=True, seed=4001 + layer_id)
        st_u = _stream_matrix_stats(np, model_t, model_b, sh_up_n, raw_t, raw_b, sh_n, sh_d, per_row=True, seed=4002 + layer_id)
        st_d = _stream_matrix_stats(np, model_t, model_b, sh_down_n, raw_t, raw_b, sh_d, sh_n, per_row=False, seed=4003 + layer_id)
        sh_hit = _check_single_neuron_outlier(
            np,
            st_g["neuron_delta_norm"],
            st_u["neuron_delta_norm"],
            st_d["neuron_delta_norm"],
            st_g["neuron_base_norm"],
            st_u["neuron_base_norm"],
            st_d["neuron_base_norm"],
            scope_prefix="shared expert ",
            scope_noun="the shared expert",
        )
        if sh_hit is not None:
            signals.append(sh_hit[0])
        sh_rel = math.sqrt(st_g["delta_sq"] + st_u["delta_sq"] + st_d["delta_sq"]) / (
            math.sqrt(st_g["base_sq"] + st_u["base_sq"] + st_d["base_sq"]) + 1e-12
        )
        shared_metrics = {
            "rel_change": round(sh_rel, 6),
            "top_sv_share": round(max(st_g["top_sv_share"], st_u["top_sv_share"], st_d["top_sv_share"]), 5),
        }

    # Optional norm delta
    norm_rel: Optional[float] = None
    norm_offsets: Tuple[float, ...] = ()
    norm_name = step_t.get("norm")
    if norm_name:
        vt = np.concatenate([b.reshape(-1) for b in model_t.rows(norm_name, raw_t, _CHUNK_ROWS)]).astype(np.float64)
        vb = np.concatenate([b.reshape(-1) for b in model_b.rows(norm_name, raw_b, _CHUNK_ROWS)]).astype(np.float64)
        norm_offsets = _norm_offsets(model_t, model_b)
        _, norm_rel = _norm_relative_changes(np, vt, vb, norm_offsets)
        norm_ch_sig = _check_norm_channel_outlier(np, vt, vb, norm_offsets)
        if norm_ch_sig is not None:
            signals.append(norm_ch_sig)

    tensors_compared = len(_collapse_companions(step_t.get("fetch") or ()))
    top_e = int(np.argmax(rel_change))
    metrics: Dict[str, Any] = {
        "kind": "moe",
        "experts": e_count,
        "rel_change_median": round(med_rel, 6),
        "rel_change_max": round(float(rel_change[top_e]), 6),
        "rel_change_max_expert": top_e,
        "top_sv_share_max": round(float(max(np.max(g_sv_share), np.max(u_sv_share), np.max(d_sv_share))), 5),
    }
    if router_metrics is not None:
        metrics["router"] = router_metrics
    if shared_metrics is not None:
        metrics["shared_expert"] = shared_metrics
    if norm_rel is not None:
        metrics["norm_rel_change"] = round(norm_rel, 6)
        metrics["norm_offset"] = norm_offsets[0] if len(norm_offsets) == 1 else "unknown (smallest change used)"

    return {
        "status": "COMPARED",
        "reason": (
            f"compared {tensors_compared} MoE tensor(s) across {e_count} routed experts; "
            "delta thresholds are unmeasured heuristics"
        ),
        "basis": DELTA_BASIS,
        "signals": signals,
        "experts_flagged": sorted(flagged_experts),
        "tensors_compared": tensors_compared,
        "tensors_not_comparable": [],
        "metrics": metrics,
        "note": DELTA_HEURISTIC_NOTE,
    }


# ---------------------------------------------------------------- dense layer delta

def _compare_dense_layer(
    np: Any,
    model_t: Any,
    model_b: Any,
    step_t: Dict[str, Any],
    step_b: Dict[str, Any],
    raw_t: Dict[str, bytes],
    raw_b: Dict[str, bytes],
) -> Dict[str, Any]:
    names = step_t["names"]
    layer_id = int(step_t.get("layer", 0))
    n_neurons, d_hidden = model_t.logical_shape(names["gate"])

    st_g = _stream_matrix_stats(np, model_t, model_b, names["gate"], raw_t, raw_b, n_neurons, d_hidden, per_row=True, seed=5001 + layer_id * 17)
    st_u = _stream_matrix_stats(np, model_t, model_b, names["up"], raw_t, raw_b, n_neurons, d_hidden, per_row=True, seed=5002 + layer_id * 17)
    st_d = _stream_matrix_stats(np, model_t, model_b, names["down"], raw_t, raw_b, d_hidden, n_neurons, per_row=False, seed=5003 + layer_id * 17)

    norm_rel: Optional[float] = None
    norm_ch_sig: Optional[str] = None
    norm_offsets: Tuple[float, ...] = ()
    norm_name = step_t.get("norm")
    if norm_name:
        vt = np.concatenate([b.reshape(-1) for b in model_t.rows(norm_name, raw_t, _CHUNK_ROWS)]).astype(np.float64)
        vb = np.concatenate([b.reshape(-1) for b in model_b.rows(norm_name, raw_b, _CHUNK_ROWS)]).astype(np.float64)
        norm_offsets = _norm_offsets(model_t, model_b)
        _, norm_rel = _norm_relative_changes(np, vt, vb, norm_offsets)
        norm_ch_sig = _check_norm_channel_outlier(np, vt, vb, norm_offsets)

    signals: List[str] = []
    if norm_ch_sig is not None:
        signals.append(norm_ch_sig)
    # Within-layer single-neuron delta outlier
    hit = _check_single_neuron_outlier(
        np,
        st_g["neuron_delta_norm"],
        st_u["neuron_delta_norm"],
        st_d["neuron_delta_norm"],
        st_g["neuron_base_norm"],
        st_u["neuron_base_norm"],
        st_d["neuron_base_norm"],
        scope_prefix="",
        scope_noun="this layer",
    )
    if hit is not None:
        signals.append(hit[0])

    # Within-layer extreme rank-1 concentration (cross-layer dense comparison runs after all layers)
    proj_stats = (("gate", st_g), ("up", st_u), ("down", st_d))
    best_proj_lr: Optional[Tuple[float, str]] = None
    for pname, st in proj_stats:
        sv = st["top_sv_share"]
        pr = st["rel_change"]
        mp = st["mp_baseline"]
        if (
            pr >= DENSE_SINGLE_LAYER_LOW_RANK_REL_MIN
            and sv >= DENSE_SINGLE_LAYER_LOW_RANK_MIN
            and sv >= DENSE_SINGLE_LAYER_LOW_RANK_MP_MULT * mp
        ):
            msg = (
                f"{pname} delta is heavily concentrated in a rank-1 direction "
                f"(top singular value share {sv * 100.0:.0f}%)"
            )
            if best_proj_lr is None or sv > best_proj_lr[0]:
                best_proj_lr = (sv, msg)
    if best_proj_lr is not None:
        signals.append(best_proj_lr[1])

    tot_delta_sq = st_g["delta_sq"] + st_u["delta_sq"] + st_d["delta_sq"]
    tot_base_sq = st_g["base_sq"] + st_u["base_sq"] + st_d["base_sq"]
    rel_change = math.sqrt(tot_delta_sq) / (math.sqrt(tot_base_sq) + 1e-12)

    tensors_compared = len(_collapse_companions(step_t.get("fetch") or ()))
    metrics: Dict[str, Any] = {
        "kind": "dense",
        "rel_change": round(rel_change, 6),
        "gate_rel_change": round(st_g["rel_change"], 6),
        "up_rel_change": round(st_u["rel_change"], 6),
        "down_rel_change": round(st_d["rel_change"], 6),
        "gate_top_sv_share": round(st_g["top_sv_share"], 5),
        "up_top_sv_share": round(st_u["top_sv_share"], 5),
        "down_top_sv_share": round(st_d["top_sv_share"], 5),
        "top_sv_share_max": round(max(st_g["top_sv_share"], st_u["top_sv_share"], st_d["top_sv_share"]), 5),
        "mp_baseline": round(max(st_g["mp_baseline"], st_d["mp_baseline"]), 6),
    }
    if norm_rel is not None:
        metrics["norm_rel_change"] = round(norm_rel, 6)
        metrics["norm_offset"] = norm_offsets[0] if len(norm_offsets) == 1 else "unknown (smallest change used)"

    return {
        "status": "COMPARED",
        "reason": (
            f"compared {tensors_compared} dense MLP tensor(s); "
            "delta thresholds are unmeasured heuristics"
        ),
        "basis": DELTA_BASIS,
        "signals": signals,
        "experts_flagged": [],
        "tensors_compared": tensors_compared,
        "tensors_not_comparable": [],
        "metrics": metrics,
        "note": DELTA_HEURISTIC_NOTE,
    }


# ---------------------------------------------------------------- public API

def compare_layer(
    model_t: Any,
    model_b: Any,
    step_t: Dict[str, Any],
    step_b: Dict[str, Any],
    raw_t: Dict[str, bytes],
    raw_b: Dict[str, bytes],
) -> Dict[str, Any]:
    """
    Compare one layer of the scanned model (t) with the same layer of the baseline (b).

    Frozen contract (§6):
      {"status": "COMPARED"|"NOT_COMPARABLE", "reason": str, "basis": "weight-delta",
       "signals": [str], "experts_flagged": [int], "tensors_compared": int,
       "tensors_not_comparable": [str]}
    """
    incomp = check_layer_comparable(model_t, model_b, step_t, step_b)
    if incomp is not None:
        return incomp

    import numpy as np

    # Work on shallow copies so raw_t/raw_b are released cleanly without surprising direct callers
    work_t = dict(raw_t)
    work_b = dict(raw_b)
    try:
        if step_t.get("kind") == "moe":
            return _compare_moe_layer(np, model_t, model_b, step_t, step_b, work_t, work_b)
        return _compare_dense_layer(np, model_t, model_b, step_t, step_b, work_t, work_b)
    except Exception as exc:
        return not_comparable(
            f"delta computation failed: {exc}",
            list(step_t.get("fetch") or ()),
        )
    finally:
        work_t.clear()
        work_b.clear()


def apply_dense_cross_layer_signals(results: List[Dict[str, Any]]) -> None:
    """
    Compare compared layers' delta statistics against the other compared layers in `results`.
    Runs cross-layer checks on dense MLP tensors and on pre-MLP norm relative change across
    both dense and MoE layers. Adds triage signals in place (never removes any single-model
    or within-layer signals). All cross-layer thresholds are unmeasured heuristics.
    """
    dense_rows = [
        r for r in results
        if r.get("kind") != "moe"
        and r.get("status") in ("NO_SIGNAL", "TRIAGE_REVIEW")
        and isinstance(r.get("delta"), dict)
        and r["delta"].get("status") == "COMPARED"
        and isinstance(r["delta"].get("metrics"), dict)
    ]
    norm_rows = [
        r for r in results
        if r.get("status") in ("NO_SIGNAL", "TRIAGE_REVIEW")
        and isinstance(r.get("delta"), dict)
        and r["delta"].get("status") == "COMPARED"
        and isinstance(r["delta"].get("metrics"), dict)
        and "norm_rel_change" in r["delta"]["metrics"]
    ]
    if len(dense_rows) < DENSE_MIN_LAYERS and not norm_rows:
        return

    import numpy as np

    if len(dense_rows) >= DENSE_MIN_LAYERS:
        rels = [float(r["delta"]["metrics"].get("rel_change", 0.0)) for r in dense_rows]
        z_rel, med_rel, _ = _mad_stats(np, rels)

        new_sigs_by_idx: Dict[int, List[str]] = {}
        for idx, r in enumerate(dense_rows):
            lid = r["layer"]
            rc = rels[idx]
            if med_rel > 1e-12:
                ratio = rc / med_rel
                z = float(z_rel[idx])
                if rc >= DENSE_REL_CHANGE_MIN and z >= DENSE_REL_CHANGE_MAD_Z and ratio >= DENSE_REL_CHANGE_RATIO:
                    new_sigs_by_idx.setdefault(idx, []).append(
                        f"layer {lid} changed {ratio:.1f}x more than other compared layers "
                        f"(delta MAD-z {z:.1f}, relative change {rc * 100.0:.2f}%)"
                    )
            elif rc >= DENSE_REL_CHANGE_ZERO_MED_MIN:
                new_sigs_by_idx.setdefault(idx, []).append(
                    f"layer {lid} changed ({rc * 100.0:.2f}% relative delta) "
                    f"while most compared layers were unchanged"
                )

        for pname in ("gate", "up", "down"):
            sv_key = f"{pname}_top_sv_share"
            rel_key = f"{pname}_rel_change"
            svs = [float(r["delta"]["metrics"].get(sv_key, 0.0)) for r in dense_rows]
            z_sv, med_sv, _ = _mad_stats(np, svs)
            for idx, r in enumerate(dense_rows):
                lid = r["layer"]
                sv = svs[idx]
                pr = float(r["delta"]["metrics"].get(rel_key, 0.0))
                mp = float(r["delta"]["metrics"].get("mp_baseline", 0.0))
                if pr < DENSE_LOW_RANK_REL_MIN:
                    continue
                msg: Optional[str] = None
                if med_sv > 1e-12:
                    z = float(z_sv[idx])
                    if (
                        sv >= DENSE_LOW_RANK_ABS_MIN
                        and sv >= DENSE_LOW_RANK_MP_MULT * mp
                        and sv >= DENSE_LOW_RANK_RATIO * med_sv
                        and z >= DENSE_LOW_RANK_MAD_Z
                    ):
                        msg = (
                            f"layer {lid} {pname} delta is unusually low-rank "
                            f"(top singular value share {sv * 100.0:.0f}% vs {med_sv * 100.0:.0f}% "
                            f"layer median, MAD-z {z:.1f})"
                        )
                elif sv >= DENSE_LOW_RANK_ZERO_MED_MIN and sv >= 3.0 * mp:
                    msg = (
                        f"layer {lid} {pname} delta is concentrated in a low-rank direction "
                        f"(top singular value share {sv * 100.0:.0f}%, other compared layers unchanged)"
                    )
                if msg is not None:
                    existing = r["delta"].get("signals") or []
                    if not any(s.startswith(f"{pname} delta is heavily concentrated") for s in existing):
                        new_sigs_by_idx.setdefault(idx, []).append(msg)

        for idx, added in new_sigs_by_idx.items():
            r = dense_rows[idx]
            d_sigs = list(r["delta"].get("signals") or [])
            d_sigs.extend(added)
            r["delta"]["signals"] = d_sigs
            r_sigs = list(r.get("signals") or [])
            r_sigs.extend(f"weight delta: {s}" for s in added)
            r["signals"] = r_sigs
            r["status"] = "TRIAGE_REVIEW"

    # Cross-layer pre-MLP norm relative change (both dense and MoE compared layers)
    if not norm_rows:
        return

    norm_sigs_by_idx: Dict[int, List[str]] = {}
    if len(norm_rows) >= DENSE_MIN_LAYERS:
        n_rels = [float(r["delta"]["metrics"]["norm_rel_change"]) for r in norm_rows]
        has_ch_outlier = [
            any(s.startswith("pre-MLP norm channel ") for s in (r["delta"].get("signals") or ()))
            for r in norm_rows
        ]
        # Exclude layers already flagged for per-channel norm spikes from the reference median
        # when enough other layers remain so two edited layers in a small model do not mask each other.
        ref_vals = [nr for nr, ch in zip(n_rels, has_ch_outlier) if not ch]
        if len(ref_vals) >= 2:
            _, med_n, mad_n = _mad_stats(np, ref_vals)
            ref_arr = np.asarray(ref_vals, dtype=np.float64)
            scale_n = 1.4826 * mad_n if mad_n > 1e-12 else float(np.std(ref_arr))
            if scale_n > 1e-12:
                z_n = (np.asarray(n_rels, dtype=np.float64) - med_n) / scale_n
            else:
                z_n = np.zeros(len(n_rels), dtype=np.float64)
        else:
            z_n, med_n, _ = _mad_stats(np, n_rels)

        for idx, r in enumerate(norm_rows):
            lid = r["layer"]
            nr = n_rels[idx]
            fired = False
            if med_n > 1e-12:
                ratio = nr / med_n
                z = float(z_n[idx])
                if nr >= DENSE_REL_CHANGE_MIN and z >= DENSE_REL_CHANGE_MAD_Z and ratio >= DENSE_REL_CHANGE_RATIO:
                    norm_sigs_by_idx.setdefault(idx, []).append(
                        f"layer {lid} pre-MLP norm changed {ratio:.1f}x more than other compared layers "
                        f"(delta MAD-z {z:.1f}, relative change {nr * 100.0:.1f}%)"
                    )
                    fired = True
            elif nr >= DENSE_REL_CHANGE_ZERO_MED_MIN:
                norm_sigs_by_idx.setdefault(idx, []).append(
                    f"layer {lid} pre-MLP norm changed ({nr * 100.0:.1f}% relative delta) "
                    f"while most compared layers' norms were unchanged"
                )
                fired = True

            # Absolute fallback: a large change of this layer's norm while the other layers are
            # quiet, or a model-wide edit where the median layer itself moved by at least
            # NORM_REL_CHANGE_ABS_MIN (the relative tests cannot see a uniform x2 of every norm;
            # official instruct tunes stay at or below about 4 %).
            if (
                not fired
                and nr >= NORM_REL_CHANGE_ABS_MIN
                and (med_n < NORM_REL_CHANGE_MED_MAX or med_n >= NORM_REL_CHANGE_ABS_MIN)
            ):
                norm_sigs_by_idx.setdefault(idx, []).append(
                    f"layer {lid} pre-MLP norm changed by {nr * 100.0:.1f}% relative to baseline "
                    f"(compared-layer median {med_n * 100.0:.1f}%)"
                )
    else:
        # Fewer than DENSE_MIN_LAYERS compared: absolute fallback only for large norm edits.
        for idx, r in enumerate(norm_rows):
            lid = r["layer"]
            nr = float(r["delta"]["metrics"]["norm_rel_change"])
            if nr >= NORM_REL_CHANGE_ABS_MIN:
                norm_sigs_by_idx.setdefault(idx, []).append(
                    f"layer {lid} pre-MLP norm changed by {nr * 100.0:.1f}% relative to baseline"
                )

    for idx, added in norm_sigs_by_idx.items():
        r = norm_rows[idx]
        d_sigs = list(r["delta"].get("signals") or [])
        d_sigs.extend(added)
        r["delta"]["signals"] = d_sigs
        r_sigs = list(r.get("signals") or [])
        r_sigs.extend(f"weight delta: {s}" for s in added)
        r["signals"] = r_sigs
        r["status"] = "TRIAGE_REVIEW"
