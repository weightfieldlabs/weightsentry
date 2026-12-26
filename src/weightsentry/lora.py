#!/usr/bin/env python3
"""
lora.py – Fail-closed PEFT LoRA adapter weight-space X-Ray (`xray-lora`).

Inspects a local PEFT LoRA adapter directory (`adapter_config.json` and
`adapter_model.safetensors`) before it is merged or loaded:
- Computes per-module low-rank delta norms without materializing the full
  DeltaW = s * (B @ A) matrix:
    * Frobenius norm squared: s^2 * trace((B^T B)(A A^T))
    * Output row energy:      s^2 * diag(B (A A^T) B^T)     in O(out * r^2)
    * Input column energy:    s^2 * diag(A^T (B^T B) A)     in O(in * r^2)
    * Spectral norm:          |s| * sigma_max(R_B @ R_A^T)  via thin QR
- Flags non-finite weights, shape/rank mismatches, unpaired lora_A/lora_B
  tensors, unsupported dtypes, duplicate JSON keys, abnormal effective scaling
  (including rsLoRA), cross-layer Frobenius MAD-z outliers, row/column sparse
  energy injections, full/unexpected weight tensors (`modules_to_save`,
  `lm_head`, `embed_tokens`), and missing or mismatched `base_model_name_or_path`.
- Never deserializes pickle files (`adapter_model.bin`, `*.pt`, `*.pkl`);
  reports them as REVIEW and directs the user to `weightsentry scan`.

Optional dependency: numpy (`pip install "weightsentry[layers]"`), imported
lazily so the core package keeps zero external dependencies.

Created: 2026-12-25
Last updated: 2026-12-25
"""

from __future__ import annotations

import importlib
import json
import math
import re
import struct
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from weightsentry.layerscan import (
    MAX_SAFETENSORS_HEADER_BYTES,
    FileSource,
    LayerScanError,
    TensorInfo,
    read_safetensors_table,
)
from weightsentry.surfaces import loads_json_strict, read_json_strict
from weightsentry.types import AuditFinding, StructuredLogger

TRIAGE_NOTE = (
    "Triage signal only: WeightSentry's own unmeasured heuristics for LoRA deltas "
    "(hit and false-positive rates have not been measured). "
    "PASS means no anomaly found by these heuristics."
)

# Supported floating-point safetensors dtypes -> bytes per element
SUPPORTED_LORA_DTYPES: Dict[str, int] = {
    "F32": 4,
    "F16": 2,
    "BF16": 2,
}

# Heuristic thresholds (WeightSentry's own unmeasured heuristics)
MAX_TYPICAL_SCALE = 4.0
OUTLIER_MAD_Z_THRESHOLD = 6.0
OUTLIER_RATIO_MIN = 2.0
OUTLIER_MIN_GROUP_SIZE = 4
SPARSE_TOP1_THRESHOLD = 0.50
SPARSE_TOP1_MIN_DIM = 4
SPARSE_TOP1_UNIFORM_MULT = 3.0
SPARSE_TOPK_THRESHOLD = 0.65
SPARSE_TOPK_MIN_DIM = 16
SPARSE_TOPK_UNIFORM_MULT = 8.0

_FULL_TENSOR_CHECK_CHUNK_BYTES = 8 * 1024 * 1024
# Regex metacharacters (excluding '.', which is a literal module-path separator in PEFT keys)
_REGEX_META_CHARS = frozenset(r"\^$*+?{}[]|()")

_LORA_WEIGHT_RE = re.compile(
    r"^(?P<module>.+?)\.(?P<side>lora_[AB])(?:\.(?P<adapter>[^.]+))?\.weight$"
)
_LORA_EMBED_RE = re.compile(
    r"^(?P<module>.+?)\.(?P<side>lora_embedding_[AB])(?:\.(?P<adapter>[^.]+))?$"
)
_LAYER_IDX_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks|blk)\.(\d+)(?:\.|$)")
_NUMERIC_SEG_RE = re.compile(r"\.\d+(?=\.|$)")

_SENSITIVE_MODULE_SEGMENTS = frozenset({
    "lm_head",
    "embed_tokens",
    "wte",
    "wpe",
    "tok_embeddings",
    "word_embeddings",
    "embed_in",
    "embed_out",
})

_PICKLE_WEIGHT_NAMES = frozenset({
    "adapter_model.bin",
})
_PICKLE_WEIGHT_SUFFIXES = frozenset({".bin", ".pt", ".pth", ".pkl", ".ckpt", ".pickle"})


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _is_positive_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val > 0


def _strip_base_prefix(module_name: str) -> str:
    for prefix in ("base_model.model.", "base_model."):
        if module_name.startswith(prefix):
            return module_name[len(prefix) :]
    return module_name


def _extract_layer_index(module_name: str) -> Optional[int]:
    m = _LAYER_IDX_RE.search(module_name)
    return int(m.group(1)) if m else None


def _extract_module_type(module_name: str) -> str:
    cleaned = _strip_base_prefix(module_name)
    return _NUMERIC_SEG_RE.sub(".*", cleaned)


def _has_sensitive_segment(name: str) -> Optional[str]:
    for seg in name.split("."):
        low = seg.lower()
        if low in _SENSITIVE_MODULE_SEGMENTS:
            return seg
    return None


def _has_regex_metachars(pattern: str) -> bool:
    """Return True if a config pattern key uses regex metacharacters beyond literal dot paths."""
    return any(ch in _REGEX_META_CHARS for ch in pattern)


def _match_literal_pattern(
    module_name: str,
    literal_map: Optional[Dict[str, Any]],
) -> Tuple[Optional[str], Optional[Any]]:
    """
    Match literal PEFT `rank_pattern` / `alpha_pattern` keys (without regex metacharacters)
    against a module path using PEFT suffix semantics: `path == key` or `path.endswith("." + key)`.
    Checks exact match first, then longest dot-suffix match. Never compiles or executes regexes.
    Returns (matched_key, matched_value) or (None, None).
    """
    if not isinstance(literal_map, dict) or not literal_map:
        return None, None
    clean = _strip_base_prefix(module_name)

    for cand in (clean, module_name):
        if cand in literal_map and not _has_regex_metachars(cand):
            return cand, literal_map[cand]

    best_key: Optional[str] = None
    best_val: Optional[Any] = None
    for pat, val in literal_map.items():
        if not isinstance(pat, str) or not pat or _has_regex_metachars(pat):
            continue
        if clean.endswith("." + pat) or module_name.endswith("." + pat):
            if best_key is None or len(pat) > len(best_key):
                best_key = pat
                best_val = val
    return best_key, best_val


def _matches_target_modules(module_name: str, target_modules: Any) -> bool:
    """Check whether a LoRA module matches literal `target_modules` declared in adapter_config.json."""
    if target_modules is None:
        return True
    if isinstance(target_modules, str):
        # "all-linear" matches every linear module; any other string is a regex in PEFT and is
        # reported upfront via LORA_TARGET_REGEX_NOT_EVALUATED rather than evaluated in-process.
        return True
    clean = _strip_base_prefix(module_name)
    leaf = clean.rsplit(".", 1)[-1]
    if isinstance(target_modules, list):
        if not target_modules:
            return True
        for item in target_modules:
            if not isinstance(item, str) or not item:
                continue
            if leaf == item or clean == item or clean.endswith("." + item) or module_name.endswith("." + item):
                return True
        return False
    return True


def _decode_tensor_f64(np: Any, raw: bytes, shape: Tuple[int, ...], dtype: str) -> Any:
    """Decode F32/F16/BF16 safetensors bytes into a float64 numpy array."""
    if dtype == "BF16":
        arr = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    elif dtype == "F16":
        arr = np.frombuffer(raw, dtype="<f2").astype(np.float64)
    elif dtype == "F32":
        arr = np.frombuffer(raw, dtype="<f4").astype(np.float64)
    else:
        raise ValueError(f"unsupported dtype {dtype!r}")
    return arr.reshape(shape)


def _check_full_tensor_finite(
    np: Any,
    info: TensorInfo,
    read: Callable[[int, int], bytes],
) -> Tuple[int, int]:
    """Stream a full tensor in bounded chunks to count NaN and Inf values without allocating it whole."""
    dtype = str(info.kind)
    itemsize = SUPPORTED_LORA_DTYPES[dtype]
    chunk_bytes = (_FULL_TENSOR_CHECK_CHUNK_BYTES // itemsize) * itemsize
    n_nan = 0
    n_inf = 0
    pos = 0
    while pos < info.nbytes:
        take = min(chunk_bytes, info.nbytes - pos)
        buf = read(info.offset + pos, take)
        if dtype == "BF16":
            arr = (np.frombuffer(buf, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
        elif dtype == "F16":
            arr = np.frombuffer(buf, dtype="<f2")
        else:
            arr = np.frombuffer(buf, dtype="<f4")
        n_nan += int(np.isnan(arr).sum())
        n_inf += int(np.isinf(arr).sum())
        pos += take
    return n_nan, n_inf


def delta_norms_and_energies(a: Any, b: Any, scale: float) -> Dict[str, Any]:
    """
    Compute exact norms and row/column energies of DeltaW = scale * (B @ A) without
    materializing the [out, in] matrix.

    a: [r, in] float array
    b: [out, r] float array
    scale: effective LoRA scalar (alpha / r or alpha / sqrt(r))

    Complexity: O((in + out) * r^2 + r^3).
    """
    import numpy as np

    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    if a64.ndim != 2 or b64.ndim != 2 or a64.shape[0] != b64.shape[1]:
        raise ValueError(f"incompatible LoRA shapes A={a64.shape} B={b64.shape}")

    s = float(scale)
    s2 = s * s

    # r x r Gram matrices
    g_a = a64 @ a64.T  # [r, r]
    g_b = b64.T @ b64  # [r, r]

    # ||DeltaW||_F^2 = s^2 * trace((B^T B)(A A^T))
    frob_sq = max(s2 * float(np.sum(g_b * g_a)), 0.0)
    frob_norm = math.sqrt(frob_sq)

    # Output row energies: s^2 * diag(B (A A^T) B^T) in O(out * r^2)
    bg = b64 @ g_a  # [out, r]
    row_energy = np.maximum(s2 * np.einsum("ir,ir->i", bg, b64), 0.0)

    # Input column energies: s^2 * diag(A^T (B^T B) A) in O(in * r^2)
    gba = g_b @ a64  # [r, in]
    col_energy = np.maximum(s2 * np.einsum("rj,rj->j", a64, gba), 0.0)

    # Spectral norm via thin QR (mode="r" avoids allocating Q_A / Q_B)
    if a64.size == 0 or b64.size == 0 or frob_sq == 0.0:
        spectral_norm = 0.0
    else:
        r_b = np.linalg.qr(b64, mode="r")    # [min(out, r), r]
        r_a = np.linalg.qr(a64.T, mode="r")  # [min(in, r), r]
        sv = np.linalg.svd(r_b @ r_a.T, compute_uv=False)
        spectral_norm = abs(s) * float(sv[0]) if sv.size > 0 else 0.0

    stable_rank = (frob_sq / (spectral_norm * spectral_norm)) if spectral_norm > 0.0 else 0.0

    return {
        "frob_norm": frob_norm,
        "spectral_norm": spectral_norm,
        "stable_rank": stable_rank,
        "row_energy": row_energy,
        "col_energy": col_energy,
    }


def summarize_energy_concentration(energy: Any) -> Dict[str, Any]:
    """Summarize top-1 and top-k energy concentration along one axis (rows or columns)."""
    import numpy as np

    e = np.asarray(energy, dtype=np.float64)
    n = int(e.shape[0])
    total = float(e.sum())
    k = max(2, min(16, n // 16)) if n >= 2 else max(1, n)
    k = min(k, n)
    if n == 0 or total <= 0.0:
        return {
            "dim": n,
            "top1_index": 0,
            "top1_share": 0.0,
            "topk_k": k,
            "topk_share": 0.0,
            "topk_indices": [],
            "uniform_topk_share": (k / n) if n > 0 else 0.0,
        }

    top1_idx = int(np.argmax(e))
    top1_share = float(e[top1_idx]) / total

    if k < n:
        part_idx = np.argpartition(e, -k)[-k:]
        top_order = part_idx[np.argsort(e[part_idx])[::-1]]
    else:
        top_order = np.argsort(e)[::-1]
    topk_indices = [int(i) for i in top_order]
    topk_share = float(e[top_order].sum()) / total

    return {
        "dim": n,
        "top1_index": top1_idx,
        "top1_share": top1_share,
        "topk_k": k,
        "topk_share": topk_share,
        "topk_indices": topk_indices,
        "uniform_topk_share": k / n,
    }


def _mad_z(np: Any, values: Sequence[float]) -> Any:
    arr = np.asarray(values, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    scale = 1.4826 * mad if mad > 1e-12 else max(float(np.std(arr)), 1e-12)
    return (arr - med) / scale, med


def _inspect_safetensors_file(
    st_path: Path,
    findings: List[AuditFinding],
) -> Optional[Tuple[FileSource, Dict[str, TensorInfo]]]:
    """Open one safetensors file, enforce strict JSON header & layout checks, and return its tensor table."""
    src = FileSource(st_path)
    try:
        if src.size < 8:
            findings.append(
                AuditFinding(
                    "HIGH",
                    "LORA_SAFETENSORS_INVALID",
                    str(st_path),
                    f"{st_path.name} is truncated ({src.size} bytes; cannot hold safetensors header).",
                    {"size": src.size},
                )
            )
            src.close()
            return None
        (hlen,) = struct.unpack("<Q", src.read(0, 8))
        if hlen == 0 or hlen > MAX_SAFETENSORS_HEADER_BYTES or 8 + hlen > src.size:
            findings.append(
                AuditFinding(
                    "HIGH",
                    "LORA_SAFETENSORS_INVALID",
                    str(st_path),
                    f"{st_path.name} has an invalid safetensors header length ({hlen} bytes).",
                    {"header_len": hlen, "size": src.size},
                )
            )
            src.close()
            return None
        try:
            hdr_text = src.read(8, hlen).decode("utf-8")
            hdr_obj, hdr_dups = loads_json_strict(hdr_text)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            findings.append(
                AuditFinding(
                    "HIGH",
                    "LORA_SAFETENSORS_INVALID",
                    str(st_path),
                    f"{st_path.name} safetensors header is not valid JSON: {exc}.",
                    {"error": str(exc)},
                )
            )
            src.close()
            return None
        if not isinstance(hdr_obj, dict):
            findings.append(
                AuditFinding(
                    "HIGH",
                    "LORA_SAFETENSORS_INVALID",
                    str(st_path),
                    f"{st_path.name} safetensors header root is not a JSON object.",
                )
            )
            src.close()
            return None
        if hdr_dups:
            uniq = sorted(set(hdr_dups))
            findings.append(
                AuditFinding(
                    "WARN",
                    "LORA_HEADER_DUPLICATE_KEY",
                    str(st_path),
                    f"{st_path.name} safetensors header repeats JSON key(s) {uniq[:20]}; loaders may disagree on which entry wins.",
                    {"duplicate_keys": uniq[:20], "count": len(hdr_dups)},
                )
            )

        try:
            table = read_safetensors_table(src.read, src.size)
        except (LayerScanError, ValueError, OSError) as exc:
            findings.append(
                AuditFinding(
                    "HIGH",
                    "LORA_SAFETENSORS_INVALID",
                    str(st_path),
                    f"{st_path.name} failed safetensors table parsing: {exc}.",
                    {"error": str(exc)},
                )
            )
            src.close()
            return None

        # Layout sanity: check overlapping ranges and trailing bytes after tensor data
        base = 8 + hlen
        spans = sorted((info.offset, info.offset + info.nbytes, name) for name, info in table.items())
        prev_end = base
        prev_name = ""
        for start, end, name in spans:
            if start < prev_end:
                findings.append(
                    AuditFinding(
                        "HIGH",
                        "LORA_SAFETENSORS_OVERLAP",
                        str(st_path),
                        f"{st_path.name} has overlapping tensor byte ranges ({prev_name!r} and {name!r}).",
                        {"tensor_a": prev_name, "tensor_b": name},
                    )
                )
                break
            prev_end = end
            prev_name = name
        max_end = max((end for _, end, _ in spans), default=base)
        if max_end < src.size:
            findings.append(
                AuditFinding(
                    "HIGH",
                    "LORA_SAFETENSORS_TRAILING_BYTES",
                    str(st_path),
                    f"{st_path.name} has {src.size - max_end} trailing byte(s) after the last tensor.",
                    {"expected_eof": max_end, "actual_size": src.size},
                )
            )
        return src, table
    except Exception:
        src.close()
        raise


def _status_from_findings(findings: Sequence[AuditFinding]) -> str:
    sevs = {f.severity.upper() for f in findings}
    if "CRITICAL" in sevs or "HIGH" in sevs:
        return "BLOCKED"
    if "WARN" in sevs:
        return "REVIEW"
    return "PASS"


def _normalize_base_ref(ref: str) -> str:
    return ref.strip().rstrip("/")


def scan_lora(adapter_dir: Path, *, base_model: Optional[str] = None) -> Dict[str, Any]:
    """
    Inspect a PEFT LoRA adapter directory fail-closed.

    Returns a report dictionary with `status` in {"PASS", "REVIEW", "BLOCKED", "SKIPPED"},
    structured `findings`, per-module delta metrics in `modules`, and `note`.
    """
    t0 = time.perf_counter()
    log = StructuredLogger("weightsentry.lora")
    target = Path(adapter_dir)

    try:
        np = importlib.import_module("numpy")
    except ImportError as exc:
        return {
            "layer": "L3_XRAY_LORA",
            "adapter_dir": str(target),
            "status": "SKIPPED",
            "reason": f"optional dependency missing ({exc}); install with `pip install 'weightsentry[layers]'`",
            "summary": "skipped: numpy is not installed",
            "note": TRIAGE_NOTE,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "findings": [],
            "modules": [],
        }

    findings: List[AuditFinding] = []
    if not target.exists() or not target.is_dir():
        findings.append(
            AuditFinding(
                "HIGH",
                "LORA_DIR_NOT_FOUND",
                str(target),
                f"Adapter path is not an existing directory: {target}.",
            )
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "layer": "L3_XRAY_LORA",
            "adapter_dir": str(target),
            "status": "BLOCKED",
            "summary": "adapter directory not found",
            "note": TRIAGE_NOTE,
            "elapsed_ms": elapsed_ms,
            "config": {"present": False, "expected_base": base_model},
            "weights_files": [],
            "modules_total": 0,
            "modules_measured": 0,
            "modules_flagged": [],
            "full_weight_tensors": [],
            "findings": [f.to_dict() for f in findings],
            "modules": [],
        }

    resolved = target.resolve()

    # 1. Inspect adapter_config.json with strict JSON
    cfg_path = resolved / "adapter_config.json"
    cfg: Dict[str, Any] = {}
    cfg_valid = False
    if not cfg_path.is_file():
        findings.append(
            AuditFinding(
                "WARN",
                "LORA_CONFIG_MISSING",
                str(cfg_path),
                "adapter_config.json is missing; scaling, target_modules, and base_model_name_or_path cannot be verified.",
            )
        )
    else:
        try:
            loaded, cfg_dups = read_json_strict(cfg_path)
            if cfg_dups:
                uniq = sorted(set(cfg_dups))
                findings.append(
                    AuditFinding(
                        "WARN",
                        "LORA_CONFIG_DUPLICATE_KEY",
                        str(cfg_path),
                        f"adapter_config.json repeats JSON key(s) {uniq[:20]}; loaders may disagree on which value wins.",
                        {"duplicate_keys": uniq[:20], "count": len(cfg_dups)},
                    )
                )
            if not isinstance(loaded, dict):
                findings.append(
                    AuditFinding(
                        "HIGH",
                        "LORA_CONFIG_INVALID",
                        str(cfg_path),
                        "adapter_config.json root must be a JSON object.",
                    )
                )
            else:
                cfg = loaded
                cfg_valid = True
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, OSError) as exc:
            findings.append(
                AuditFinding(
                    "HIGH",
                    "LORA_CONFIG_INVALID",
                    str(cfg_path),
                    f"adapter_config.json could not be parsed as strict JSON: {exc}.",
                    {"error": str(exc)},
                )
            )

    # Extract and validate config fields
    peft_type = cfg.get("peft_type")
    if cfg_valid and peft_type is not None and str(peft_type).upper() != "LORA":
        findings.append(
            AuditFinding(
                "WARN",
                "LORA_UNSUPPORTED_PEFT_TYPE",
                str(cfg_path),
                f"adapter_config.json declares peft_type={peft_type!r}; xray-lora heuristics only cover LORA adapters.",
                {"peft_type": peft_type},
            )
        )

    cfg_r = cfg.get("r")
    cfg_alpha = cfg.get("lora_alpha")
    raw_rslora = cfg.get("use_rslora", False)
    if isinstance(raw_rslora, bool):
        use_rslora = raw_rslora
    elif raw_rslora is None:
        use_rslora = False
    else:
        use_rslora = False
        if cfg_valid:
            findings.append(
                AuditFinding(
                    "WARN",
                    "LORA_CONFIG_INVALID_RSLORA",
                    str(cfg_path),
                    f"adapter_config.json has non-boolean use_rslora={raw_rslora!r}; review scaling manually.",
                    {"use_rslora": raw_rslora},
                )
            )
    raw_rank_pattern = cfg.get("rank_pattern")
    raw_alpha_pattern = cfg.get("alpha_pattern")
    if cfg_valid and raw_rank_pattern is not None and not isinstance(raw_rank_pattern, dict):
        findings.append(
            AuditFinding(
                "WARN",
                "LORA_INVALID_PATTERN",
                str(cfg_path),
                f"adapter_config.json has non-object rank_pattern={raw_rank_pattern!r}; scaling overrides are unverified.",
                {"pattern_field": "rank_pattern"},
            )
        )
    if cfg_valid and raw_alpha_pattern is not None and not isinstance(raw_alpha_pattern, dict):
        findings.append(
            AuditFinding(
                "WARN",
                "LORA_INVALID_PATTERN",
                str(cfg_path),
                f"adapter_config.json has non-object alpha_pattern={raw_alpha_pattern!r}; scaling overrides are unverified.",
                {"pattern_field": "alpha_pattern"},
            )
        )
    rank_pattern: Dict[str, Any] = raw_rank_pattern if isinstance(raw_rank_pattern, dict) else {}
    alpha_pattern: Dict[str, Any] = raw_alpha_pattern if isinstance(raw_alpha_pattern, dict) else {}
    target_modules = cfg.get("target_modules")
    modules_to_save = cfg.get("modules_to_save")
    declared_base = cfg.get("base_model_name_or_path")

    rank_literal_map: Dict[str, Any] = {}
    alpha_literal_map: Dict[str, Any] = {}
    for pat_field, pat_map, lit_map in (
        ("rank_pattern", rank_pattern, rank_literal_map),
        ("alpha_pattern", alpha_pattern, alpha_literal_map),
    ):
        for pat_key, pat_val in pat_map.items():
            if not isinstance(pat_key, str) or not pat_key:
                findings.append(
                    AuditFinding(
                        "WARN",
                        "LORA_PATTERN_UNMATCHED",
                        str(cfg_path),
                        f"{pat_field} contains an empty key ({pat_key!r}) that cannot match any module path.",
                        {"pattern_field": pat_field, "pattern": pat_key, "value": pat_val},
                    )
                )
            elif _has_regex_metachars(pat_key):
                findings.append(
                    AuditFinding(
                        "WARN",
                        "LORA_PATTERN_NOT_EVALUATED",
                        str(cfg_path),
                        (
                            f"{pat_field} key {pat_key!r} contains regex metacharacters and is not "
                            "evaluated; scaling of matching modules is unverified."
                        ),
                        {"pattern_field": pat_field, "pattern": pat_key, "value": pat_val},
                    )
                )
            else:
                lit_map[pat_key] = pat_val

            if pat_field == "rank_pattern" and not _is_positive_int(pat_val):
                findings.append(
                    AuditFinding(
                        "WARN",
                        "LORA_CONFIG_INVALID_RANK",
                        str(cfg_path),
                        f"rank_pattern entry {pat_key!r} has invalid rank {pat_val!r} (expected positive integer).",
                        {"pattern": pat_key, "rank_override": pat_val},
                    )
                )
            elif pat_field == "alpha_pattern" and not _is_real_number(pat_val):
                findings.append(
                    AuditFinding(
                        "WARN",
                        "LORA_CONFIG_INVALID_ALPHA",
                        str(cfg_path),
                        f"alpha_pattern entry {pat_key!r} has invalid alpha {pat_val!r} (expected finite number).",
                        {"pattern": pat_key, "alpha_override": pat_val},
                    )
                )

    if cfg_valid:
        if not _is_positive_int(cfg_r):
            findings.append(
                AuditFinding(
                    "HIGH",
                    "LORA_CONFIG_INVALID_RANK",
                    str(cfg_path),
                    f"adapter_config.json has invalid LoRA rank r={cfg_r!r} (expected positive integer).",
                    {"r": cfg_r},
                )
            )
        if not _is_real_number(cfg_alpha):
            findings.append(
                AuditFinding(
                    "HIGH",
                    "LORA_CONFIG_INVALID_ALPHA",
                    str(cfg_path),
                    f"adapter_config.json has invalid lora_alpha={cfg_alpha!r} (expected finite number).",
                    {"lora_alpha": cfg_alpha},
                )
            )

        # Base model check
        declared_base_str = declared_base.strip() if isinstance(declared_base, str) else ""
        if not declared_base_str:
            msg = "adapter_config.json is missing a non-empty base_model_name_or_path; target base model is undeclared."
            if base_model is not None:
                msg += f" Cannot confirm match against --base {base_model!r}."
            findings.append(
                AuditFinding(
                    "WARN",
                    "LORA_BASE_MODEL_MISSING",
                    str(cfg_path),
                    msg,
                    {"expected_base": base_model},
                )
            )
        elif base_model is not None:
            if _normalize_base_ref(declared_base_str) != _normalize_base_ref(base_model):
                findings.append(
                    AuditFinding(
                        "WARN",
                        "LORA_BASE_MODEL_MISMATCH",
                        str(cfg_path),
                        (
                            f"base_model_name_or_path is {declared_base_str!r}, which does not match "
                            f"expected --base {base_model!r}."
                        ),
                        {"declared_base": declared_base_str, "expected_base": base_model},
                    )
                )

        # target_modules check: never evaluate untrusted regex strings in-process
        if isinstance(target_modules, str) and target_modules != "all-linear":
            findings.append(
                AuditFinding(
                    "WARN",
                    "LORA_TARGET_REGEX_NOT_EVALUATED",
                    str(cfg_path),
                    (
                        f"adapter_config.json specifies target_modules={target_modules!r} as a string "
                        "pattern; WeightSentry does not evaluate config regexes, so target module "
                        "membership is unverified."
                    ),
                    {"target_modules": target_modules},
                )
            )
        elif target_modules is not None and not isinstance(target_modules, (str, list)):
            findings.append(
                AuditFinding(
                    "WARN",
                    "LORA_TARGET_REGEX_NOT_EVALUATED",
                    str(cfg_path),
                    (
                        f"adapter_config.json has unsupported target_modules={target_modules!r}; "
                        "target module membership is unverified."
                    ),
                    {"target_modules": target_modules},
                )
            )

        # modules_to_save check (replaces base weights wholesale)
        if isinstance(modules_to_save, list) and len(modules_to_save) > 0:
            findings.append(
                AuditFinding(
                    "WARN",
                    "LORA_MODULES_TO_SAVE",
                    str(cfg_path),
                    (
                        f"adapter_config.json sets modules_to_save={modules_to_save!r}; "
                        "these modules replace base weights wholesale rather than applying low-rank deltas."
                    ),
                    {"modules_to_save": list(modules_to_save)},
                )
            )
        elif modules_to_save is not None and not isinstance(modules_to_save, list):
            findings.append(
                AuditFinding(
                    "WARN",
                    "LORA_MODULES_TO_SAVE",
                    str(cfg_path),
                    f"adapter_config.json has non-list modules_to_save={modules_to_save!r}; review manually.",
                    {"modules_to_save": modules_to_save},
                )
            )

    default_scale: Optional[float] = None
    if _is_positive_int(cfg_r) and _is_real_number(cfg_alpha):
        denom = math.sqrt(float(cfg_r)) if use_rslora else float(cfg_r)
        default_scale = float(cfg_alpha) / denom
        if abs(default_scale) > MAX_TYPICAL_SCALE or default_scale <= 0.0:
            findings.append(
                AuditFinding(
                    "WARN",
                    "LORA_ABNORMAL_SCALING",
                    str(cfg_path),
                    (
                        f"Default effective LoRA scale is {default_scale:.4g} "
                        f"(r={cfg_r}, lora_alpha={cfg_alpha}, use_rslora={use_rslora}), "
                        f"outside typical range (0, {MAX_TYPICAL_SCALE:g}]."
                    ),
                    {
                        "r": cfg_r,
                        "lora_alpha": float(cfg_alpha),
                        "use_rslora": use_rslora,
                        "scale": default_scale,
                        "threshold": MAX_TYPICAL_SCALE,
                    },
                )
            )

    # 2. Check for pickle weight files (NEVER open or unpickle!)
    pickle_files: List[str] = []
    for entry in sorted(resolved.iterdir(), key=lambda p: p.name):
        if not entry.is_file():
            continue
        low = entry.name.lower()
        if low in _PICKLE_WEIGHT_NAMES or entry.suffix.lower() in _PICKLE_WEIGHT_SUFFIXES:
            pickle_files.append(entry.name)

    for pfile in pickle_files:
        findings.append(
            AuditFinding(
                "WARN",
                "LORA_PICKLE_WEIGHTS",
                str(resolved / pfile),
                (
                    f"Found pickle-format weight file {pfile!r}; WeightSentry will not deserialize it. "
                    "Run `weightsentry scan` on this directory to audit the pickle opcodes."
                ),
                {"filename": pfile},
            )
        )

    # 3. Locate safetensors weight files
    st_paths: List[Path] = []
    index_path = resolved / "adapter_model.safetensors.index.json"
    single_st = resolved / "adapter_model.safetensors"
    if single_st.is_symlink() or single_st.is_file():
        single_res = single_st.resolve()
        if single_st.is_symlink() or single_res.parent != resolved or not single_res.is_file():
            findings.append(
                AuditFinding(
                    "HIGH",
                    "LORA_SHARD_PATH_INVALID",
                    str(single_st),
                    f"{single_st.name} is not a regular file inside the adapter directory.",
                    {"shard": single_st.name},
                )
            )
        else:
            st_paths.append(single_res)
    elif index_path.is_file():
        try:
            idx_obj, idx_dups = read_json_strict(index_path)
            if idx_dups:
                findings.append(
                    AuditFinding(
                        "WARN",
                        "LORA_INDEX_DUPLICATE_KEY",
                        str(index_path),
                        f"adapter_model.safetensors.index.json repeats JSON key(s) {sorted(set(idx_dups))[:20]}.",
                        {"duplicate_keys": sorted(set(idx_dups))[:20]},
                    )
                )
            wmap = idx_obj.get("weight_map") if isinstance(idx_obj, dict) else None
            if not isinstance(wmap, dict) or not wmap:
                findings.append(
                    AuditFinding(
                        "HIGH",
                        "LORA_INDEX_INVALID",
                        str(index_path),
                        "adapter_model.safetensors.index.json has an invalid or empty weight_map.",
                    )
                )
            else:
                for rel in sorted(set(str(v) for v in wmap.values())):
                    cand = resolved / rel
                    cand_res = cand.resolve()
                    if cand_res.parent != resolved or cand.is_symlink() or not cand_res.is_file():
                        findings.append(
                            AuditFinding(
                                "HIGH",
                                "LORA_SHARD_PATH_INVALID",
                                str(index_path),
                                f"Shard {rel!r} is not a regular file inside the adapter directory.",
                                {"shard": rel},
                            )
                        )
                    else:
                        st_paths.append(cand_res)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, OSError) as exc:
            findings.append(
                AuditFinding(
                    "HIGH",
                    "LORA_INDEX_INVALID",
                    str(index_path),
                    f"adapter_model.safetensors.index.json could not be parsed: {exc}.",
                    {"error": str(exc)},
                )
            )
    else:
        if not pickle_files:
            findings.append(
                AuditFinding(
                    "WARN",
                    "LORA_WEIGHTS_MISSING",
                    str(resolved),
                    "No adapter_model.safetensors found in adapter directory; cannot inspect weights.",
                )
            )

    # 4. Parse safetensors tables and group tensors into LoRA pairs vs full/unexpected tensors
    open_sources: List[FileSource] = []
    all_tensors: Dict[str, Tuple[TensorInfo, Callable[[int, int], bytes], Path]] = {}
    try:
        for st_path in st_paths:
            inspected = _inspect_safetensors_file(st_path, findings)
            if inspected is None:
                continue
            src, table = inspected
            open_sources.append(src)
            for name, info in table.items():
                if name in all_tensors:
                    findings.append(
                        AuditFinding(
                            "HIGH",
                            "LORA_DUPLICATE_TENSOR_NAME",
                            str(st_path),
                            f"Tensor {name!r} appears in more than one safetensors shard.",
                            {"tensor": name},
                        )
                    )
                    continue
                all_tensors[name] = (info, src.read, st_path)

        pairs: Dict[Tuple[str, Optional[str]], Dict[str, str]] = {}
        full_tensors: List[str] = []

        for tname in sorted(all_tensors):
            m = _LORA_WEIGHT_RE.match(tname) or _LORA_EMBED_RE.match(tname)
            if m:
                mod = m.group("module")
                side_raw = m.group("side")
                side = "A" if side_raw.endswith("_A") else "B"
                adapter = m.group("adapter")
                entry = pairs.setdefault((mod, adapter), {})
                if side in entry:
                    findings.append(
                        AuditFinding(
                            "HIGH",
                            "LORA_DUPLICATE_PAIR_SIDE",
                            str(all_tensors[tname][2]),
                            f"Module {mod!r} has multiple lora_{side} tensors ({entry[side]!r} and {tname!r}).",
                            {"module": mod, "side": side},
                        )
                    )
                else:
                    entry[side] = tname
            else:
                full_tensors.append(tname)

        # Full / unexpected tensors without lora_A/lora_B pairs
        for tname in full_tensors:
            info, read, st_path = all_tensors[tname]
            dtype = str(info.kind)
            findings.append(
                AuditFinding(
                    "WARN",
                    "LORA_FULL_WEIGHT_TENSOR",
                    str(st_path),
                    (
                        f"Tensor {tname!r} (shape={list(info.shape)}, dtype={dtype}) is not part of a "
                        "lora_A/lora_B pair and may replace base weights wholesale."
                    ),
                    {"tensor": tname, "shape": list(info.shape), "dtype": dtype},
                )
            )
            if dtype not in SUPPORTED_LORA_DTYPES:
                findings.append(
                    AuditFinding(
                        "WARN",
                        "LORA_UNKNOWN_DTYPE",
                        str(st_path),
                        f"Full tensor {tname!r} uses unsupported dtype {dtype!r}; cannot inspect values.",
                        {"tensor": tname, "dtype": dtype},
                    )
                )
            else:
                expected_nbytes = math.prod(info.shape) * SUPPORTED_LORA_DTYPES[dtype] if info.shape else SUPPORTED_LORA_DTYPES[dtype]
                if info.nbytes != expected_nbytes:
                    findings.append(
                        AuditFinding(
                            "HIGH",
                            "LORA_TENSOR_SIZE_MISMATCH",
                            str(st_path),
                            f"Tensor {tname!r} byte length ({info.nbytes}) does not match shape {list(info.shape)} * {dtype} ({expected_nbytes}).",
                            {"tensor": tname, "nbytes": info.nbytes, "expected_nbytes": expected_nbytes},
                        )
                    )
                else:
                    n_nan, n_inf = _check_full_tensor_finite(np, info, read)
                    if n_nan > 0 or n_inf > 0:
                        findings.append(
                            AuditFinding(
                                "HIGH",
                                "LORA_NON_FINITE",
                                str(st_path),
                                f"Full tensor {tname!r} contains non-finite values (NaN={n_nan}, Inf={n_inf}).",
                                {"tensor": tname, "nan_count": n_nan, "inf_count": n_inf},
                            )
                        )

        # 5. Measure each LoRA (A, B) pair one module at a time
        module_records: List[Dict[str, Any]] = []
        flagged_modules: set[str] = set()
        matched_rank_keys: set[str] = set()
        applied_rank_keys: set[str] = set()
        matched_alpha_keys: set[str] = set()
        applied_alpha_keys: set[str] = set()
        observed_tensor_ranks: List[int] = []

        for (mod_name, adapter_name), sides in sorted(pairs.items()):
            r_match_key, _ = _match_literal_pattern(mod_name, rank_literal_map)
            if r_match_key is not None:
                matched_rank_keys.add(r_match_key)
            a_match_key, _ = _match_literal_pattern(mod_name, alpha_literal_map)
            if a_match_key is not None:
                matched_alpha_keys.add(a_match_key)

            sens = _has_sensitive_segment(mod_name)
            if sens is not None:
                ref_path = str(all_tensors[sides.get("A") or sides["B"]][2])
                findings.append(
                    AuditFinding(
                        "WARN",
                        "LORA_SENSITIVE_TARGET",
                        ref_path,
                        (
                            f"LoRA module {mod_name!r} targets sensitive component {sens!r} "
                            "(embedding or output head)."
                        ),
                        {"module": mod_name, "component": sens},
                    )
                )
                flagged_modules.add(mod_name)

            if cfg_valid and not _matches_target_modules(mod_name, target_modules):
                ref_path = str(all_tensors[sides.get("A") or sides["B"]][2])
                findings.append(
                    AuditFinding(
                        "WARN",
                        "LORA_UNEXPECTED_MODULE",
                        ref_path,
                        (
                            f"LoRA module {mod_name!r} is not listed in adapter_config.json "
                            f"target_modules={target_modules!r}."
                        ),
                        {"module": mod_name, "target_modules": target_modules},
                    )
                )
                flagged_modules.add(mod_name)

            if "A" not in sides or "B" not in sides:
                present_side = "A" if "A" in sides else "B"
                missing_side = "B" if "A" in sides else "A"
                present_key = sides[present_side]
                st_path = all_tensors[present_key][2]
                findings.append(
                    AuditFinding(
                        "HIGH",
                        "LORA_UNPAIRED_TENSOR",
                        str(st_path),
                        f"Module {mod_name!r} has lora_{present_side} ({present_key!r}) but is missing lora_{missing_side}.",
                        {"module": mod_name, "present": present_key, "missing_side": f"lora_{missing_side}"},
                    )
                )
                flagged_modules.add(mod_name)
                continue

            key_a, key_b = sides["A"], sides["B"]
            info_a, read_a, path_a = all_tensors[key_a]
            info_b, read_b, path_b = all_tensors[key_b]
            dtype_a, dtype_b = str(info_a.kind), str(info_b.kind)

            # Check dtype support
            bad_dtype = False
            for key, dtype, pth in ((key_a, dtype_a, path_a), (key_b, dtype_b, path_b)):
                if dtype not in SUPPORTED_LORA_DTYPES:
                    findings.append(
                        AuditFinding(
                            "WARN",
                            "LORA_UNKNOWN_DTYPE",
                            str(pth),
                            f"Tensor {key!r} uses unsupported dtype {dtype!r}; cannot measure DeltaW for {mod_name!r}.",
                            {"module": mod_name, "tensor": key, "dtype": dtype},
                        )
                    )
                    flagged_modules.add(mod_name)
                    bad_dtype = True
            if bad_dtype:
                continue

            # Check 2D shapes and inner rank compatibility: A is [r, in], B is [out, r]
            if (
                len(info_a.shape) != 2
                or len(info_b.shape) != 2
                or min(info_a.shape) <= 0
                or min(info_b.shape) <= 0
                or info_a.shape[0] != info_b.shape[1]
            ):
                findings.append(
                    AuditFinding(
                        "HIGH",
                        "LORA_SHAPE_MISMATCH",
                        str(path_a),
                        (
                            f"Module {mod_name!r} has incompatible LoRA shapes: "
                            f"lora_A={list(info_a.shape)}, lora_B={list(info_b.shape)} "
                            "(expected [r, in] and [out, r] with matching rank r > 0)."
                        ),
                        {"module": mod_name, "shape_a": list(info_a.shape), "shape_b": list(info_b.shape)},
                    )
                )
                flagged_modules.add(mod_name)
                continue

            # Verify exact byte lengths before decoding
            size_bad = False
            for key, info, dtype, pth in (
                (key_a, info_a, dtype_a, path_a),
                (key_b, info_b, dtype_b, path_b),
            ):
                exp_bytes = info.shape[0] * info.shape[1] * SUPPORTED_LORA_DTYPES[dtype]
                if info.nbytes != exp_bytes:
                    findings.append(
                        AuditFinding(
                            "HIGH",
                            "LORA_TENSOR_SIZE_MISMATCH",
                            str(pth),
                            f"Tensor {key!r} byte length ({info.nbytes}) does not match shape {list(info.shape)} * {dtype} ({exp_bytes}).",
                            {"module": mod_name, "tensor": key, "nbytes": info.nbytes, "expected_nbytes": exp_bytes},
                        )
                    )
                    flagged_modules.add(mod_name)
                    size_bad = True
            if size_bad:
                continue

            tensor_r = int(info_a.shape[0])
            observed_tensor_ranks.append(tensor_r)

            # Resolve per-module literal r and alpha (regex keys are flagged upfront, never evaluated)
            r_key, r_override = _match_literal_pattern(mod_name, rank_literal_map)
            if r_key is not None:
                applied_rank_keys.add(r_key)
            a_key, a_override = _match_literal_pattern(mod_name, alpha_literal_map)
            if a_key is not None:
                applied_alpha_keys.add(a_key)

            eff_r = r_override if _is_positive_int(r_override) else (cfg_r if _is_positive_int(cfg_r) else tensor_r)
            eff_alpha = (
                float(a_override)
                if _is_real_number(a_override)
                else (float(cfg_alpha) if _is_real_number(cfg_alpha) else float(eff_r))
            )

            if cfg_valid and _is_positive_int(eff_r) and tensor_r != int(eff_r):
                findings.append(
                    AuditFinding(
                        "WARN",
                        "LORA_RANK_MISMATCH",
                        str(path_a),
                        (
                            f"Module {mod_name!r} tensor rank is {tensor_r}, which differs from "
                            f"configured rank r={eff_r} in adapter_config.json."
                        ),
                        {"module": mod_name, "tensor_r": tensor_r, "config_r": eff_r},
                    )
                )
                flagged_modules.add(mod_name)

            denom = math.sqrt(float(eff_r)) if use_rslora else float(eff_r)
            mod_scale = eff_alpha / denom

            # Per-module abnormal scaling finding when it comes from a pattern override
            if (r_override is not None or a_override is not None) and (
                abs(mod_scale) > MAX_TYPICAL_SCALE or mod_scale <= 0.0
            ):
                if default_scale is None or not math.isclose(mod_scale, default_scale, rel_tol=1e-9, abs_tol=1e-12):
                    findings.append(
                        AuditFinding(
                            "WARN",
                            "LORA_ABNORMAL_SCALING",
                            str(cfg_path),
                            (
                                f"Module {mod_name!r} has abnormal effective LoRA scale {mod_scale:.4g} "
                                f"(r={eff_r}, alpha={eff_alpha:g}, use_rslora={use_rslora}), "
                                f"outside typical range (0, {MAX_TYPICAL_SCALE:g}]."
                            ),
                            {
                                "module": mod_name,
                                "r": eff_r,
                                "lora_alpha": eff_alpha,
                                "use_rslora": use_rslora,
                                "scale": mod_scale,
                                "threshold": MAX_TYPICAL_SCALE,
                            },
                        )
                    )
                    flagged_modules.add(mod_name)

            # Decode A and B for this module and check finiteness
            raw_a = read_a(info_a.offset, info_a.nbytes)
            raw_b = read_b(info_b.offset, info_b.nbytes)
            arr_a = _decode_tensor_f64(np, raw_a, info_a.shape, dtype_a)
            arr_b = _decode_tensor_f64(np, raw_b, info_b.shape, dtype_b)

            non_finite = False
            for key, arr, pth in ((key_a, arr_a, path_a), (key_b, arr_b, path_b)):
                n_nan = int(np.isnan(arr).sum())
                n_inf = int(np.isinf(arr).sum())
                if n_nan > 0 or n_inf > 0:
                    findings.append(
                        AuditFinding(
                            "HIGH",
                            "LORA_NON_FINITE",
                            str(pth),
                            f"Tensor {key!r} in module {mod_name!r} contains non-finite values (NaN={n_nan}, Inf={n_inf}).",
                            {"module": mod_name, "tensor": key, "nan_count": n_nan, "inf_count": n_inf},
                        )
                    )
                    flagged_modules.add(mod_name)
                    non_finite = True
            if non_finite:
                continue

            # Compute exact norms and row/column energies without forming B @ A
            metrics = delta_norms_and_energies(arr_a, arr_b, mod_scale)
            row_conc = summarize_energy_concentration(metrics["row_energy"])
            col_conc = summarize_energy_concentration(metrics["col_energy"])

            # Sparse injection check: output rows
            if metrics["frob_norm"] > 0.0:
                if (
                    row_conc["dim"] >= SPARSE_TOP1_MIN_DIM
                    and row_conc["top1_share"] > SPARSE_TOP1_THRESHOLD
                    and row_conc["top1_share"] > SPARSE_TOP1_UNIFORM_MULT / row_conc["dim"]
                ):
                    findings.append(
                        AuditFinding(
                            "WARN",
                            "LORA_SPARSE_ROW_INJECTION",
                            str(path_b),
                            (
                                f"Sparse row injection in {mod_name!r}: output row {row_conc['top1_index']} "
                                f"carries {row_conc['top1_share'] * 100.0:.1f}% of module delta energy "
                                f"(out_dim={row_conc['dim']})."
                            ),
                            {
                                "module": mod_name,
                                "axis": "row",
                                "row_index": row_conc["top1_index"],
                                "top1_share": round(row_conc["top1_share"], 6),
                                "dim": row_conc["dim"],
                            },
                        )
                    )
                    flagged_modules.add(mod_name)
                elif (
                    row_conc["dim"] >= SPARSE_TOPK_MIN_DIM
                    and row_conc["topk_share"] > SPARSE_TOPK_THRESHOLD
                    and row_conc["uniform_topk_share"] > 0.0
                    and (row_conc["topk_share"] / row_conc["uniform_topk_share"]) > SPARSE_TOPK_UNIFORM_MULT
                ):
                    mult = row_conc["topk_share"] / row_conc["uniform_topk_share"]
                    findings.append(
                        AuditFinding(
                            "WARN",
                            "LORA_SPARSE_ROW_INJECTION",
                            str(path_b),
                            (
                                f"Sparse row concentration in {mod_name!r}: top-{row_conc['topk_k']} output rows "
                                f"(lead row {row_conc['top1_index']}) carry {row_conc['topk_share'] * 100.0:.1f}% "
                                f"of module delta energy ({mult:.1f}x uniform across {row_conc['dim']} rows)."
                            ),
                            {
                                "module": mod_name,
                                "axis": "row",
                                "row_index": row_conc["top1_index"],
                                "topk_indices": row_conc["topk_indices"],
                                "topk_k": row_conc["topk_k"],
                                "topk_share": round(row_conc["topk_share"], 6),
                                "uniform_mult": round(mult, 2),
                                "dim": row_conc["dim"],
                            },
                        )
                    )
                    flagged_modules.add(mod_name)

                # Sparse injection check: input columns
                if (
                    col_conc["dim"] >= SPARSE_TOP1_MIN_DIM
                    and col_conc["top1_share"] > SPARSE_TOP1_THRESHOLD
                    and col_conc["top1_share"] > SPARSE_TOP1_UNIFORM_MULT / col_conc["dim"]
                ):
                    findings.append(
                        AuditFinding(
                            "WARN",
                            "LORA_SPARSE_COL_INJECTION",
                            str(path_a),
                            (
                                f"Sparse column injection in {mod_name!r}: input column {col_conc['top1_index']} "
                                f"carries {col_conc['top1_share'] * 100.0:.1f}% of module delta energy "
                                f"(in_dim={col_conc['dim']})."
                            ),
                            {
                                "module": mod_name,
                                "axis": "col",
                                "col_index": col_conc["top1_index"],
                                "top1_share": round(col_conc["top1_share"], 6),
                                "dim": col_conc["dim"],
                            },
                        )
                    )
                    flagged_modules.add(mod_name)
                elif (
                    col_conc["dim"] >= SPARSE_TOPK_MIN_DIM
                    and col_conc["topk_share"] > SPARSE_TOPK_THRESHOLD
                    and col_conc["uniform_topk_share"] > 0.0
                    and (col_conc["topk_share"] / col_conc["uniform_topk_share"]) > SPARSE_TOPK_UNIFORM_MULT
                ):
                    mult = col_conc["topk_share"] / col_conc["uniform_topk_share"]
                    findings.append(
                        AuditFinding(
                            "WARN",
                            "LORA_SPARSE_COL_INJECTION",
                            str(path_a),
                            (
                                f"Sparse column concentration in {mod_name!r}: top-{col_conc['topk_k']} input columns "
                                f"(lead column {col_conc['top1_index']}) carry {col_conc['topk_share'] * 100.0:.1f}% "
                                f"of module delta energy ({mult:.1f}x uniform across {col_conc['dim']} columns)."
                            ),
                            {
                                "module": mod_name,
                                "axis": "col",
                                "col_index": col_conc["top1_index"],
                                "topk_indices": col_conc["topk_indices"],
                                "topk_k": col_conc["topk_k"],
                                "topk_share": round(col_conc["topk_share"], 6),
                                "uniform_mult": round(mult, 2),
                                "dim": col_conc["dim"],
                            },
                        )
                    )
                    flagged_modules.add(mod_name)

            module_records.append(
                {
                    "module": mod_name,
                    "layer": _extract_layer_index(mod_name),
                    "module_type": _extract_module_type(mod_name),
                    "adapter": adapter_name,
                    "dtype_a": dtype_a,
                    "dtype_b": dtype_b,
                    "shape_a": list(info_a.shape),
                    "shape_b": list(info_b.shape),
                    "r": int(eff_r),
                    "alpha": float(eff_alpha),
                    "use_rslora": use_rslora,
                    "scale": round(mod_scale, 6),
                    "frob_norm": round(metrics["frob_norm"], 6),
                    "spectral_norm": round(metrics["spectral_norm"], 6),
                    "stable_rank": round(metrics["stable_rank"], 4),
                    "frob_mad_z": None,
                    "top1_row_index": row_conc["top1_index"],
                    "top1_row_share": round(row_conc["top1_share"], 6),
                    "topk_row_k": row_conc["topk_k"],
                    "topk_row_share": round(row_conc["topk_share"], 6),
                    "top1_col_index": col_conc["top1_index"],
                    "top1_col_share": round(col_conc["top1_share"], 6),
                    "topk_col_k": col_conc["topk_k"],
                    "topk_col_share": round(col_conc["topk_share"], 6),
                    "_path": str(path_b),
                    "_raw_frob": metrics["frob_norm"],
                }
            )
    finally:
        for src in open_sources:
            src.close()

    # 5b. Fail-closed checks for unmatched literal patterns and worst-case scaling of pattern values
    for pat_field, lit_map, matched_keys in (
        ("rank_pattern", rank_literal_map, matched_rank_keys),
        ("alpha_pattern", alpha_literal_map, matched_alpha_keys),
    ):
        for pat_key, pat_val in lit_map.items():
            if pat_key not in matched_keys:
                findings.append(
                    AuditFinding(
                        "WARN",
                        "LORA_PATTERN_UNMATCHED",
                        str(cfg_path),
                        f"{pat_field} key {pat_key!r} (value={pat_val!r}) did not match any LoRA module in the adapter.",
                        {"pattern_field": pat_field, "pattern": pat_key, "value": pat_val},
                    )
                )

    candidate_rs = [int(v) for v in (cfg_r, *rank_pattern.values()) if _is_positive_int(v)]
    if not candidate_rs and observed_tensor_ranks:
        candidate_rs = list(observed_tensor_ranks)
    worst_r = min(candidate_rs) if candidate_rs else 1
    worst_r_denom = math.sqrt(float(worst_r)) if use_rslora else float(worst_r)
    candidate_alphas = [float(v) for v in (cfg_alpha, *alpha_pattern.values()) if _is_real_number(v)]

    for pat_key, pat_val in alpha_pattern.items():
        if not _is_real_number(pat_val) or pat_key in applied_alpha_keys:
            continue
        alpha_f = float(pat_val)
        worst_scale = alpha_f / worst_r_denom
        if abs(worst_scale) > MAX_TYPICAL_SCALE or worst_scale <= 0.0:
            findings.append(
                AuditFinding(
                    "WARN",
                    "LORA_ABNORMAL_SCALING",
                    str(cfg_path),
                    (
                        f"alpha_pattern entry {pat_key!r} (alpha={alpha_f:g}) yields worst-case "
                        f"effective LoRA scale {worst_scale:.4g} with r={worst_r} "
                        f"(use_rslora={use_rslora}), outside typical range (0, {MAX_TYPICAL_SCALE:g}]."
                    ),
                    {
                        "pattern_field": "alpha_pattern",
                        "pattern": pat_key,
                        "r": worst_r,
                        "lora_alpha": alpha_f,
                        "use_rslora": use_rslora,
                        "scale": worst_scale,
                        "threshold": MAX_TYPICAL_SCALE,
                    },
                )
            )

    for pat_key, pat_val in rank_pattern.items():
        if not _is_positive_int(pat_val) or not candidate_alphas or pat_key in applied_rank_keys:
            continue
        r_val = int(pat_val)
        r_denom = math.sqrt(float(r_val)) if use_rslora else float(r_val)
        max_mag_alpha = max(candidate_alphas, key=abs)
        min_alpha = min(candidate_alphas)
        scale_max = max_mag_alpha / r_denom
        scale_min = min_alpha / r_denom
        chosen_alpha: Optional[float] = None
        chosen_scale: Optional[float] = None
        if abs(scale_max) > MAX_TYPICAL_SCALE or scale_max <= 0.0:
            chosen_alpha, chosen_scale = max_mag_alpha, scale_max
        elif scale_min <= 0.0:
            chosen_alpha, chosen_scale = min_alpha, scale_min
        if chosen_alpha is not None and chosen_scale is not None:
            findings.append(
                AuditFinding(
                    "WARN",
                    "LORA_ABNORMAL_SCALING",
                    str(cfg_path),
                    (
                        f"rank_pattern entry {pat_key!r} (r={r_val}) yields worst-case "
                        f"effective LoRA scale {chosen_scale:.4g} with alpha={chosen_alpha:g} "
                        f"(use_rslora={use_rslora}), outside typical range (0, {MAX_TYPICAL_SCALE:g}]."
                    ),
                    {
                        "pattern_field": "rank_pattern",
                        "pattern": pat_key,
                        "r": r_val,
                        "lora_alpha": chosen_alpha,
                        "use_rslora": use_rslora,
                        "scale": chosen_scale,
                        "threshold": MAX_TYPICAL_SCALE,
                    },
                )
            )

    # 6. Cross-layer outlier check: ||DeltaW||_F MAD-z per module type
    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for rec in module_records:
        by_type.setdefault(rec["module_type"], []).append(rec)

    for mtype, group in sorted(by_type.items()):
        if len(group) < OUTLIER_MIN_GROUP_SIZE:
            continue
        frobs = [float(r["_raw_frob"]) for r in group]
        z_scores, med = _mad_z(np, frobs)
        for rec, z_val in zip(group, z_scores):
            zf = float(z_val)
            rec["frob_mad_z"] = round(zf, 3)
            frob = float(rec["_raw_frob"])
            ratio_ok = (frob > OUTLIER_RATIO_MIN * med) if med > 1e-12 else (frob > 0.0)
            if zf > OUTLIER_MAD_Z_THRESHOLD and ratio_ok:
                layer_label = f"layer {rec['layer']}" if rec["layer"] is not None else rec["module"]
                findings.append(
                    AuditFinding(
                        "WARN",
                        "LORA_OUTLIER_MODULE",
                        rec["_path"],
                        (
                            f"Outlier module at {layer_label} ({rec['module']!r}): "
                            f"||DeltaW||_F={frob:.4g} has MAD-z={zf:.2f} vs median {med:.4g} "
                            f"across {len(group)} {mtype!r} modules."
                        ),
                        {
                            "module": rec["module"],
                            "layer": rec["layer"],
                            "module_type": mtype,
                            "frob_norm": round(frob, 6),
                            "group_median": round(med, 6),
                            "mad_z": round(zf, 3),
                            "group_size": len(group),
                        },
                    )
                )
                flagged_modules.add(rec["module"])

    # Clean up private keys before returning
    for rec in module_records:
        rec.pop("_path", None)
        rec.pop("_raw_frob", None)

    # Fail closed if safetensors existed (or nothing was measured) with zero measurable LoRA pairs
    if st_paths and not module_records and not any(
        f.code in ("LORA_SAFETENSORS_INVALID", "LORA_NON_FINITE", "LORA_SHAPE_MISMATCH", "LORA_UNPAIRED_TENSOR")
        for f in findings
    ):
        findings.append(
            AuditFinding(
                "WARN",
                "LORA_NO_PAIRS_MEASURED",
                str(resolved),
                "No measurable lora_A/lora_B pairs were found in the safetensors weights; cannot verify adapter deltas.",
            )
        )

    status = _status_from_findings(findings)
    if status == "PASS":
        summary = f"no anomaly found by these heuristics ({len(module_records)} module(s) measured)"
    elif status == "REVIEW":
        summary = f"triage signal: {len(findings)} finding(s) require human review ({len(module_records)}/{len(pairs)} module(s) measured)"
    else:
        summary = f"blocked: {len(findings)} finding(s) including structural or integrity errors"

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    log.info(
        "scan_lora",
        f"LoRA X-Ray -> {status}",
        adapter_dir=str(resolved),
        status=status,
        modules_measured=len(module_records),
        findings=len(findings),
        elapsed_ms=elapsed_ms,
    )

    return {
        "layer": "L3_XRAY_LORA",
        "adapter_dir": str(resolved),
        "status": status,
        "summary": summary,
        "note": TRIAGE_NOTE,
        "elapsed_ms": elapsed_ms,
        "config": {
            "present": cfg_path.is_file(),
            "peft_type": peft_type,
            "base_model_name_or_path": declared_base,
            "expected_base": base_model,
            "r": cfg_r,
            "lora_alpha": cfg_alpha,
            "use_rslora": use_rslora,
            "default_scale": round(default_scale, 6) if default_scale is not None else None,
            "target_modules": target_modules,
            "modules_to_save": modules_to_save,
        },
        "weights_files": [p.name for p in st_paths] + pickle_files,
        "modules_total": len(pairs),
        "modules_measured": len(module_records),
        "modules_flagged": sorted(flagged_modules),
        "full_weight_tensors": full_tensors,
        "findings": [f.to_dict() for f in findings],
        "modules": module_records,
    }
