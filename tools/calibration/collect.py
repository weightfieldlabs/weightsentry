#!/usr/bin/env python3
"""
File: tools/calibration/collect.py
Description: Stream official, unmodified MoE GGUF models from Hugging Face via HTTP Range requests
             (zero model files on disk) and save per-layer and per-expert Lazarus Appendix-D
             statistics under tools/calibration/data/ for reproducible threshold calibration.
Created: 2026-12-25
Last updated: 2026-12-25
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from weightsentry import layerscan, moe, remote

DATA_DIR = Path(__file__).resolve().parent / "data"

# Official, unmodified MoE GGUF models spanning 6+ distinct model families, E in [8..256],
# both canonical (norm-folded) and canonical-unnormed (no pre-MLP norm in GGUF) bases,
# with and without shared experts.
MODEL_CATALOG: List[Dict[str, Any]] = [
    {
        "family": "granite_moe",
        "model_id": "granite-3.1-1b-a400m-instruct-Q8_0",
        "repo_id": "bartowski/granite-3.1-1b-a400m-instruct-GGUF",
        "file_substr": "granite-3.1-1b-a400m-instruct-Q8_0.gguf",
        "layers": list(range(24)),
    },
    {
        "family": "olmoe",
        "model_id": "olmoe-1b-7b-0924-instruct-Q4_K_M",
        "repo_id": "allenai/OLMoE-1B-7B-0924-Instruct-GGUF",
        "file_substr": "olmoe-1b-7b-0924-instruct-q4_k_m.gguf",
        "layers": list(range(16)),
    },
    {
        "family": "lfm2_moe",
        "model_id": "LFM2-8B-A1B-Q4_K_M",
        "repo_id": "LiquidAI/LFM2-8B-A1B-GGUF",
        "file_substr": "LFM2-8B-A1B-Q4_K_M.gguf",
        "layers": [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 23],
    },
    {
        "family": "qwen3_moe",
        "model_id": "Qwen3-30B-A3B-Q4_K_M",
        "repo_id": "Qwen/Qwen3-30B-A3B-GGUF",
        "file_substr": "Qwen3-30B-A3B-Q4_K_M.gguf",
        "layers": [0, 4, 9, 14, 19, 24, 29, 34, 39, 43, 47],
    },
    {
        "family": "qwen4_moe",
        "model_id": "Qwen4-35B-A3B-UD-Q4_K_M",
        "repo_id": "unsloth/Qwen4-35B-A3B-GGUF",
        "file_substr": "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-",
        "layers": [0, 1, 5, 10, 15, 20, 25, 30, 35, 40],
    },
    {
        "family": "deepseek_v2",
        "model_id": "DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M",
        "repo_id": "bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF",
        "file_substr": "DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf",
        "layers": [1, 4, 7, 10, 13, 16, 19, 22, 24, 26],
    },
    {
        "family": "qwen35_moe",
        "model_id": "Qwen3.5-35B-A3B-Q4_K_M",
        "repo_id": "unsloth/Qwen3.5-35B-A3B-GGUF",
        "file_substr": "Qwen3.5-35B-A3B-Q4_K_M.gguf",
        "layers": [0, 1, 6, 12, 18, 24, 30, 39],
    },
    {
        "family": "mixtral",
        "model_id": "Mixtral-8x7B-Instruct-v0.1-Q4_K_M",
        "repo_id": "mradermacher/Mixtral-8x7B-Instruct-v0.1-GGUF",
        "file_substr": "Mixtral-8x7B-Instruct-v0.1.Q4_K_M.gguf",
        "layers": [0, 5, 10, 15, 20, 25, 31],
    },
]

_PER_EXPERT_KEYS = (
    "F1_gate_up_cos_nd",
    "F3_write_mag_z_nd",
    "F4_three_proj_pos_max_z",
    "F4_three_proj_pos_cos_gu",
    "F4_three_proj_abs_max_z",
    "F5_rank_agreement_max",
    "n_dag",
    "F4_three_proj_pos_neuron",
)


def _select_gguf_group(
    tree: Dict[str, Dict[str, Any]], file_substr: str
) -> List[Tuple[str, int]]:
    files = [
        (p, e["size"])
        for p, e in sorted(tree.items())
        if p.lower().endswith(".gguf")
        and file_substr in p
        and "mtp" not in p.lower()
        and "dflash" not in p.lower()
        and "mmproj" not in p.lower()
    ]
    groups, problems = layerscan.group_gguf_files(files)
    if len(groups) != 1:
        raise RuntimeError(
            f"expected 1 GGUF group for {file_substr!r}, got {len(groups)} (problems={problems})"
        )
    return groups[0]


def _pack_per_expert(per_expert_list: Sequence[Dict[str, Any]]) -> Dict[str, List[Any]]:
    return {k: [row[k] for row in per_expert_list] for k in _PER_EXPERT_KEYS}


def collect_entry(
    spec: Dict[str, Any],
    *,
    out_dir: Path,
    io_workers: int = 3,
    resume: bool = True,
    timeout_s: float = 180.0,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{spec['model_id']}.json"

    existing_layers: Dict[int, Dict[str, Any]] = {}
    if resume and out_path.is_file():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        for row in prev.get("layers", []):
            existing_layers[int(row["layer"])] = row

    wanted_layers: List[int] = list(spec["layers"])
    missing_layers = [l for l in wanted_layers if l not in existing_layers]
    if not missing_layers:
        print(f"[skip] {spec['family']}/{spec['model_id']}: all {len(wanted_layers)} layers already collected")
        return out_path

    opener = remote._build_opener(allow_custom_host=False)
    headers = {"User-Agent": remote._USER_AGENT, "Accept-Encoding": "identity"}
    repo_id = spec["repo_id"]
    tree = layerscan.hf_tree(
        "https://huggingface.co", repo_id, "main", opener=opener, headers=headers, timeout_s=timeout_s
    )
    group = _select_gguf_group(tree, spec["file_substr"])
    sources = [
        layerscan.HttpRangeSource(
            f"https://huggingface.co/{repo_id}/resolve/main/{p}",
            sz,
            opener=opener,
            headers=headers,
            timeout_s=timeout_s,
            name=p,
        )
        for p, sz in group
    ]
    model = layerscan.GGUFModel(sources)
    plan = model.layer_plan()
    moe_steps_by_layer = {st["layer"]: st for st in plan if st.get("kind") == "moe"}
    valid_missing = [l for l in missing_layers if l in moe_steps_by_layer]
    if not valid_missing:
        raise RuntimeError(f"{spec['model_id']}: none of {missing_layers} are MoE layers")

    need_mb = layerscan.bytes_needed(model, valid_missing) / 1e6
    print(
        f"[collect] {spec['family']}/{spec['model_id']} arch={model.meta.get('architecture')} "
        f"layers={valid_missing} ({need_mb:.1f} MB streamed)"
    )

    # Spy on layerscan.features_from_norms during moe.moe_layer_result to capture every expert's
    # exact feature dictionary without duplicating dequantization or diverging from production code.
    orig_ffn = layerscan.features_from_norms
    orig_moe_res = moe.moe_layer_result
    captured_per_layer: Dict[int, List[Dict[str, Any]]] = {}

    def _wrapped_moe_layer_result(m: Any, step: Dict[str, Any], raw: Dict[str, bytes]) -> Dict[str, Any]:
        e_count = int(step["experts"])
        n_neurons = int(step["neurons"])
        per_exp: List[Dict[str, Any]] = []

        def _spy_ffn(ng: Any, nu: Any, nd: Any, cos_gu: Any, hidden_dim: int) -> Dict[str, Any]:
            res = orig_ffn(ng, nu, nd, cos_gu, hidden_dim)
            if len(per_exp) < e_count and int(res["num_neurons"]) == n_neurons:
                per_exp.append(res)
            return res

        layerscan.features_from_norms = _spy_ffn  # type: ignore[assignment]
        try:
            body = orig_moe_res(m, step, raw)
        finally:
            layerscan.features_from_norms = orig_ffn  # type: ignore[assignment]
        if len(per_exp) != e_count:
            raise RuntimeError(f"layer {step['layer']}: captured {len(per_exp)} experts, expected {e_count}")
        captured_per_layer[int(step["layer"])] = per_exp
        return body

    t0 = time.perf_counter()
    moe.moe_layer_result = _wrapped_moe_layer_result  # type: ignore[assignment]
    try:
        for r in layerscan.iter_layers(model, valid_missing, io_workers=io_workers):
            lid = int(r["layer"])
            if r.get("kind") != "moe":
                print(f"  [warn] layer {lid}: status={r.get('status')} reason={r.get('reason')}")
                continue
            per_exp = captured_per_layer.pop(lid)
            exp_block = r["experts"]
            sh = r.get("shared_expert")
            entry = {
                "layer": lid,
                "experts": int(exp_block["count"]),
                "neurons": int(exp_block["neurons_per_expert"]),
                "hidden": int(r["features"]["hidden_dim"]),
                "signals_basis": r["signals_basis"],
                "has_shared": sh is not None,
                "has_router": r.get("router") is not None,
                "unmeasured": list(r.get("unmeasured") or []),
                "collected_status": r["status"],
                "collected_signals": list(r["signals"]),
                "collected_pooled_unconfirmed": bool(r["pooled_unconfirmed"]),
                "collected_flagged_experts": [int(ef["expert"]) for ef in exp_block["flagged"]],
                "collected_over_dense_count": int(exp_block["over_dense_thresholds_count"]),
                "pooled_canonical": r["features_canonical"],
                "pooled_paper": r["features"],
                "shared_expert": (
                    {
                        "features": sh["features"],
                        "features_canonical": sh["features_canonical"],
                        "collected_signals": list(sh["signals"]),
                    }
                    if sh is not None
                    else None
                ),
                "router": r.get("router"),
                "per_expert": _pack_per_expert(per_exp),
            }
            existing_layers[lid] = entry
            dt = time.perf_counter() - t0
            print(
                f"  L{lid:2d}: {r['status']:13s} basis={r['signals_basis']:18s} "
                f"over_dense={entry['collected_over_dense_count']:3d}/{entry['experts']} "
                f"flagged={len(entry['collected_flagged_experts']):2d} "
                f"pooled_unconf={str(entry['collected_pooled_unconfirmed']):5s} "
                f"({dt:.1f}s)",
                flush=True,
            )
            # Save incrementally after every layer so partial progress is never lost
            payload = {
                "family": spec["family"],
                "model_id": spec["model_id"],
                "repo_id": repo_id,
                "files": [p for p, _ in group],
                "architecture": model.meta.get("architecture"),
                "layers_total_in_model": len(plan),
                "moe_layers_in_model": len(moe_steps_by_layer),
                "layers_collected": len(existing_layers),
                "layers": [existing_layers[k] for k in sorted(existing_layers)],
            }
            out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    finally:
        moe.moe_layer_result = orig_moe_res  # type: ignore[assignment]
        model.close()

    return out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Collect official MoE layer/expert statistics via HTTP Range.")
    ap.add_argument("--family", action="append", help="Collect only named family (repeatable). Default: all.")
    ap.add_argument("--output-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--io-workers", type=int, default=3)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)

    selected = MODEL_CATALOG
    if args.family:
        wanted = set(args.family)
        selected = [m for m in MODEL_CATALOG if m["family"] in wanted]
        unknown = wanted - {m["family"] for m in selected}
        if unknown:
            print(f"unknown families: {sorted(unknown)}", file=sys.stderr)
            return 2

    for spec in selected:
        collect_entry(spec, out_dir=args.output_dir, io_workers=args.io_workers, resume=not args.no_resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
