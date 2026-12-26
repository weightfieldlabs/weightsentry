#!/usr/bin/env python3
"""
File: tools/calibration/collect_expert_norms.py
Description: Stream selected layers across all 7 official MoE families via HTTP Range (zero disk)
             and record per-expert Frobenius weight-norm sibling MAD-z distributions
             (gate, up, down, total; linear and log scale) for docs/calibration.md reporting.
Created: 2026-12-25
Last updated: 2026-12-25
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from weightsentry import layerscan, remote

DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_PATH = DATA_DIR / "_expert_weight_norms.json"

SPECS: List[Dict[str, Any]] = [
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
        "layers": [0, 1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 15],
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
        "layers": [0, 9, 19, 24, 34, 43, 47],
    },
    {
        "family": "qwen4_moe",
        "model_id": "Qwen4-35B-A3B-UD-Q4_K_M",
        "repo_id": "unsloth/Qwen4-35B-A3B-GGUF",
        "file_substr": "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-",
        "layers": [0, 1, 10, 20, 30, 35, 40],
    },
    {
        "family": "deepseek_v2",
        "model_id": "DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M",
        "repo_id": "bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF",
        "file_substr": "DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf",
        "layers": [1, 4, 10, 13, 19, 24, 26],
    },
    {
        "family": "qwen35_moe",
        "model_id": "Qwen3.5-35B-A3B-Q4_K_M",
        "repo_id": "unsloth/Qwen3.5-35B-A3B-GGUF",
        "file_substr": "Qwen3.5-35B-A3B-Q4_K_M.gguf",
        "layers": [0, 1, 6, 12, 18, 30, 39],
    },
]


def _select_group(tree: Dict[str, Dict[str, Any]], substr: str) -> List[Any]:
    files = [
        (p, e["size"])
        for p, e in sorted(tree.items())
        if p.lower().endswith(".gguf")
        and substr in p
        and "mtp" not in p.lower()
        and "dflash" not in p.lower()
        and "mmproj" not in p.lower()
    ]
    groups, _ = layerscan.group_gguf_files(files)
    if len(groups) != 1:
        raise RuntimeError(f"expected 1 group for {substr!r}, got {len(groups)}")
    return groups[0]


def _stats_for_vec(v: np.ndarray) -> Dict[str, float]:
    z_lin = layerscan._mad_z(np, v)
    z_log = layerscan._mad_z(np, np.log(v + 1e-12))
    return {
        "max_z_lin": round(float(np.max(z_lin)), 4),
        "min_z_lin": round(float(np.min(z_lin)), 4),
        "max_z_log": round(float(np.max(z_log)), 4),
        "min_z_log": round(float(np.min(z_log)), 4),
        "ratio_max_med": round(float(np.max(v) / max(float(np.median(v)), 1e-12)), 4),
    }


def _measure_layer_expert_norms(model: layerscan.GGUFModel, step: Dict[str, Any]) -> Dict[str, Any]:
    e_count = int(step["experts"])
    n_neurons = int(step["neurons"])
    d_hidden = int(step["hidden"])
    # Fetch ONLY the routed expert tensors (skip router, shared, norm -> smaller & faster!)
    spec = step["spec"]
    if spec["layout"] == "fused":
        needed = [spec["gate_up"], spec["down"]]
    else:
        needed = [spec["gate"], spec["up"], spec["down"]]
    raw = {name: model.fetch(name) for name in needed}
    gate_it, up_it, down_it = model.moe_rows(step, raw, layerscan._CHUNK_ROWS)

    g_sq = np.zeros(e_count, dtype=np.float64)
    u_sq = np.zeros(e_count, dtype=np.float64)
    r0 = 0
    for bg, bu in itertools.zip_longest(gate_it, up_it):
        xg = np.asarray(bg, dtype=np.float64)
        xu = np.asarray(bu, dtype=np.float64)
        rows = int(xg.shape[0])
        pos = 0
        while pos < rows:
            e_idx = r0 // n_neurons
            take = min(rows - pos, n_neurons - (r0 % n_neurons))
            g_sq[e_idx] += float(np.sum(xg[pos:pos + take] ** 2))
            u_sq[e_idx] += float(np.sum(xu[pos:pos + take] ** 2))
            pos += take
            r0 += take

    d_sq = np.zeros(e_count, dtype=np.float64)
    r0 = 0
    for bd in down_it:
        xd = np.asarray(bd, dtype=np.float64)
        rows = int(xd.shape[0])
        pos = 0
        while pos < rows:
            e_idx = r0 // d_hidden
            take = min(rows - pos, d_hidden - (r0 % d_hidden))
            d_sq[e_idx] += float(np.sum(xd[pos:pos + take] ** 2))
            pos += take
            r0 += take

    gf = np.sqrt(g_sq)
    uf = np.sqrt(u_sq)
    df = np.sqrt(d_sq)
    tf = np.sqrt(g_sq + u_sq + d_sq)
    return {
        "layer": int(step["layer"]),
        "experts": e_count,
        "gate": _stats_for_vec(gf),
        "up": _stats_for_vec(uf),
        "down": _stats_for_vec(df),
        "total": _stats_for_vec(tf),
    }


def main() -> int:
    existing: Dict[str, Dict[str, Any]] = {}
    if OUT_PATH.is_file():
        prev = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        for row in prev.get("families", []):
            existing[row["family"]] = row

    opener = remote._build_opener(allow_custom_host=False)
    headers = {"User-Agent": remote._USER_AGENT, "Accept-Encoding": "identity"}

    for sp in SPECS:
        fam = sp["family"]
        have_layers = {r["layer"]: r for r in existing.get(fam, {}).get("layers", [])}
        missing = [l for l in sp["layers"] if l not in have_layers]
        if not missing:
            print(f"[skip] {fam}: all {len(sp['layers'])} layers done", flush=True)
            continue

        tree = layerscan.hf_tree("https://huggingface.co", sp["repo_id"], "main", opener=opener, headers=headers, timeout_s=60.0)
        group = _select_group(tree, sp["file_substr"])
        srcs = [
            layerscan.HttpRangeSource(
                f"https://huggingface.co/{sp['repo_id']}/resolve/main/{p}",
                sz, opener=opener, headers=headers, timeout_s=180.0, name=p,
            )
            for p, sz in group
        ]
        model = layerscan.GGUFModel(srcs)
        try:
            by_layer = {st["layer"]: st for st in model.layer_plan() if st.get("kind") == "moe"}
            t0 = time.perf_counter()
            for lid in missing:
                res = _measure_layer_expert_norms(model, by_layer[lid])
                have_layers[lid] = res
                print(
                    f"  {fam:12s} L{lid:2d} (E={res['experts']:3d}): "
                    f"tot_z_lin={res['total']['max_z_lin']:6.2f} tot_z_log={res['total']['max_z_log']:6.2f} "
                    f"ratio={res['total']['ratio_max_med']:.3f} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
                existing[fam] = {
                    "family": fam,
                    "model_id": sp["model_id"],
                    "repo_id": sp["repo_id"],
                    "layers": [have_layers[k] for k in sorted(have_layers)],
                }
                OUT_PATH.write_text(
                    json.dumps({"families": [existing[k] for k in sorted(existing)]}, indent=2) + "\n",
                    encoding="utf-8",
                )
        finally:
            model.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
