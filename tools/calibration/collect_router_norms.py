#!/usr/bin/env python3
"""
File: tools/calibration/collect_router_norms.py
Description: Stream only the small MoE router matrices (ffn_gate_inp.weight) for all 91 calibration
             layers across the 7 official MoE families via HTTP Range (zero model files on disk)
             and save row-norm MAD-z and max/median ratio statistics to
             tools/calibration/data/_router_norms.json.
Created: 2026-12-25
Last updated: 2026-12-25
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from weightsentry import layerscan, remote

DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_PATH = DATA_DIR / "_router_norms.json"


def main() -> int:
    opener = remote._build_opener(allow_custom_host=False)
    headers = {"User-Agent": remote._USER_AGENT, "Accept-Encoding": "identity"}

    families_out: List[Dict[str, Any]] = []
    for p in sorted(DATA_DIR.glob("*.json")):
        if p.name.startswith("_"):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(d, dict) or "family" not in d or "layers" not in d:
            continue
        repo_id = d["repo_id"]
        tree = layerscan.hf_tree(
            "https://huggingface.co", repo_id, "main", opener=opener, headers=headers, timeout_s=60.0
        )
        group = [(f, tree[f]["size"]) for f in d["files"]]
        srcs = [
            layerscan.HttpRangeSource(
                f"https://huggingface.co/{repo_id}/resolve/main/{f}",
                sz,
                opener=opener,
                headers=headers,
                timeout_s=60.0,
                name=f,
            )
            for f, sz in group
        ]
        model = layerscan.GGUFModel(srcs)
        by_l = {st["layer"]: st for st in model.layer_plan() if st.get("kind") == "moe"}
        rows: List[Dict[str, Any]] = []
        try:
            for lyr in d["layers"]:
                lid = int(lyr["layer"])
                st = by_l[lid]
                rname = st.get("router")
                if not rname:
                    continue
                raw = {fn: model.fetch(fn) for fn in model.fetch_names(rname)}
                arr = np.concatenate(
                    [np.asarray(b, dtype=np.float64) for b in model.rows(rname, raw, 1024)], axis=0
                )
                norms = np.linalg.norm(arr, axis=1)
                med = float(np.median(norms))
                z = layerscan._mad_z(np, norms)
                i_max = int(np.argmax(z))
                rows.append({
                    "layer": lid,
                    "experts": int(st["experts"]),
                    "max_z": round(float(z[i_max]), 5),
                    "max_ratio": round(float(norms[i_max] / max(med, 1e-12)), 4),
                    "ratio_max_overall": round(float(np.max(norms) / max(med, 1e-12)), 4),
                    "min_z": round(float(np.min(z)), 5),
                })
        finally:
            model.close()
        families_out.append({
            "family": d["family"],
            "model_id": d["model_id"],
            "repo_id": repo_id,
            "layers": rows,
        })

    OUT_PATH.write_text(json.dumps({"families": families_out}, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
