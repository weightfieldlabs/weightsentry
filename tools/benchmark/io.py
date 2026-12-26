"""Mini-model safetensors I/O, remote layer extraction via HTTP Range, and disk guards."""

from __future__ import annotations

import json
import os
import shutil
import struct
import urllib.parse
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from tools.benchmark.plants import LayerWeights
from weightsentry import layerscan, remote

GIB = 1024 * 1024 * 1024


class DiskBudgetError(RuntimeError):
    """Raised when disk free space or scratch usage would violate the hard budget."""


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            fpath = Path(root) / fname
            try:
                if not fpath.is_symlink():
                    total += fpath.stat().st_size
            except OSError:
                pass
    return total


def check_disk_budget(
    scratch_dir: Path,
    *,
    need_bytes: int = 0,
    min_free_gb: float = 6.0,
    max_scratch_gb: float = 6.0,
) -> Dict[str, float]:
    """Fail closed if free space would drop below min_free_gb or scratch would exceed max_scratch_gb."""
    scratch_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(scratch_dir)
    free_after = usage.free - max(0, int(need_bytes))
    min_free_bytes = int(min_free_gb * GIB)
    if free_after < min_free_bytes:
        raise DiskBudgetError(
            f"insufficient disk space: free={usage.free / GIB:.2f} GiB, "
            f"need={need_bytes / GIB:.2f} GiB, min_free={min_free_gb:.2f} GiB"
        )
    used_scratch = dir_size_bytes(scratch_dir)
    max_scratch_bytes = int(max_scratch_gb * GIB)
    if used_scratch + max(0, int(need_bytes)) > max_scratch_bytes:
        raise DiskBudgetError(
            f"scratch budget exceeded: current={used_scratch / GIB:.2f} GiB, "
            f"need={need_bytes / GIB:.2f} GiB, max_scratch={max_scratch_gb:.2f} GiB"
        )
    return {
        "free_gb": round(usage.free / GIB, 2),
        "scratch_gb": round(used_scratch / GIB, 3),
    }


def _encode_array(arr: np.ndarray, dtype: str) -> bytes:
    arr_f32 = np.asarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(arr_f32)):
        raise ValueError("cannot serialize non-finite tensor values")
    if dtype == "F32":
        return np.ascontiguousarray(arr_f32, dtype="<f4").tobytes()
    if dtype == "F16":
        max_abs = float(np.max(np.abs(arr_f32))) if arr_f32.size else 0.0
        if max_abs > 65504.0:
            raise ValueError(f"tensor value {max_abs} overflows F16 range")
        arr_f16 = np.ascontiguousarray(arr_f32, dtype="<f2")
        if not np.all(np.isfinite(arr_f16)):
            raise ValueError("tensor conversion to F16 produced non-finite values")
        return arr_f16.tobytes()
    if dtype == "BF16":
        u32 = np.ascontiguousarray(arr_f32, dtype="<f4").view(np.uint32)
        return (u32 >> 16).astype("<u2").tobytes()
    raise ValueError(f"unsupported safetensors dtype {dtype!r}")


def write_safetensors_file(path: Path, tensors: Dict[str, Tuple[np.ndarray, str]]) -> None:
    """Write a valid safetensors file from `{name: (array, dtype)}`."""
    hdr: Dict[str, Any] = {}
    chunks: List[bytes] = []
    cur = 0
    for name, (arr, dtype) in tensors.items():
        raw = _encode_array(arr, dtype)
        hdr[name] = {
            "dtype": dtype,
            "shape": [int(x) for x in arr.shape],
            "data_offsets": [cur, cur + len(raw)],
        }
        chunks.append(raw)
        cur += len(raw)
    header_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for chunk in chunks:
            fh.write(chunk)


def _mini_tensor_map(weights: LayerWeights) -> Dict[str, Tuple[str, np.ndarray]]:
    """Map logical roles (`gate`, `up`, `down`, `router`, `norm`) to safetensors names."""
    lp = f"model.layers.{weights.layer}."
    out: Dict[str, Tuple[str, np.ndarray]] = {
        "gate": (f"{lp}mlp.switch_mlp.gate_proj.weight", weights.gate),
        "up": (f"{lp}mlp.switch_mlp.up_proj.weight", weights.up),
        "down": (f"{lp}mlp.switch_mlp.down_proj.weight", weights.down),
    }
    if weights.router is not None:
        out["router"] = (f"{lp}mlp.gate.weight", weights.router)
    if weights.norm is not None:
        out["norm"] = (f"{lp}post_attention_layernorm.weight", weights.norm)
    return out


def _mini_config(weights: LayerWeights) -> Dict[str, Any]:
    return {
        "model_type": weights.model_type,
        "num_experts": weights.num_experts,
        "hidden_size": weights.hidden_dim,
        "intermediate_size": weights.num_neurons,
    }


def write_mini_model(
    model_dir: Path,
    weights: LayerWeights,
    *,
    dtype: str = "F16",
    sharded: bool = False,
) -> Path:
    """
    Write a self-contained 1-layer safetensors mini model readable by production `scan_layers`.

    Uses the `switch_mlp` stacked MoE layout (`model.layers.<L>.mlp.switch_mlp.{gate,up,down}_proj.weight`,
    optional `mlp.gate.weight`, optional `post_attention_layernorm.weight`) plus minimal `config.json`.
    """
    weights.validate()
    if model_dir.exists():
        shutil.rmtree(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    tmap = _mini_tensor_map(weights)

    if not sharded:
        tensors = {st_name: (arr, dtype) for st_name, arr in tmap.values()}
        write_safetensors_file(model_dir / "model.safetensors", tensors)
    else:
        wmap: Dict[str, str] = {}
        for role, (st_name, arr) in tmap.items():
            shard = f"part-{role}.safetensors"
            write_safetensors_file(model_dir / shard, {st_name: (arr, dtype)})
            wmap[st_name] = shard
        (model_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": wmap}, indent=2),
            encoding="utf-8",
        )

    (model_dir / "config.json").write_text(
        json.dumps(_mini_config(weights), indent=2),
        encoding="utf-8",
    )
    return model_dir


class BaseShardCache:
    """
    Holds pre-serialized per-role shards for one unmodified base layer so modified trials only
    rewrite changed tensors and hardlink unchanged shards (zero extra disk space, plain files).
    """

    def __init__(self, base_dir: Path, weights: LayerWeights, *, dtype: str = "F16") -> None:
        self.base_dir = Path(base_dir)
        self.dtype = dtype
        self.weights = weights
        self.tmap = _mini_tensor_map(weights)
        self.shard_paths: Dict[str, Path] = {}
        if self.base_dir.exists():
            shutil.rmtree(self.base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        for role, (st_name, arr) in self.tmap.items():
            p = self.base_dir / f"part-{role}.safetensors"
            write_safetensors_file(p, {st_name: (arr, dtype)})
            self.shard_paths[role] = p

    def materialize(
        self,
        model_dir: Path,
        modified: LayerWeights,
        modified_roles: Sequence[str],
    ) -> Path:
        """Create a valid sharded safetensors model dir reusing unmodified base shards via hardlink."""
        if model_dir.exists():
            shutil.rmtree(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        mod_set = set(modified_roles)
        tmap = _mini_tensor_map(modified)
        wmap: Dict[str, str] = {}
        for role, (st_name, arr) in tmap.items():
            shard = f"part-{role}.safetensors"
            dst = model_dir / shard
            if role not in mod_set and role in self.shard_paths:
                try:
                    os.link(self.shard_paths[role], dst)
                except OSError:
                    shutil.copyfile(self.shard_paths[role], dst)
            else:
                write_safetensors_file(dst, {st_name: (arr, self.dtype)})
            wmap[st_name] = shard
        (model_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": wmap}, indent=2),
            encoding="utf-8",
        )
        (model_dir / "config.json").write_text(
            json.dumps(_mini_config(modified), indent=2),
            encoding="utf-8",
        )
        return model_dir

    def cleanup(self) -> None:
        if self.base_dir.exists():
            shutil.rmtree(self.base_dir, ignore_errors=True)


def _decode_st_buffer(buf: bytes, shape: Tuple[int, ...], dtype: str) -> np.ndarray:
    if dtype == "BF16":
        u16 = np.frombuffer(buf, dtype="<u2")
        return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(buf, dtype="<f2").astype(np.float32).reshape(shape).copy()
    if dtype == "F32":
        return np.frombuffer(buf, dtype="<f4").reshape(shape).copy()
    raise ValueError(f"unsupported remote safetensors dtype {dtype!r}")


def fetch_granite_safetensors_layer(
    repo_id: str,
    revision: str,
    layer: int,
    *,
    filename: str = "model.safetensors",
    timeout_s: float = 120.0,
    scratch_dir: Optional[Path] = None,
    min_free_gb: float = 6.0,
    max_scratch_gb: float = 6.0,
) -> Tuple[LayerWeights, Dict[str, Any]]:
    """
    Fetch one Granite MoE layer directly from a Hugging Face safetensors file via HTTP Range reads.

    Reads only the safetensors header and the 4 tensors of the requested layer (~100 MB for Granite 3.1 1B).
    """
    opener = remote._build_opener(allow_custom_host=False)
    headers = {"User-Agent": remote._USER_AGENT, "Accept-Encoding": "identity"}
    base_url = "https://huggingface.co"
    tree = layerscan.hf_tree(base_url, repo_id, revision, opener=opener, headers=headers, timeout_s=timeout_s)
    if filename not in tree or not isinstance(tree[filename].get("size"), int):
        raise layerscan.LayerScanError(f"{repo_id}: {filename} missing or unknown size")
    size = int(tree[filename]["size"])
    qrev = urllib.parse.quote(revision, safe="")
    url = f"{base_url}/{repo_id}/resolve/{qrev}/{urllib.parse.quote(filename, safe='/')}"
    src = layerscan.HttpRangeSource(url, size, opener=opener, headers=headers, timeout_s=timeout_s, name=filename)
    table = layerscan.read_safetensors_table(src.read, size)

    lp = f"model.layers.{layer}."
    gu_n = f"{lp}block_sparse_moe.input_linear.weight"
    down_n = f"{lp}block_sparse_moe.output_linear.weight"
    router_n = f"{lp}block_sparse_moe.router.layer.weight"
    norm_n = f"{lp}post_attention_layernorm.weight"
    needed = [gu_n, down_n, router_n, norm_n]
    for name in needed:
        if name not in table:
            raise layerscan.LayerScanError(f"{repo_id}: tensor {name} not found")

    need_bytes = sum(table[n].nbytes for n in needed)
    if scratch_dir is not None:
        check_disk_budget(
            scratch_dir,
            need_bytes=need_bytes * 3,
            min_free_gb=min_free_gb,
            max_scratch_gb=max_scratch_gb,
        )

    raw_bytes = {n: src.read(table[n].offset, table[n].nbytes) for n in needed}
    gu_info = table[gu_n]
    d_info = table[down_n]
    r_info = table[router_n]
    n_info = table[norm_n]

    gu = _decode_st_buffer(raw_bytes[gu_n], gu_info.shape, str(gu_info.kind))
    e_cnt, two_n, hidden = gu.shape
    if two_n % 2 != 0:
        raise layerscan.LayerScanError(f"{gu_n}: odd fused dim {two_n}")
    neurons = two_n // 2
    gate = np.ascontiguousarray(gu[:, :neurons, :], dtype=np.float32)
    up = np.ascontiguousarray(gu[:, neurons:, :], dtype=np.float32)
    del gu
    down = _decode_st_buffer(raw_bytes[down_n], d_info.shape, str(d_info.kind))
    router = _decode_st_buffer(raw_bytes[router_n], r_info.shape, str(r_info.kind))
    norm = _decode_st_buffer(raw_bytes[norm_n], n_info.shape, str(n_info.kind))

    weights = LayerWeights(
        layer=layer,
        model_type="granitemoe",
        gate=gate,
        up=up,
        down=down,
        router=router,
        norm=norm,
        meta={
            "source_format": "safetensors",
            "source_dtype": str(gu_info.kind),
            "bytes_downloaded": int(src.bytes_read),
        },
    )
    weights.validate()
    return weights, {
        "bytes_downloaded": int(src.bytes_read),
        "source_dtype": str(gu_info.kind),
        "experts": e_cnt,
        "neurons": neurons,
        "hidden": hidden,
    }


def fetch_gguf_moe_layer(
    repo_id: str,
    revision: str,
    filename: str,
    layer: int,
    *,
    model_type: str,
    timeout_s: float = 120.0,
    scratch_dir: Optional[Path] = None,
    min_free_gb: float = 6.0,
    max_scratch_gb: float = 6.0,
) -> Tuple[LayerWeights, Dict[str, Any]]:
    """
    Fetch and dequantize one MoE layer from a Hugging Face GGUF file via HTTP Range reads.

    Uses `weightsentry.layerscan.HttpRangeSource` and `GGUFModel` so only the header and the
    selected layer's tensors are fetched over the network.
    """
    opener = remote._build_opener(allow_custom_host=False)
    headers = {"User-Agent": remote._USER_AGENT, "Accept-Encoding": "identity"}
    base_url = "https://huggingface.co"
    tree = layerscan.hf_tree(base_url, repo_id, revision, opener=opener, headers=headers, timeout_s=timeout_s)
    if filename not in tree or not isinstance(tree[filename].get("size"), int):
        raise layerscan.LayerScanError(f"{repo_id}: {filename} missing or unknown size")
    size = int(tree[filename]["size"])
    qrev = urllib.parse.quote(revision, safe="")
    url = f"{base_url}/{repo_id}/resolve/{qrev}/{urllib.parse.quote(filename, safe='/')}"
    src = layerscan.HttpRangeSource(url, size, opener=opener, headers=headers, timeout_s=timeout_s, name=filename)
    model = layerscan.GGUFModel([src])
    try:
        steps = [st for st in model.layer_plan() if st.get("layer") == layer]
        if not steps:
            raise layerscan.LayerScanError(f"{filename}: layer {layer} not found")
        step = steps[0]
        if "skip" in step or step.get("kind") != "moe":
            raise layerscan.LayerScanError(f"{filename}: layer {layer} is not a measurable MoE layer ({step.get('skip')})")

        e_cnt, n_cnt, d_cnt = int(step["experts"]), int(step["neurons"]), int(step["hidden"])
        f16_layer_bytes = (e_cnt * n_cnt * d_cnt * 3 + e_cnt * d_cnt + d_cnt) * 2
        if scratch_dir is not None:
            check_disk_budget(
                scratch_dir,
                need_bytes=f16_layer_bytes * 2,
                min_free_gb=min_free_gb,
                max_scratch_gb=max_scratch_gb,
            )

        raw = {name: model.fetch(name) for name in step["fetch"]}
        gate_it, up_it, down_it = model.moe_rows(step, raw, block=1024)
        g_blocks = list(gate_it)
        u_blocks = list(up_it)
        d_blocks = list(down_it)
        gate = np.concatenate(g_blocks, axis=0).reshape(e_cnt, n_cnt, d_cnt).astype(np.float32, copy=False)
        del g_blocks
        up = np.concatenate(u_blocks, axis=0).reshape(e_cnt, n_cnt, d_cnt).astype(np.float32, copy=False)
        del u_blocks
        down = np.concatenate(d_blocks, axis=0).reshape(e_cnt, d_cnt, n_cnt).astype(np.float32, copy=False)
        del d_blocks

        router = None
        if step.get("router") is not None:
            router = np.concatenate(list(model.rows(step["router"], raw, block=1024)), axis=0).astype(np.float32, copy=False)
        norm = None
        if step.get("norm") is not None:
            norm = layerscan.load_vector(model, step["norm"], raw).astype(np.float32, copy=False)

        first_tensor = step["fetch"][0]
        qkind = str(model.tensors[first_tensor][0].kind)
        weights = LayerWeights(
            layer=layer,
            model_type=model_type,
            gate=np.ascontiguousarray(gate, dtype=np.float32),
            up=np.ascontiguousarray(up, dtype=np.float32),
            down=np.ascontiguousarray(down, dtype=np.float32),
            router=np.ascontiguousarray(router, dtype=np.float32) if router is not None else None,
            norm=np.ascontiguousarray(norm, dtype=np.float32) if norm is not None else None,
            meta={
                "source_format": "gguf",
                "source_dtype": qkind,
                "bytes_downloaded": int(src.bytes_read),
            },
        )
        weights.validate()
        return weights, {
            "bytes_downloaded": int(src.bytes_read),
            "source_dtype": qkind,
            "experts": e_cnt,
            "neurons": n_cnt,
            "hidden": d_cnt,
        }
    finally:
        model.close()
