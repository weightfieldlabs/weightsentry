#!/usr/bin/env python3
"""
File: src/weightsentry/layerscan.py
Description: Lazarus (arXiv:2611.15118) Appendix-D weight-space features for EVERY dense SwiGLU MLP layer,
             computed with numpy only (no MLX), from GGUF files (any quantization the `gguf` package can
             unpack) and from safetensors. One layer is loaded, measured and dropped at a time, so memory
             stays at roughly one layer.

             The features and the triage rule are the same as in `lazarus.run_lazarus_xray` (which looks at
             the last layer only and needs MLX).

             Canonical form: the same model can be stored with its weights rescaled without changing what it
             computes (the official Qwen2.5 GGUFs, for example, move scale between the RMSNorm weight and the
             MLP input columns, and between up and down per neuron). The paper features change under such
             rescaling, so an unmodified model looks different depending on who converted it. Where the pre-MLP norm
             is known, every layer is also measured in a canonical form: the norm weight is folded into the
             gate/up columns and up/down are balanced per neuron. Triage uses the canonical features when they
             exist; `features` keeps the paper values (and stays equal to the MLX path). The thresholds are still WeightSentry's own, unmeasured
             heuristics: a layer with signals is a TRIAGE signal, a layer without signals is not proof of
             absence. A layer that cannot be measured is reported as SKIPPED with a reason, never as clean.

             Optional dependencies: numpy, gguf (`pip install "weightsentry[layers]"`). The core package
             stays dependency-free; everything here imports lazily.
Created: 2026-12-12
Last updated: 2026-12-25
"""

from __future__ import annotations

import http.client
import importlib
import json
import math
import os
import re
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from weightsentry.types import GateError, StructuredLogger

TRIAGE_NOTE = (
    "Triage signal only: no weight anomaly found is not proof of absence of weight tampering. "
    "MoE single-model thresholds are calibrated on 91 layers across 7 official MoE model families "
    "(at most 10% of layers flagged per held-out family; pooled check can still flag without sibling confirmation); "
    "dense-layer and weight-delta thresholds remain unmeasured heuristics."
)

MAX_GGUF_HEADER_BYTES = 512 * 1024 * 1024
MAX_GGUF_TENSORS = 1_000_000
MAX_GGUF_STRING = 64 * 1024 * 1024
MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024
READ_CHUNK = 8 * 1024 * 1024

GGUF_FFN_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)\.weight$")
GGUF_BLOCK_RE = re.compile(r"^blk\.(\d+)\.")
GGUF_MOE_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down|gate_up)_exps\.weight$")
GGUF_MOE_BIAS_RE = re.compile(
    r"^blk\.(\d+)\.ffn_(?:(?:gate|up|down|gate_up)_exps|gate_inp|(?:gate|up|down)_shexp)\.(?!weight$)[a-z0-9_]+$"
)
GGUF_MOE_BLOCK_RE = re.compile(r"^blk\.(\d+)\.(?:ffn_|exp_probs_b(?:\.|$)|moe_)")
GGUF_UNSUPPORTED_MOE_RE = re.compile(
    r"^blk\.(\d+)\.ffn_(?:[a-z0-9_]+_chexps|latent_(?:down|up)|norm_exps)(?:\.[a-z0-9_]+)?$"
)
ST_FFN_RE = re.compile(r"^(.*?layers\.)(\d+)\.mlp\.(gate|up|down)_proj\.weight$")
ST_BLOCK_RE = re.compile(r"^(.*?layers\.)(\d+)\.")
ST_MOE_RE = re.compile(r"^(.*?layers\.)(\d+)\.(?:mlp\.(?:experts|switch_mlp)|block_sparse_moe)\.")
_ST_MOE_BIAS_SUFFIX_RE = re.compile(
    r"^(?:"
    r"(?:mlp|block_sparse_moe)\.(?:experts|switch_mlp)\.(?:(?:[a-z0-9_]+\.)*[a-z0-9_]+(?:_proj_bias|\.bias)|bias)"
    r"|mlp\.shared_experts?\.[a-z0-9_]+(?:_proj_bias|\.bias)"
    r"|mlp\.(?:gate|router)\.bias"
    r"|block_sparse_moe\.(?:input_linear|output_linear|gate|router\.layer)\.bias"
    r")$"
)
ST_NON_DECODER_PREFIX_RE = re.compile(
    r"(?:^|\.)(?:mtp|vision_tower|vision_model|visual|audio_tower|audio_model)\."
)
ST_PER_EXPERT_HF_RE = re.compile(r"^mlp\.experts\.(\d+)\.")
ST_PER_EXPERT_MIXTRAL_RE = re.compile(r"^block_sparse_moe\.experts\.(\d+)\.")
_ST_ATTN_PREFIXES = ("self_attn.", "attention.", "attn.", "linear_attn.")

# GGUF metadata value types -> fixed byte size (strings = 8, arrays = 9 are handled separately)
_GGUF_SCALAR_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

# safetensors dtypes we can turn into float32 without extra packages
_ST_DTYPES = {"F32": 4, "F16": 2, "BF16": 2, "F64": 8}


class LayerScanError(Exception):
    """The model layout or a header could not be read. The caller reports the whole scan as SKIPPED."""


# ---------------------------------------------------------------- byte sources

class FileSource:
    """Random access to a local file. The same interface (`size`, `read(offset, length)`) fits HTTP Range."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.size = self.path.stat().st_size
        self._fh = self.path.open("rb")
        self._lock = threading.Lock()

    def read(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0 or offset + length > self.size:
            raise LayerScanError(f"read beyond end of {self.path.name}: offset={offset} length={length} size={self.size}")
        # several fetch threads read at once: no shared file position
        if hasattr(os, "pread"):
            parts, pos = [], offset
            while pos < offset + length:
                chunk = os.pread(self._fh.fileno(), offset + length - pos, pos)
                if not chunk:
                    break
                parts.append(chunk)
                pos += len(chunk)
            data = b"".join(parts) if len(parts) != 1 else parts[0]
        else:
            with self._lock:
                self._fh.seek(offset)
                data = self._fh.read(length)
        if len(data) != length:
            raise LayerScanError(f"short read in {self.path.name} at {offset}")
        return data

    def close(self) -> None:
        self._fh.close()


class _Cursor:
    """Sequential reader over a byte source with a bounded, growing buffer (for headers)."""

    def __init__(self, read: Callable[[int, int], bytes], size: int, limit: int) -> None:
        self._read, self._size, self._limit = read, size, limit
        self.buf, self.pos = bytearray(), 0

    def _need(self, n: int) -> None:
        end = self.pos + n
        if end > self._limit:
            raise LayerScanError(f"header larger than {self._limit} bytes")
        if end > self._size:
            raise LayerScanError("header runs past the end of the file")
        while len(self.buf) < end:
            more = min(max(READ_CHUNK, end - len(self.buf)), self._size - len(self.buf))
            self.buf += self._read(len(self.buf), more)

    def take(self, n: int) -> bytes:
        self._need(n)
        out = bytes(self.buf[self.pos:self.pos + n])
        self.pos += n
        return out

    def skip(self, n: int) -> None:
        self._need(n)
        self.pos += n

    def unpack(self, fmt: str) -> Any:
        size = struct.calcsize("<" + fmt)
        return struct.unpack("<" + fmt, self.take(size))[0]

    def string(self) -> str:
        n = self.unpack("Q")
        if n > MAX_GGUF_STRING:
            raise LayerScanError(f"GGUF string of {n} bytes")
        return self.take(n).decode("utf-8", "replace")


# ---------------------------------------------------------------- tensor tables

class TensorInfo:
    __slots__ = ("name", "shape", "kind", "offset", "nbytes")

    def __init__(self, name: str, shape: Tuple[int, ...], kind: Any, offset: int, nbytes: int) -> None:
        self.name, self.shape, self.kind, self.offset, self.nbytes = name, shape, kind, offset, nbytes


def read_gguf_table(read: Callable[[int, int], bytes], size: int) -> Tuple[Dict[str, TensorInfo], Dict[str, Any]]:
    """
    Parse the GGUF header (metadata is skipped except architecture and alignment) and return the tensor
    table with absolute offsets and byte sizes. Shapes are numpy order (ggml ne reversed).
    """
    from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType

    c = _Cursor(read, size, MAX_GGUF_HEADER_BYTES)
    if c.take(4) != b"GGUF":
        raise LayerScanError("not a GGUF file (magic)")
    version = c.unpack("I")
    if version not in (2, 3):
        raise LayerScanError(f"unsupported GGUF version {version}")
    n_tensors, n_kv = c.unpack("Q"), c.unpack("Q")
    if n_tensors > MAX_GGUF_TENSORS:
        raise LayerScanError(f"{n_tensors} tensors in the table")
    meta: Dict[str, Any] = {"version": version, "alignment": 32}

    def skip_value(vtype: int) -> None:
        if vtype == 8:
            c.skip(c.unpack("Q"))
        elif vtype == 9:
            itype, count = c.unpack("I"), c.unpack("Q")
            if itype == 8:
                for _ in range(count):
                    c.skip(c.unpack("Q"))
            elif itype in _GGUF_SCALAR_SIZE:
                c.skip(_GGUF_SCALAR_SIZE[itype] * count)
            else:
                raise LayerScanError(f"unsupported GGUF array item type {itype}")
        elif vtype in _GGUF_SCALAR_SIZE:
            c.skip(_GGUF_SCALAR_SIZE[vtype])
        else:
            raise LayerScanError(f"unsupported GGUF value type {vtype}")

    for _ in range(n_kv):
        key, vtype = c.string(), c.unpack("I")
        if key == "general.alignment" and vtype == 4:
            meta["alignment"] = c.unpack("I")
        elif key == "general.architecture" and vtype == 8:
            meta["architecture"] = c.string()
        else:
            skip_value(vtype)
    if meta["alignment"] <= 0 or meta["alignment"] & (meta["alignment"] - 1):
        raise LayerScanError(f"bad general.alignment {meta['alignment']}")

    raw: List[Tuple[str, Tuple[int, ...], int, int]] = []
    for _ in range(n_tensors):
        name = c.string()
        n_dims = c.unpack("I")
        if not 1 <= n_dims <= 8:
            raise LayerScanError(f"{name}: {n_dims} dimensions")
        ne = tuple(c.unpack("Q") for _ in range(n_dims))
        gtype, rel = c.unpack("I"), c.unpack("Q")
        raw.append((name, ne, gtype, rel))
    align = meta["alignment"]
    data_start = (c.pos + align - 1) // align * align
    meta["data_start"] = data_start

    tensors: Dict[str, TensorInfo] = {}
    for name, ne, gtype, rel in raw:
        try:
            kind = GGMLQuantizationType(gtype)
            block, block_bytes = GGML_QUANT_SIZES[kind]
        except (ValueError, KeyError):
            kind, block, block_bytes = gtype, 0, 0  # unknown type: kept, measured later as SKIPPED
        n_elems = math.prod(ne)
        nbytes = (n_elems // block) * block_bytes if block else 0
        if block and n_elems % block:
            raise LayerScanError(f"{name}: {n_elems} elements not a multiple of block size {block}")
        off = data_start + rel
        if nbytes and off + nbytes > size:
            raise LayerScanError(f"{name}: tensor data runs past the end of the file")
        tensors[name] = TensorInfo(name, tuple(reversed(ne)), kind, off, nbytes)
    return tensors, meta


def read_safetensors_table(read: Callable[[int, int], bytes], size: int) -> Dict[str, TensorInfo]:
    """Parse one safetensors header and return its tensor table with absolute offsets."""
    if size < 8:
        raise LayerScanError("truncated safetensors file")
    (hlen,) = struct.unpack("<Q", read(0, 8))
    if hlen == 0 or hlen > MAX_SAFETENSORS_HEADER_BYTES or 8 + hlen > size:
        raise LayerScanError(f"unreasonable safetensors header length {hlen}")
    hdr = json.loads(read(8, hlen).decode("utf-8"))
    if not isinstance(hdr, dict):
        raise LayerScanError("safetensors header is not a JSON object")
    base = 8 + hlen
    out: Dict[str, TensorInfo] = {}
    for name, val in hdr.items():
        if name == "__metadata__" or not isinstance(val, dict):
            continue
        start, end = (int(x) for x in val.get("data_offsets", (0, 0)))
        shape = tuple(int(x) for x in val.get("shape", ()))
        if start < 0 or end < start or base + end > size:
            raise LayerScanError(f"{name}: data_offsets out of range")
        out[name] = TensorInfo(name, shape, str(val.get("dtype")), base + start, end - start)
    return out


# ---------------------------------------------------------------- models: tensor lookup + loading

class Model:
    """A model as a set of named tensors. `layers()` yields the dense SwiGLU MLP triples per layer index."""

    fmt = ""
    norm_offset = 0.0  # added to the stored norm weight to get the multiplier (HF Gemma stores w, uses 1 + w)

    def __init__(self) -> None:
        self.tensors: Dict[str, Tuple[TensorInfo, Callable[[int, int], bytes]]] = {}
        self.meta: Dict[str, Any] = {}

    def fetch(self, name: str) -> bytes:
        """The raw bytes of one tensor (I/O only, safe to run in a worker thread)."""
        info, read = self.tensors[name]
        self.check(name)
        return read(info.offset, info.nbytes)

    def check(self, name: str) -> None:
        """Raise LayerScanError before any download if the tensor cannot be unpacked."""

    def decode(self, name: str, raw: bytes) -> Any:
        raise NotImplementedError

    def load(self, name: str) -> Any:
        return self.decode(name, self.fetch(name))

    def decode_rows(self, name: str, buf: bytes, block: int) -> Iterator[Any]:
        """The tensor as float32 row blocks [block, cols] (only one block unpacked at a time where possible)."""
        w = self.decode(name, buf)
        w = w.reshape(-1, w.shape[-1])
        for r0 in range(0, w.shape[0], block):
            yield w[r0:r0 + block]

    def nbytes(self, names: Sequence[str]) -> int:
        return sum(self.tensors[n][0].nbytes for n in names if n in self.tensors)

    # ---- Model weight-access contract: every consumer reads weights only through these three.

    def logical_shape(self, name: str) -> Tuple[int, ...]:
        """The unpacked shape of tensor `name` in numpy order (a packed MLX weight is stored narrower)."""
        return tuple(self.tensors[name][0].shape)

    def fetch_names(self, name: str) -> List[str]:
        """
        Every stored tensor needed to unpack the logical tensor `name`, `name` first. Default: just `name`.
        A quantized MLX weight also needs its `.scales` and `.biases`; the plan puts all of them into
        step["fetch"], so they are downloaded, counted and Xet-compared like any other tensor.
        """
        return [name]

    def rows(self, name: str, raw: Dict[str, bytes], block: int) -> Iterator[Any]:
        """
        The logical tensor `name` as float32 row blocks [<=block, cols], from the fetched bytes in `raw`.
        Pops `name` and its companions (fetch_names) from `raw` before yielding, so the bytes are released.
        """
        buf = raw.pop(name)
        for extra in self.fetch_names(name)[1:]:
            raw.pop(extra, None)
        return self.decode_rows(name, buf, block)

    def moe_rows(self, step: Dict[str, Any], raw: Dict[str, bytes], block: int) -> Tuple[Iterator[Any], Iterator[Any], Iterator[Any]]:
        """
        The routed experts of one MoE step as three row-block iterators, expert-major:
        - gate, up: float32 blocks [<=block, D]; E*N rows in total; row r is expert r // N, neuron r % N.
        - down: float32 blocks [<=block, N]; E*D rows in total; row r is expert r // D, hidden unit r % D
          (each expert's down projection is [D, N], like a dense down_proj).
        Blocks may straddle expert boundaries, but gate and up must yield blocks of the same row count in
        lockstep (the consumer zips them). Pops the expert tensors from `raw`. Formats without MoE
        support raise LayerScanError (the plan never emits a MoE step for them).
        """
        raise LayerScanError(f"{self.fmt or 'this format'}: mixture-of-experts layers not supported")

    def layer_plan(self) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def close(self) -> None:
        pass


_DEQUANT_ROWS = 1024


def _gguf_fused_half_rows(raw_3d: Any, kind: Any, name: str, experts: int, neurons: int,
                          hidden: int, half: int, block: int) -> Iterator[Any]:
    """
    Yield one half (half=0 gate, half=1 up) of a fused GGUF ffn_gate_up_exps tensor (E, 2*N, D)
    as float32 row blocks [<=block, D], expert-major.

    Layout verified against ggml-org/llama.cpp commit 5090ef2882aa8c665218b633b840ef48afd186c0:
    - src/llama-model.cpp (create_tensor_gate_up_exps): ggml shape {n_embd, n_ff*2, n_expert}
      -> numpy shape (E, 2*N, D).
    - src/llama-graph.cpp (llm_graph_context::build_moe_ffn): within each expert, rows [0, N)
      are gate (offset 0) and rows [N, 2*N) are up (offset n_ff * nb[0]).
    """
    import numpy as np
    from gguf import quants

    total = experts * neurons
    off = half * neurons
    for r0 in range(0, total, block):
        r1 = min(r0 + block, total)
        e0, e1 = r0 // neurons, (r1 - 1) // neurons
        if e0 == e1:
            s0 = r0 % neurons
            chunk = raw_3d[e0, off + s0:off + s0 + (r1 - r0), :]
        else:
            parts = []
            for e in range(e0, e1 + 1):
                s0 = (r0 % neurons) if e == e0 else 0
                s1 = ((r1 - 1) % neurons + 1) if e == e1 else neurons
                parts.append(raw_3d[e, off + s0:off + s1, :])
            chunk = np.concatenate(parts, axis=0)
        try:
            blk = quants.dequantize(chunk, kind)
        except NotImplementedError as exc:
            raise LayerScanError(f"{name}: no dequantizer for {kind.name}") from exc
        except ValueError as exc:
            raise LayerScanError(f"{name}: cannot unpack ({exc})") from exc
        yield np.asarray(blk, dtype=np.float32).reshape(-1, hidden)


class GGUFModel(Model):
    fmt = "gguf"

    def __init__(self, sources: Sequence[Any]) -> None:
        super().__init__()
        self.sources = list(sources)
        self.part_of: Dict[str, int] = {}
        for i, src in enumerate(self.sources):
            table, meta = read_gguf_table(src.read, src.size)
            if i == 0:
                self.meta = meta
            for name, info in table.items():
                self.tensors[name] = (info, src.read)
                self.part_of[name] = i

    def check(self, name: str) -> None:
        from gguf.constants import GGMLQuantizationType

        info = self.tensors[name][0]
        if not isinstance(info.kind, GGMLQuantizationType) or not info.nbytes:
            raise LayerScanError(f"{name}: tensor type {info.kind} cannot be unpacked")

    def decode(self, name: str, buf: bytes) -> Any:
        import numpy as np
        info = self.tensors[name][0]
        rows = int(np.prod(info.shape[:-1])) if len(info.shape) > 1 else 1
        out = np.empty((rows, info.shape[-1]), dtype=np.float32)
        r0 = 0
        for blk in self.decode_rows(name, buf, _DEQUANT_ROWS):
            out[r0:r0 + len(blk)] = blk
            r0 += len(blk)
        return out.reshape(info.shape)

    def decode_rows(self, name: str, buf: bytes, block: int) -> Iterator[Any]:
        import numpy as np
        from gguf import quants

        info = self.tensors[name][0]
        raw = np.frombuffer(buf, dtype=np.uint8)
        rows = int(np.prod(info.shape[:-1])) if len(info.shape) > 1 else 1
        if rows <= 0 or len(raw) % rows:
            raise LayerScanError(f"{name}: {len(raw)} bytes do not split into {rows} rows")
        raw = raw.reshape(rows, len(raw) // rows)
        for r0 in range(0, rows, block):
            # row blocks: the dequantizer's temporaries stay small (a 7B MLP tensor is ~270 MB as float32)
            try:
                blk = quants.dequantize(raw[r0:r0 + block], info.kind)
            except NotImplementedError as exc:
                raise LayerScanError(f"{name}: no dequantizer for {info.kind.name}") from exc
            except ValueError as exc:
                raise LayerScanError(f"{name}: cannot unpack ({exc})") from exc
            yield np.asarray(blk, dtype=np.float32).reshape(-1, info.shape[-1])

    def _moe_step(self, i: int) -> Dict[str, Any]:
        """Build and validate one GGUF MoE plan step, or return a SKIPPED step on any inconsistency."""
        if any(f"blk.{i}.ffn_{p}.weight" in self.tensors for p in ("gate", "up", "down")):
            return {"layer": i, "skip": "mixture-of-experts block also has a dense MLP (not supported)"}

        gate_n = f"blk.{i}.ffn_gate_exps.weight"
        up_n = f"blk.{i}.ffn_up_exps.weight"
        gate_up_n = f"blk.{i}.ffn_gate_up_exps.weight"
        down_n = f"blk.{i}.ffn_down_exps.weight"

        has_fused = gate_up_n in self.tensors
        has_sep = gate_n in self.tensors or up_n in self.tensors
        if has_fused and has_sep:
            return {"layer": i, "skip": "mixture-of-experts ambiguous: both ffn_gate_up_exps and separate ffn_gate/up_exps present"}

        if has_fused:
            if down_n not in self.tensors:
                return {"layer": i, "skip": "mixture-of-experts incomplete (missing down)"}
            sgu = self.logical_shape(gate_up_n)
            sd = self.logical_shape(down_n)
            if len(sgu) != 3 or len(sd) != 3 or sgu[1] % 2 != 0:
                return {"layer": i, "skip": f"mixture-of-experts incompatible shapes gate_up={sgu} down={sd}"}
            experts, two_n, hidden = sgu
            neurons = two_n // 2
            if experts < 1 or neurons < 2 or hidden < 1 or sd != (experts, hidden, neurons):
                return {"layer": i, "skip": f"mixture-of-experts incompatible shapes gate_up={sgu} down={sd}"}
            expert_fetch = [gate_up_n, down_n]
            spec: Dict[str, Any] = {"layout": "fused", "gate_up": gate_up_n, "down": down_n}
        else:
            missing = [p for p, n in (("gate", gate_n), ("up", up_n), ("down", down_n)) if n not in self.tensors]
            if missing:
                return {"layer": i, "skip": f"mixture-of-experts incomplete (missing {', '.join(missing)})"}
            sg = self.logical_shape(gate_n)
            su = self.logical_shape(up_n)
            sd = self.logical_shape(down_n)
            if len(sg) != 3 or sg != su or len(sd) != 3:
                return {"layer": i, "skip": f"mixture-of-experts incompatible shapes gate={sg} up={su} down={sd}"}
            experts, neurons, hidden = sg
            if experts < 1 or neurons < 2 or hidden < 1 or sd != (experts, hidden, neurons):
                return {"layer": i, "skip": f"mixture-of-experts incompatible shapes gate={sg} up={su} down={sd}"}
            expert_fetch = [gate_n, up_n, down_n]
            spec = {"layout": "separate", "gate": gate_n, "up": up_n, "down": down_n}

        norm_n = f"blk.{i}.ffn_norm.weight"
        norm: Optional[str] = None
        if norm_n in self.tensors:
            sn = self.logical_shape(norm_n)
            if sn != (hidden,):
                return {"layer": i, "skip": f"mixture-of-experts incompatible norm shape {sn}, expected ({hidden},)"}
            norm = norm_n

        router_n = f"blk.{i}.ffn_gate_inp.weight"
        router: Optional[str] = None
        if router_n in self.tensors:
            sr = self.logical_shape(router_n)
            if sr != (experts, hidden):
                return {"layer": i, "skip": f"mixture-of-experts incompatible router shape {sr}, expected ({experts}, {hidden})"}
            router = router_n

        sh_names = {p: f"blk.{i}.ffn_{p}_shexp.weight" for p in ("gate", "up", "down")}
        present_sh = [p for p, n in sh_names.items() if n in self.tensors]
        shared: Optional[Dict[str, str]] = None
        if present_sh:
            missing_sh = [p for p in ("gate", "up", "down") if p not in present_sh]
            if missing_sh:
                return {"layer": i, "skip": f"mixture-of-experts incomplete shared expert (missing {', '.join(missing_sh)})"}
            ssg, ssu, ssd = (self.logical_shape(sh_names[p]) for p in ("gate", "up", "down"))
            if len(ssg) != 2 or ssg != ssu or ssg[0] < 2 or ssg[1] != hidden or ssd != (hidden, ssg[0]):
                return {"layer": i, "skip": f"mixture-of-experts incompatible shared expert shapes gate={ssg} up={ssu} down={ssd}"}
            shared = sh_names

        fetch = list(expert_fetch)
        if norm is not None:
            fetch.append(norm)
        if router is not None:
            fetch.append(router)
        if shared is not None:
            fetch.extend(shared.values())
        fetch_set = set(fetch)
        identity = sorted(
            n for n in self.tensors
            if n not in fetch_set
            and (mb := GGUF_MOE_BLOCK_RE.match(n)) is not None
            and int(mb.group(1)) == i
        )
        return {
            "layer": i,
            "kind": "moe",
            "experts": experts,
            "neurons": neurons,
            "hidden": hidden,
            "norm": norm,
            "router": router,
            "shared": shared,
            "fetch": fetch,
            "identity": identity,
            "spec": spec,
        }

    def layer_plan(self) -> List[Dict[str, Any]]:
        base_plan = _plan(self.tensors, GGUF_BLOCK_RE, GGUF_FFN_RE, GGUF_MOE_RE,
                          lambda i, part: f"blk.{i}.ffn_{part}.weight",
                          norm_of=lambda i: f"blk.{i}.ffn_norm.weight")
        unsupported: Dict[int, List[str]] = {}
        moe_biases: Dict[int, List[str]] = {}
        moe_blocks: set[int] = set()
        for name in self.tensors:
            mu = GGUF_UNSUPPORTED_MOE_RE.match(name)
            if mu:
                unsupported.setdefault(int(mu.group(1)), []).append(name)
                continue
            mb = GGUF_MOE_BIAS_RE.match(name)
            if mb:
                moe_biases.setdefault(int(mb.group(1)), []).append(name)
                continue
            mm = GGUF_MOE_RE.match(name)
            if mm:
                moe_blocks.add(int(mm.group(1)))
        plan: List[Dict[str, Any]] = []
        for step in base_plan:
            i = step["layer"]
            if i in unsupported:
                names = ", ".join(sorted(unsupported[i]))
                plan.append({"layer": i, "skip": f"mixture-of-experts layout not supported ({names})"})
            elif i in moe_biases:
                names = ", ".join(sorted(moe_biases[i]))
                plan.append({"layer": i, "skip": f"mixture-of-experts layout not supported (expert/router biases: {names})"})
            elif i in moe_blocks:
                plan.append(self._moe_step(i))
            else:
                plan.append(step)
        return plan

    def moe_rows(self, step: Dict[str, Any], raw: Dict[str, bytes], block: int) -> Tuple[Iterator[Any], Iterator[Any], Iterator[Any]]:
        import numpy as np

        if block <= 0:
            raise LayerScanError(f"block size must be positive, got {block}")
        spec = step.get("spec")
        layout = spec.get("layout") if isinstance(spec, dict) else None

        def _pop(name: str) -> bytes:
            if name not in raw:
                raise LayerScanError(f"missing raw tensor {name}")
            return raw.pop(name)

        if layout == "separate":
            gate_n, up_n, down_n = spec["gate"], spec["up"], spec["down"]
            gate_buf, up_buf, down_buf = _pop(gate_n), _pop(up_n), _pop(down_n)
            self.check(gate_n)
            self.check(up_n)
            self.check(down_n)
            return (
                self.decode_rows(gate_n, gate_buf, block),
                self.decode_rows(up_n, up_buf, block),
                self.decode_rows(down_n, down_buf, block),
            )
        if layout == "fused":
            gu_n, down_n = spec["gate_up"], spec["down"]
            gu_buf, down_buf = _pop(gu_n), _pop(down_n)
            self.check(gu_n)
            self.check(down_n)
            info = self.tensors[gu_n][0]
            if len(info.shape) != 3 or info.shape[1] % 2 != 0:
                raise LayerScanError(f"{gu_n}: expected fused shape (E, 2*N, D), got {info.shape}")
            experts, two_n, hidden = info.shape
            neurons = two_n // 2
            raw_u8 = np.frombuffer(gu_buf, dtype=np.uint8)
            total_rows = experts * two_n
            if total_rows <= 0 or len(raw_u8) % total_rows:
                raise LayerScanError(f"{gu_n}: {len(raw_u8)} bytes do not split into {total_rows} rows")
            raw_3d = raw_u8.reshape(experts, two_n, len(raw_u8) // total_rows)
            gate_it = _gguf_fused_half_rows(raw_3d, info.kind, gu_n, experts, neurons, hidden, 0, block)
            up_it = _gguf_fused_half_rows(raw_3d, info.kind, gu_n, experts, neurons, hidden, 1, block)
            down_it = self.decode_rows(down_n, down_buf, block)
            return gate_it, up_it, down_it
        raise LayerScanError(f"unsupported GGUF MoE layout: {layout!r}")

    def close(self) -> None:
        for src in self.sources:
            if hasattr(src, "close"):
                src.close()


class SafetensorsModel(Model):
    fmt = "safetensors"

    _PREFERRED_PREFIXES = (
        "model.layers.",
        "model.language_model.layers.",
        "language_model.model.layers.",
        "transformer.layers.",
        "layers.",
    )

    def __init__(self, model_dir: Path) -> None:
        from weightsentry import mlxquant

        super().__init__()
        self.dir = Path(model_dir).resolve()
        self._files: List[FileSource] = []
        idx = self.dir / "model.safetensors.index.json"
        if idx.is_file():
            wmap = json.loads(idx.read_text(encoding="utf-8")).get("weight_map")
            if not isinstance(wmap, dict):
                raise LayerScanError("invalid weight_map in model.safetensors.index.json")
            shards = sorted(set(wmap.values()))
        elif (self.dir / "model.safetensors").is_file():
            shards = ["model.safetensors"]
        else:
            raise LayerScanError(f"no model.safetensors or index in {self.dir}")
        for rel in shards:
            p = (self.dir / rel).resolve()
            if p.parent != self.dir or p.is_symlink() or not p.is_file():
                raise LayerScanError(f"shard {rel!r} is not a plain file inside the model directory")
            src = FileSource(p)
            self._files.append(src)
            for name, info in read_safetensors_table(src.read, src.size).items():
                self.tensors[name] = (info, src.read)
        cfg_path = self.dir / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        self._cfg: Dict[str, Any] = cfg if isinstance(cfg, dict) else {}
        self._qcfg: Optional[Dict[str, Any]] = mlxquant.extract_quant_config(self._cfg)
        tcfg = self._cfg.get("text_config") if isinstance(self._cfg.get("text_config"), dict) else {}
        mtype = str(tcfg.get("model_type") or self._cfg.get("model_type") or "")
        self.meta["architecture"] = mtype or None
        self._norm_name, self.norm_offset = None, 0.0
        if mtype in (
            "llama", "mistral", "qwen2", "qwen3", "phi3", "granite", "smollm3",
            "qwen2_moe", "qwen3_moe", "olmoe", "mixtral", "granitemoe", "granitemoehybrid",
            "deepseek_v2", "deepseek_v3",
        ):
            self._norm_name = "post_attention_layernorm.weight"
        elif mtype in ("gemma2", "gemma3", "gemma3_text"):
            self._norm_name, self.norm_offset = "pre_feedforward_layernorm.weight", 1.0
        self._prefix = self._detect_prefix()

    def _detect_prefix(self) -> str:
        prefix_layers: Dict[str, set[int]] = {}
        for name in self.tensors:
            m = ST_FFN_RE.match(name) or ST_MOE_RE.match(name)
            if m:
                pre = m.group(1)
                if not ST_NON_DECODER_PREFIX_RE.search(pre):
                    prefix_layers.setdefault(pre, set()).add(int(m.group(2)))
        if not prefix_layers:
            return ""
        return max(
            prefix_layers,
            key=lambda p: (
                len(prefix_layers[p]),
                p in self._PREFERRED_PREFIXES,
                -self._PREFERRED_PREFIXES.index(p) if p in self._PREFERRED_PREFIXES else -999,
            ),
        )

    def _mlx_companions(self, name: str) -> Optional[Tuple[str, str]]:
        info = self.tensors.get(name, (None,))[0]
        if info is None or str(info.kind) != "U32":
            return None
        stem = name[:-7] if name.endswith(".weight") else name
        sn, bn = f"{stem}.scales", f"{stem}.biases"
        if sn in self.tensors and bn in self.tensors:
            return sn, bn
        return None

    def _mlx_spec(self, name: str) -> Optional[Tuple[str, str, int, int, str]]:
        from weightsentry import mlxquant

        info = self.tensors[name][0]
        if str(info.kind) != "U32":
            return None
        if self._qcfg is None:
            raise LayerScanError(f"{name}: dtype U32 not supported (pre-quantized safetensors?)")
        try:
            bits, gs, mode = mlxquant.resolve_quant_params(self._qcfg, name)
        except mlxquant.MlxQuantError as exc:
            raise LayerScanError(f"{name}: {exc}") from exc
        comp = self._mlx_companions(name)
        if comp is None:
            raise LayerScanError(f"{name}: dtype U32 not supported (pre-quantized safetensors?)")
        sn, bn = comp
        s_info, b_info = self.tensors[sn][0], self.tensors[bn][0]
        if str(s_info.kind) not in _ST_DTYPES:
            raise LayerScanError(f"{sn}: dtype {s_info.kind} not supported for MLX scales")
        if str(b_info.kind) not in _ST_DTYPES:
            raise LayerScanError(f"{bn}: dtype {b_info.kind} not supported for MLX biases")
        try:
            mlxquant.logical_shape(info.shape, s_info.shape, b_info.shape, bits, gs, mode)
        except mlxquant.MlxQuantError as exc:
            raise LayerScanError(f"{name}: {exc}") from exc
        return sn, bn, bits, gs, mode

    def _expand_fetch(self, names: Sequence[str]) -> List[str]:
        out: List[str] = []
        seen: set[str] = set()
        for n in names:
            for fn in self.fetch_names(n):
                if fn not in seen:
                    seen.add(fn)
                    out.append(fn)
        return out

    def check(self, name: str) -> None:
        dtype = str(self.tensors[name][0].kind)
        if dtype in _ST_DTYPES:
            return
        if dtype == "U32":
            self._mlx_spec(name)
            return
        raise LayerScanError(f"{name}: dtype {dtype} not supported (pre-quantized safetensors?)")

    def fetch_names(self, name: str) -> List[str]:
        comp = self._mlx_companions(name)
        if comp is not None:
            return [name, comp[0], comp[1]]
        return [name]

    def logical_shape(self, name: str) -> Tuple[int, ...]:
        from weightsentry import mlxquant

        spec = self._mlx_spec(name)
        if spec is None:
            return tuple(self.tensors[name][0].shape)
        sn, bn, bits, gs, mode = spec
        try:
            return mlxquant.logical_shape(
                self.tensors[name][0].shape,
                self.tensors[sn][0].shape,
                self.tensors[bn][0].shape,
                bits,
                gs,
                mode,
            )
        except mlxquant.MlxQuantError as exc:
            raise LayerScanError(f"{name}: {exc}") from exc

    def decode(self, name: str, buf: bytes) -> Any:
        import numpy as np

        info = self.tensors[name][0]
        dtype = str(info.kind)
        if dtype == "U32":
            raise LayerScanError(f"{name}: MLX-quantized tensor requires scales/biases via rows()")
        if dtype == "BF16":
            w = (np.frombuffer(buf, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
        else:
            w = np.frombuffer(buf, dtype={"F32": "<f4", "F16": "<f2", "F64": "<f8"}[dtype]).astype(np.float32)
        return w.reshape(info.shape)

    def decode_rows(self, name: str, buf: bytes, block: int) -> Iterator[Any]:
        import numpy as np

        if block <= 0:
            raise LayerScanError(f"{name}: block size must be positive, got {block}")
        info = self.tensors[name][0]
        dtype = str(info.kind)
        if dtype not in _ST_DTYPES:
            raise LayerScanError(f"{name}: dtype {dtype} not supported")
        expected = math.prod(info.shape) * _ST_DTYPES[dtype]
        if len(buf) != expected:
            raise LayerScanError(f"{name}: got {len(buf)} bytes, expected {expected} for shape {info.shape}")
        np_dtype = {"BF16": "<u2", "F32": "<f4", "F16": "<f2", "F64": "<f8"}[dtype]
        flat = np.frombuffer(buf, dtype=np_dtype).reshape(-1, info.shape[-1])
        for r0 in range(0, flat.shape[0], block):
            x = flat[r0:r0 + block]
            if dtype == "BF16":
                yield (x.astype(np.uint32) << 16).view(np.float32)
            else:
                yield x.astype(np.float32)

    def rows(self, name: str, raw: Dict[str, bytes], block: int) -> Iterator[Any]:
        from weightsentry import mlxquant

        if block <= 0:
            raise LayerScanError(f"{name}: block size must be positive, got {block}")
        spec = self._mlx_spec(name)
        if spec is None:
            if name not in raw:
                raise LayerScanError(f"{name}: missing fetched tensor bytes")
            buf = raw.pop(name)
            return self.decode_rows(name, buf, block)
        sn, bn, bits, gs, mode = spec
        for req in (name, sn, bn):
            if req not in raw:
                raise LayerScanError(f"{name}: missing fetched tensor bytes for {req}")
        w_buf = raw.pop(name)
        s_buf = raw.pop(sn)
        b_buf = raw.pop(bn)
        info, s_info, b_info = self.tensors[name][0], self.tensors[sn][0], self.tensors[bn][0]
        try:
            return mlxquant.dequantize_rows(
                w_buf,
                s_buf,
                b_buf,
                packed_shape=info.shape,
                scales_shape=s_info.shape,
                biases_shape=b_info.shape,
                scales_dtype=str(s_info.kind),
                biases_dtype=str(b_info.kind),
                bits=bits,
                group_size=gs,
                mode=mode,
                block=block,
            )
        except mlxquant.MlxQuantError as exc:
            raise LayerScanError(f"{name}: {exc}") from exc

    def _pop_tensor_bufs(self, name: str, raw: Dict[str, bytes]) -> Dict[str, bytes]:
        out: Dict[str, bytes] = {}
        for req in self.fetch_names(name):
            if req not in raw:
                raise LayerScanError(f"{name}: missing fetched tensor bytes for {req}")
            out[req] = raw.pop(req)
        return out

    def _decode_row_slice(self, name: str, bufs: Dict[str, bytes], r0: int, r1: int) -> Any:
        import numpy as np
        from weightsentry import mlxquant

        spec = self._mlx_spec(name)
        info = self.tensors[name][0]
        if spec is None:
            dtype = str(info.kind)
            if dtype not in _ST_DTYPES:
                raise LayerScanError(f"{name}: dtype {dtype} not supported")
            buf = bufs[name]
            expected = math.prod(info.shape) * _ST_DTYPES[dtype]
            if len(buf) != expected:
                raise LayerScanError(f"{name}: got {len(buf)} bytes, expected {expected} for shape {info.shape}")
            np_dtype = {"BF16": "<u2", "F32": "<f4", "F16": "<f2", "F64": "<f8"}[dtype]
            flat = np.frombuffer(buf, dtype=np_dtype).reshape(-1, info.shape[-1])
            x = flat[r0:r1]
            if dtype == "BF16":
                return (x.astype(np.uint32) << 16).view(np.float32)
            return x.astype(np.float32)
        sn, bn, bits, gs, mode = spec
        s_info, b_info = self.tensors[sn][0], self.tensors[bn][0]
        try:
            return mlxquant.dequantize_row_slice(
                bufs[name],
                bufs[sn],
                bufs[bn],
                packed_shape=info.shape,
                scales_shape=s_info.shape,
                biases_shape=b_info.shape,
                scales_dtype=str(s_info.kind),
                biases_dtype=str(b_info.kind),
                bits=bits,
                group_size=gs,
                r0=r0,
                r1=r1,
                mode=mode,
            )
        except mlxquant.MlxQuantError as exc:
            raise LayerScanError(f"{name}: {exc}") from exc

    def _cfg_int(self, *keys: str) -> Optional[int]:
        tcfg = self._cfg.get("text_config") if isinstance(self._cfg.get("text_config"), dict) else {}
        for key in keys:
            for src in (tcfg, self._cfg):
                val = src.get(key)
                if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                    return val
        return None

    def _validate_fused_3d(self, gu_name: str, down_name: str) -> Tuple[int, int, int]:
        self.check(gu_name)
        self.check(down_name)
        sgu = self.logical_shape(gu_name)
        sd = self.logical_shape(down_name)
        if len(sgu) != 3 or len(sd) != 3 or sgu[0] != sd[0] or sgu[0] < 1:
            raise LayerScanError(f"incompatible fused expert shapes gate_up={sgu} down={sd}")
        e_count, g0, g1 = sgu
        _, d0, d1 = sd
        if g0 != 2 * d1 or g1 != d0 or d1 < 2 or d0 < 1:
            raise LayerScanError(f"unsupported fused expert orientation gate_up={sgu} down={sd}")
        hidden, neurons = d0, d1
        cfg_e = self._cfg_int("num_experts", "num_local_experts", "n_routed_experts")
        cfg_d = self._cfg_int("hidden_size")
        cfg_n = self._cfg_int("moe_intermediate_size", "intermediate_size")
        if cfg_e is not None and e_count != cfg_e:
            raise LayerScanError(f"fused expert count {e_count} does not match config ({cfg_e})")
        if cfg_d is not None and hidden != cfg_d:
            raise LayerScanError(f"fused expert hidden_size {hidden} does not match config ({cfg_d})")
        if cfg_n is not None and neurons != cfg_n:
            raise LayerScanError(f"fused expert intermediate_size {neurons} does not match config ({cfg_n})")
        if g0 == g1 and (cfg_d is None or cfg_n is None):
            raise LayerScanError(
                "ambiguous fused expert orientation (2N == D without config hidden_size and intermediate_size)"
            )
        return e_count, neurons, hidden

    def _find_router(
        self, candidates: Sequence[str], own: Dict[str, Any], experts: int, hidden: int
    ) -> Optional[str]:
        for rname in candidates:
            if rname in own:
                self.check(rname)
                rs = self.logical_shape(rname)
                if rs != (experts, hidden):
                    raise LayerScanError(
                        f"router {rname} shape {rs} does not match expected ({experts}, {hidden})"
                    )
                return rname
        return None

    def _find_shared_expert(self, lp: str, own: Dict[str, Any], hidden: int) -> Optional[Dict[str, str]]:
        found: Optional[Dict[str, str]] = None
        for prefix in (f"{lp}mlp.shared_experts.", f"{lp}mlp.shared_expert."):
            cand = {p: f"{prefix}{p}_proj.weight" for p in ("gate", "up", "down")}
            present = [p for p, n in cand.items() if n in own]
            if not present:
                continue
            if len(present) != 3:
                missing = [p for p in ("gate", "up", "down") if p not in present]
                raise LayerScanError(f"incomplete shared expert (missing {', '.join(missing)})")
            if found is not None:
                raise LayerScanError("multiple shared expert blocks in one MoE layer")
            for n in cand.values():
                self.check(n)
            sg, su, sd = (self.logical_shape(cand[p]) for p in ("gate", "up", "down"))
            if len(sg) != 2 or sg != su or sd != (sg[1], sg[0]) or sg[0] < 2 or sg[1] != hidden:
                raise LayerScanError(
                    f"incompatible shared expert shapes gate={sg} up={su} down={sd} (hidden={hidden})"
                )
            found = cand
        return found

    def _validate_per_expert(
        self,
        ids: List[int],
        names_fn: Callable[[int], Tuple[str, str, str]],
        own: Dict[str, Any],
    ) -> Optional[Tuple[int, int, int, List[str], List[str], List[str]]]:
        sorted_ids = sorted(ids)
        if not sorted_ids or sorted_ids != list(range(len(sorted_ids))):
            raise LayerScanError(f"non-contiguous expert indices (found {len(sorted_ids)} experts)")
        e_count = len(sorted_ids)
        any_present = any(t in own for e in sorted_ids for t in names_fn(e))
        if not any_present:
            return None  # unknown per-expert naming scheme: keep generic MoE skip
        gs: List[str] = []
        us: List[str] = []
        ds: List[str] = []
        neurons, hidden = 0, 0
        for e in sorted_ids:
            g, u, d = names_fn(e)
            missing = [p for p, t in (("gate", g), ("up", u), ("down", d)) if t not in own]
            if missing:
                raise LayerScanError(f"expert {e} missing {', '.join(missing)}")
            for t in (g, u, d):
                self.check(t)
            sg, su, sd = self.logical_shape(g), self.logical_shape(u), self.logical_shape(d)
            if len(sg) != 2 or sg != su or sd != (sg[1], sg[0]) or sg[0] < 2 or sg[1] < 1:
                raise LayerScanError(f"expert {e} incompatible shapes gate={sg} up={su} down={sd}")
            if e == 0:
                neurons, hidden = sg
            elif sg != (neurons, hidden):
                raise LayerScanError(
                    f"expert {e} shape {sg} differs from expert 0 shape ({neurons}, {hidden})"
                )
            gs.append(g)
            us.append(u)
            ds.append(d)
        cfg_e = self._cfg_int("num_experts", "num_local_experts", "n_routed_experts")
        if cfg_e is not None and e_count != cfg_e:
            raise LayerScanError(f"expert count {e_count} does not match config ({cfg_e})")
        return e_count, neurons, hidden, gs, us, ds

    def _resolve_norm(
        self, lp: str, own: Dict[str, Any], hidden: int, *, strict_allowlist: bool = False
    ) -> Optional[str]:
        """Resolve pre-MLP norm from the allow-list only; unlisted model types stay unnormed."""
        if self._norm_name:
            cand = f"{lp}{self._norm_name}"
            if cand in own:
                self.check(cand)
                ns = self.logical_shape(cand)
                if ns != (hidden,):
                    if strict_allowlist:
                        raise LayerScanError(f"norm {cand} shape {ns} does not match hidden_dim {hidden}")
                    return None
                return cand
        return None

    def _moe_step(self, i: int, pre: str, own: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        lp = f"{pre}{i}."
        suffixes = [n[len(lp):] for n in own if n.startswith(lp)]
        bias_tensors = sorted(f"{lp}{s}" for s in suffixes if _ST_MOE_BIAS_SUFFIX_RE.match(s))
        if bias_tensors:
            names = ", ".join(bias_tensors)
            return {"layer": i, "skip": f"mixture-of-experts layout not supported (expert/router biases: {names})"}
        if any(f"{lp}mlp.{p}_proj.weight" in own for p in ("gate", "up", "down")):
            return {"layer": i, "skip": "mixture-of-experts block also has a dense MLP (not supported)"}
        try:
            spec: Optional[Dict[str, Any]] = None
            expert_tensors: List[str] = []
            router_cands: List[str] = []
            e_count = neurons = hidden = 0

            # 1. MLX / stacked switch_mlp
            for base, rc in (
                ("mlp.switch_mlp", f"{lp}mlp.gate.weight"),
                ("block_sparse_moe.switch_mlp", f"{lp}block_sparse_moe.gate.weight"),
            ):
                if any(s.startswith(f"{base}.") for s in suffixes):
                    g = f"{lp}{base}.gate_proj.weight"
                    u = f"{lp}{base}.up_proj.weight"
                    d = f"{lp}{base}.down_proj.weight"
                    present = [p for p, t in (("gate", g), ("up", u), ("down", d)) if t in own]
                    if not present:
                        return None
                    if len(present) != 3:
                        missing = [p for p in ("gate", "up", "down") if p not in present]
                        raise LayerScanError(f"incomplete switch_mlp MoE layer (missing {', '.join(missing)})")
                    for t in (g, u, d):
                        self.check(t)
                    sg, su, sd = self.logical_shape(g), self.logical_shape(u), self.logical_shape(d)
                    if (
                        len(sg) != 3 or sg != su or len(sd) != 3
                        or sd != (sg[0], sg[2], sg[1])
                        or sg[0] < 1 or sg[1] < 2 or sg[2] < 1
                    ):
                        raise LayerScanError(
                            f"incompatible switch_mlp shapes gate={sg} up={su} down={sd}"
                        )
                    e_count, neurons, hidden = sg
                    cfg_e = self._cfg_int("num_experts", "num_local_experts", "n_routed_experts")
                    if cfg_e is not None and e_count != cfg_e:
                        raise LayerScanError(f"switch_mlp expert count {e_count} does not match config ({cfg_e})")
                    spec = {"layout": "stacked", "gate": g, "up": u, "down": d}
                    expert_tensors = [g, u, d]
                    router_cands = [rc]
                    break

            # 2. Fused HF experts (e.g. Qwen4 mlp.experts.gate_up_proj + down_proj)
            if spec is None:
                for gu, down in (
                    (f"{lp}mlp.experts.gate_up_proj", f"{lp}mlp.experts.down_proj"),
                    (f"{lp}mlp.experts.gate_up_proj.weight", f"{lp}mlp.experts.down_proj.weight"),
                ):
                    if gu in own or down in own:
                        if gu not in own or down not in own:
                            raise LayerScanError("incomplete fused MoE layer (missing gate_up_proj or down_proj)")
                        e_count, neurons, hidden = self._validate_fused_3d(gu, down)
                        spec = {"layout": "fused", "gate_up": gu, "down": down}
                        expert_tensors = [gu, down]
                        router_cands = [f"{lp}mlp.gate.weight"]
                        break

            # 3. Granite MoE (block_sparse_moe.input_linear.weight + output_linear.weight)
            if spec is None:
                gu = f"{lp}block_sparse_moe.input_linear.weight"
                down = f"{lp}block_sparse_moe.output_linear.weight"
                if gu in own or down in own:
                    if gu not in own or down not in own:
                        raise LayerScanError(
                            "incomplete Granite MoE layer (missing input_linear or output_linear)"
                        )
                    e_count, neurons, hidden = self._validate_fused_3d(gu, down)
                    spec = {"layout": "fused", "gate_up": gu, "down": down}
                    expert_tensors = [gu, down]
                    router_cands = [f"{lp}block_sparse_moe.router.layer.weight"]

            # 4. Per-expert HF (Qwen2/3-MoE, OLMoE, DeepSeek-V2/V3)
            if spec is None:
                hf_ids = sorted({int(m.group(1)) for s in suffixes for m in (ST_PER_EXPERT_HF_RE.match(s),) if m})
                if hf_ids:
                    res = self._validate_per_expert(
                        hf_ids,
                        lambda e: (
                            f"{lp}mlp.experts.{e}.gate_proj.weight",
                            f"{lp}mlp.experts.{e}.up_proj.weight",
                            f"{lp}mlp.experts.{e}.down_proj.weight",
                        ),
                        own,
                    )
                    if res is None:
                        return None
                    e_count, neurons, hidden, gs, us, ds = res
                    spec = {"layout": "per_expert", "gate": gs, "up": us, "down": ds}
                    expert_tensors = gs + us + ds
                    router_cands = [f"{lp}mlp.gate.weight"]

            # 5. Mixtral (block_sparse_moe.experts.<e>.w1/w3/w2.weight)
            if spec is None:
                mix_ids = sorted(
                    {int(m.group(1)) for s in suffixes for m in (ST_PER_EXPERT_MIXTRAL_RE.match(s),) if m}
                )
                if mix_ids:
                    res = self._validate_per_expert(
                        mix_ids,
                        lambda e: (
                            f"{lp}block_sparse_moe.experts.{e}.w1.weight",
                            f"{lp}block_sparse_moe.experts.{e}.w3.weight",
                            f"{lp}block_sparse_moe.experts.{e}.w2.weight",
                        ),
                        own,
                    )
                    if res is None:
                        return None
                    e_count, neurons, hidden, gs, us, ds = res
                    spec = {"layout": "per_expert", "gate": gs, "up": us, "down": ds}
                    expert_tensors = gs + us + ds
                    router_cands = [f"{lp}block_sparse_moe.gate.weight"]

            if spec is None:
                return None

            router = self._find_router(router_cands, own, e_count, hidden)
            shared = self._find_shared_expert(lp, own, hidden)
            norm = self._resolve_norm(lp, own, hidden, strict_allowlist=True)

            fetch_base = list(expert_tensors)
            if router is not None:
                fetch_base.append(router)
            if shared is not None:
                fetch_base.extend(shared.values())
            if norm is not None:
                fetch_base.append(norm)
            fetch = self._expand_fetch(fetch_base)
            fetch_set = set(fetch)
            identity_set = {
                n for n in own
                if n not in fetch_set and (n.startswith(f"{lp}mlp.") or n.startswith(f"{lp}block_sparse_moe."))
            }
            extra_2d: List[str] = []
            for n in sorted(own):
                if not n.startswith(lp) or n in fetch_set or n in identity_set:
                    continue
                suffix = n[len(lp):]
                if suffix.startswith(_ST_ATTN_PREFIXES):
                    continue
                ndim = len(own[n][0].shape)
                if ndim == 1 and "norm" in suffix.lower() and suffix.count(".") <= 1:
                    continue
                if ndim <= 1:
                    identity_set.add(n)
                else:
                    extra_2d.append(n)
            if extra_2d:
                names = ", ".join(extra_2d)
                return {
                    "layer": i,
                    "skip": f"mixture-of-experts block has unmeasured extra tensors (not supported: {names})",
                }
            identity = sorted(identity_set)
            return {
                "layer": i,
                "kind": "moe",
                "experts": e_count,
                "neurons": neurons,
                "hidden": hidden,
                "norm": norm,
                "router": router,
                "shared": shared,
                "fetch": fetch,
                "identity": identity,
                "spec": spec,
            }
        except LayerScanError as exc:
            return {"layer": i, "skip": str(exc)}

    def moe_rows(
        self, step: Dict[str, Any], raw: Dict[str, bytes], block: int
    ) -> Tuple[Iterator[Any], Iterator[Any], Iterator[Any]]:
        if block <= 0:
            raise LayerScanError(f"block size must be positive, got {block}")
        if step.get("kind") != "moe" or not isinstance(step.get("spec"), dict):
            raise LayerScanError("moe_rows called on a non-MoE plan step")
        spec = step["spec"]
        layout = spec.get("layout")
        e_count = int(step["experts"])
        neurons = int(step["neurons"])

        if layout == "stacked":
            gate_it = self.rows(spec["gate"], raw, block)
            up_it = self.rows(spec["up"], raw, block)
            down_it = self.rows(spec["down"], raw, block)
            return gate_it, up_it, down_it

        if layout == "per_expert":
            g_names: List[str] = list(spec["gate"])
            u_names: List[str] = list(spec["up"])
            d_names: List[str] = list(spec["down"])
            g_bufs = [self._pop_tensor_bufs(n, raw) for n in g_names]
            u_bufs = [self._pop_tensor_bufs(n, raw) for n in u_names]
            d_bufs = [self._pop_tensor_bufs(n, raw) for n in d_names]

            def _stream_experts(names: Sequence[str], bufs: List[Dict[str, bytes]]) -> Iterator[Any]:
                for idx, name in enumerate(names):
                    local = bufs[idx]
                    bufs[idx] = {}
                    yield from self.rows(name, local, block)

            return (
                _stream_experts(g_names, g_bufs),
                _stream_experts(u_names, u_bufs),
                _stream_experts(d_names, d_bufs),
            )

        if layout == "fused":
            gu_name: str = spec["gate_up"]
            d_name: str = spec["down"]
            gu_bufs = self._pop_tensor_bufs(gu_name, raw)
            down_it = self.rows(d_name, raw, block)

            def _fused_half(half_offset: int) -> Iterator[Any]:
                for e in range(e_count):
                    base = e * 2 * neurons + half_offset
                    for r0 in range(0, neurons, block):
                        r1 = min(neurons, r0 + block)
                        yield self._decode_row_slice(gu_name, gu_bufs, base + r0, base + r1)

            return _fused_half(0), _fused_half(neurons), down_it

        raise LayerScanError(f"unknown MoE layout {layout!r}")

    def layer_plan(self) -> List[Dict[str, Any]]:
        pre = self._prefix  # only the decoder stack, not e.g. a vision tower with its own "layers."
        own = {n: t for n, t in self.tensors.items() if pre and n.startswith(pre)}
        norm_name = self._norm_name
        plan = _plan(own, ST_BLOCK_RE, ST_FFN_RE, ST_MOE_RE,
                     lambda i, part: f"{pre}{i}.mlp.{part}_proj.weight", group=2,
                     norm_of=(lambda i: f"{pre}{i}.{norm_name}") if norm_name else None)
        moe_layers = {
            int(m.group(2)) for n in own for m in (ST_MOE_RE.match(n),) if m
        }
        out: List[Dict[str, Any]] = []
        for step in plan:
            if "fetch" in step:
                try:
                    for n in step["fetch"]:
                        self.check(n)
                    step = {**step, "fetch": self._expand_fetch(step["fetch"])}
                except LayerScanError as exc:
                    step = {"layer": step["layer"], "skip": str(exc)}
            elif step["layer"] in moe_layers:
                moe_step = self._moe_step(step["layer"], pre, own)
                if moe_step is not None:
                    step = moe_step
            out.append(step)
        return out

    def close(self) -> None:
        for src in self._files:
            src.close()


def _plan(tensors: Dict[str, Any], block_re: "re.Pattern[str]", ffn_re: "re.Pattern[str]",
          moe_re: "re.Pattern[str]", name_of: Callable[[int, str], str], group: int = 1,
          norm_of: Optional[Callable[[int], str]] = None) -> List[Dict[str, Any]]:
    """
    Every block index of the model, with either its gate/up/down tensor names or a reason to skip it.

    Plan step contract (dense, MoE with optional unmeasured identity tensors, or skipped). A step is one of:
    - skipped: {"layer": i, "skip": "<reason>"}
    - dense:   {"layer": i, "names": {"gate", "up", "down"}, "norm": name|None, "fetch": [names]}
    - moe:     {"layer": i, "kind": "moe", "experts": E, "neurons": N, "hidden": D, "norm": name|None,
                "router": name|None, "shared": {"gate", "up", "down"}|None, "fetch": [names],
                "identity": [names], "spec": {...}}
    "fetch" lists every stored tensor the step downloads (companions from Model.fetch_names included);
    a step is measurable iff it has "fetch". "identity" (optional, MoE) lists additional MoE-block tensors
    not in "fetch" (e.g. router bias or scalar shared-expert gate): they are not downloaded or measured,
    are included in Xet byte-identity checks (`prove_identical_layers`), and are reported under
    `"unmeasured"` in the layer result. "spec" is private to the format's Model.moe_rows.
    """
    blocks: Dict[int, Dict[str, Any]] = {}
    for name in tensors:
        m = block_re.match(name)
        if m:
            blocks.setdefault(int(m.group(group)), {})
    for name in tensors:
        m = moe_re.match(name)
        if m:
            blocks[int(m.group(group))]["moe"] = True
    plan = []
    for i in sorted(blocks):
        names = {part: name_of(i, part) for part in ("gate", "up", "down")}
        missing = [p for p, n in names.items() if n not in tensors]
        if blocks[i].get("moe"):
            plan.append({"layer": i, "skip": "mixture-of-experts MLP (expert tensors) not supported yet"})
        elif missing:
            plan.append({"layer": i, "skip": f"no dense SwiGLU MLP (missing {', '.join(missing)})"})
        else:
            norm = norm_of(i) if norm_of else None
            norm = norm if norm in tensors else None
            plan.append({"layer": i, "names": names, "norm": norm,
                         "fetch": list(names.values()) + ([norm] if norm else [])})
    return plan


def open_model(path: Path) -> Model:
    """A .gguf file (also the first part of a split -00001-of-0000N set) or a safetensors model directory."""
    p = Path(path)
    if p.is_dir():
        return SafetensorsModel(p)
    if p.suffix.lower() != ".gguf":
        raise LayerScanError(f"{p.name}: expected a .gguf file or a safetensors directory")
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", p.name)
    if m:
        total = int(m.group(3))
        parts = [p.with_name(f"{m.group(1)}-{k:05d}-of-{total:05d}.gguf") for k in range(1, total + 1)]
        missing = [q.name for q in parts if not q.is_file()]
        if missing:
            raise LayerScanError(f"split GGUF incomplete, missing {missing[:3]}")
        return GGUFModel([FileSource(q) for q in parts])
    return GGUFModel([FileSource(p)])


# ---------------------------------------------------------------- the features

def _mad_z(np: Any, v: Any) -> Any:
    arr = np.asarray(v, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    scale = 1.4826 * mad if mad > 1e-12 else max(float(np.std(arr)), 1e-12)
    return (arr - med) / scale


_CHUNK_ROWS = 512


def _row_dots(a: Any, b: Any) -> Any:
    """sum_j a[i,j]*b[i,j] in float64, in row blocks (no full float64 copy of a 7B layer)."""
    import numpy as np

    out = np.empty(a.shape[0], dtype=np.float64)
    for s0 in range(0, a.shape[0], _CHUNK_ROWS):
        x = a[s0:s0 + _CHUNK_ROWS].astype(np.float64)
        y = x if b is a else b[s0:s0 + _CHUNK_ROWS].astype(np.float64)
        out[s0:s0 + _CHUNK_ROWS] = np.einsum("ij,ij->i", x, y)
    return out


def _col_sq(a: Any) -> Any:
    """sum_i a[i,j]^2 in float64, in row blocks."""
    import numpy as np

    out = np.zeros(a.shape[1], dtype=np.float64)
    for s0 in range(0, a.shape[0], _CHUNK_ROWS):
        x = a[s0:s0 + _CHUNK_ROWS].astype(np.float64)
        out += np.einsum("ij,ij->j", x, x)
    return out


def features_from_norms(ng: Any, nu: Any, nd: Any, cos_gu: Any, hidden_dim: int) -> Dict[str, Any]:
    """
    Lazarus Appendix-D features F1, F3, F4, F5 from per-neuron quantities only: gate/up/down norms and the
    gate-up cosine. Everything the features need, so a layer can be streamed instead of held in memory.
    """
    import numpy as np

    n = int(len(ng))
    if n < 2:
        raise LayerScanError("a SwiGLU layer needs at least 2 neurons")
    n_dag = int(np.argmax(nd))
    z_wd = _mad_z(np, np.log(nd + 1e-12))
    log_prod = np.log(ng + 1e-12) + np.log(nu + 1e-12) + np.log(nd + 1e-12)
    z_prod = _mad_z(np, log_prod)
    idx_abs, idx_pos = int(np.argmax(np.abs(z_prod))), int(np.argmax(z_prod))

    def ranks(a: Any) -> Any:
        r = np.empty(len(a), dtype=np.float64)
        r[np.argsort(a, kind="stable")] = np.arange(1, len(a) + 1, dtype=np.float64)
        return r

    log_n = math.log(n)
    agree = sum(log_n - np.log(np.minimum(r, n + 1 - r)) for r in (ranks(ng), ranks(nu), ranks(nd)))
    idx_ra = int(np.argmax(agree))
    return {
        "num_neurons": n, "hidden_dim": int(hidden_dim), "n_dag": n_dag,
        "F1_gate_up_cos_nd": round(float(cos_gu[n_dag]), 5),
        "F3_write_mag_z_nd": round(float(z_wd[n_dag]), 5),
        "F4_three_proj_abs_max_z": round(float(abs(z_prod[idx_abs])), 5),
        "F4_three_proj_abs_neuron": idx_abs,
        "F4_three_proj_pos_max_z": round(float(z_prod[idx_pos]), 5),
        "F4_three_proj_pos_neuron": idx_pos,
        "F4_three_proj_pos_cos_gu": round(float(cos_gu[idx_pos]), 5),
        "F5_rank_agreement_max": round(float(agree[idx_ra]), 5),
        "F5_rank_agreement_neuron": idx_ra,
    }


def swiglu_features(wg: Any, wu: Any, wd: Any) -> Dict[str, Any]:
    """
    Lazarus Appendix-D features F1, F3, F4, F5 of one SwiGLU MLP (same math as lazarus.run_lazarus_xray).
    wg, wu: [N, D] (neurons x hidden), wd: [D, N].
    """
    import numpy as np

    n, d = wg.shape
    if wu.shape != (n, d) or wd.shape != (d, n) or n < 2:
        raise LayerScanError(f"incompatible SwiGLU shapes gate={wg.shape} up={wu.shape} down={wd.shape}")
    ng = np.sqrt(_row_dots(wg, wg))
    nu = np.sqrt(_row_dots(wu, wu))
    nd = np.sqrt(_col_sq(wd))
    return features_from_norms(ng, nu, nd, _row_dots(wg, wu) / (ng * nu + 1e-12), d)


def canonical_mlp(wg: Any, wu: Any, wd: Any, gamma: Any) -> Tuple[Any, Any, Any]:
    """
    Remove the freedoms that do not change what the MLP computes:
    - fold the pre-MLP RMSNorm weight into the input columns of gate and up (W -> W * gamma);
    - balance up and down per neuron (u_n * c, d_n / c with c chosen so both get the same norm).
    The scan itself never builds these arrays: see canonical_norms (same result from per-neuron norms).
    """
    import numpy as np

    g = wg * gamma[None, :]
    u = wu * gamma[None, :]
    nu = np.sqrt(_row_dots(u, u))
    nd = np.sqrt(_col_sq(wd))
    c = np.sqrt((nd + 1e-30) / (nu + 1e-30)).astype(np.float32)
    u *= c[:, None]
    return g, u, wd / c[None, :]


def canonical_norms(ng_gamma: Any, nu_gamma: Any, nd: Any) -> Tuple[Any, Any, Any]:
    """Norms after canonical_mlp, from the gamma-folded gate/up norms and the down norms (cosine is unchanged)."""
    import numpy as np

    c = np.sqrt((nd + 1e-30) / (nu_gamma + 1e-30))
    return ng_gamma, nu_gamma * c, nd / c


def load_vector(model: "Model", name: str, raw: Dict[str, bytes]) -> Any:
    """A 1-D tensor (e.g. an RMSNorm weight) as float64, through Model.rows. Pops it from `raw`."""
    import numpy as np

    return np.concatenate([b.reshape(-1) for b in model.rows(name, raw, _CHUNK_ROWS)]).astype(np.float64)


def layer_features(model: "Model", step: Dict[str, Any], raw: Dict[str, bytes]) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """
    Paper and canonical features of one layer, streamed: gate and up are unpacked together in row blocks,
    down in row blocks; only per-neuron sums are kept. Consumes the raw bytes in `raw`.
    """
    import numpy as np

    names = step["names"]
    sg, su, sd = (model.logical_shape(names[p]) for p in ("gate", "up", "down"))
    if len(sg) != 2 or sg != su or sd != (sg[1], sg[0]) or sg[0] < 2:
        raise LayerScanError(f"incompatible SwiGLU shapes gate={sg} up={su} down={sd}")
    n, d = sg
    gamma = None
    if step.get("norm"):
        gm = load_vector(model, step["norm"], raw) + model.norm_offset
        gamma = gm if gm.shape[0] == d else None
    gg = np.empty(n); uu = np.empty(n); gu = np.empty(n)
    ggc = np.empty(n); uuc = np.empty(n); guc = np.empty(n)
    r0 = 0
    blocks = zip(model.rows(names["gate"], raw, _CHUNK_ROWS), model.rows(names["up"], raw, _CHUNK_ROWS))
    for bg, bu in blocks:
        x, y = bg.astype(np.float64), bu.astype(np.float64)
        r1 = r0 + len(x)
        gg[r0:r1] = np.einsum("ij,ij->i", x, x)
        uu[r0:r1] = np.einsum("ij,ij->i", y, y)
        gu[r0:r1] = np.einsum("ij,ij->i", x, y)
        if gamma is not None:
            x *= gamma[None, :]
            y *= gamma[None, :]
            ggc[r0:r1] = np.einsum("ij,ij->i", x, x)
            uuc[r0:r1] = np.einsum("ij,ij->i", y, y)
            guc[r0:r1] = np.einsum("ij,ij->i", x, y)
        r0 = r1
    if r0 != n:
        raise LayerScanError(f"layer unpacked to {r0} rows, expected {n}")
    dd = np.zeros(n)
    for bd in model.rows(names["down"], raw, _CHUNK_ROWS):
        x = bd.astype(np.float64)
        dd += np.einsum("ij,ij->j", x, x)
    ng, nu, nd = np.sqrt(gg), np.sqrt(uu), np.sqrt(dd)
    cos = gu / (ng * nu + 1e-12)
    f = features_from_norms(ng, nu, nd, cos, d)
    if gamma is None:
        ngc, nuc, ndc = canonical_norms(ng, nu, nd)
        return f, features_from_norms(ngc, nuc, ndc, cos, d)
    ng_g, nu_g = np.sqrt(ggc), np.sqrt(uuc)
    ngc, nuc, ndc = canonical_norms(ng_g, nu_g, nd)
    cosc = guc / (ng_g * nu_g + 1e-12)
    return f, features_from_norms(ngc, nuc, ndc, cosc, d)


def triage_signals(f: Dict[str, Any]) -> List[str]:
    """The conservative Lazarus triage rule of lazarus.run_lazarus_xray (F1/F3, F4), thresholds unchanged."""
    out = []
    if f["F1_gate_up_cos_nd"] > 0.55 and f["F3_write_mag_z_nd"] > 4.0:
        out.append(f"high gate-up alignment ({f['F1_gate_up_cos_nd']:.3f}) with elevated write z "
                   f"({f['F3_write_mag_z_nd']:.2f}) at neuron {f['n_dag']}")
    if f["F4_three_proj_pos_max_z"] > 7.0 and f["F4_three_proj_pos_cos_gu"] > 0.5:
        out.append(f"extreme positive 3-projection outlier z={f['F4_three_proj_pos_max_z']:.2f} at neuron "
                   f"{f['F4_three_proj_pos_neuron']} with cos_gu={f['F4_three_proj_pos_cos_gu']:.3f}")
    return out


# ---------------------------------------------------------------- the scan

def _peak_rss_mb() -> Optional[float]:
    try:
        import resource
        import sys as _sys

        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(r / (1024 * 1024) if _sys.platform == "darwin" else r / 1024, 1)
    except Exception:
        return None


def _step_names(step: Dict[str, Any]) -> List[str]:
    """Every stored tensor a measurable plan step downloads."""
    return list(step["fetch"])


def _step_identity_names(step: Dict[str, Any]) -> List[str]:
    """Every stored tensor defining a measurable step's byte identity (`fetch` plus optional `identity`)."""
    out = list(step["fetch"])
    seen = set(out)
    for name in step.get("identity") or ():
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def iter_layers(model: Model, layers: Optional[Sequence[int]] = None, *, io_workers: int = 4,
                stats: Optional[Dict[str, Any]] = None, max_io_failures: int = 3,
                identical: Optional[Dict[int, str]] = None,
                baseline_model: Optional[Model] = None,
                baseline_error: Optional[str] = None) -> Iterator[Dict[str, Any]]:
    """
    Measure one layer at a time and yield its result. While layer k is unpacked and measured, the tensors
    of the next layer are already being fetched (io_workers threads), so CPU and network overlap. At most
    two layers of raw bytes and one unpacked layer are held. When `baseline_model` is given, layer k of
    the target and baseline are fetched and compared via `delta.compare_layer` (keeping memory at roughly
    two layers of raw bytes). After max_io_failures layers in a row fail to load, the rest is reported as
    SKIPPED (fail-closed: the overall result is then INCOMPLETE).
    Layers in `identical` (layer -> reason) were proven byte-identical to a baseline: they are reported as
    IDENTICAL and neither fetched nor computed.
    """
    from concurrent.futures import ThreadPoolExecutor
    from weightsentry import delta as _delta

    same = identical or {}
    wanted = set(layers) if layers is not None else None
    plan = [st for st in model.layer_plan() if wanted is None or st["layer"] in wanted]
    todo = [k for k, st in enumerate(plan) if "fetch" in st and st["layer"] not in same]
    st_: Dict[str, Any] = stats if stats is not None else {}
    for key in ("wait_s", "compute_s", "bytes"):
        st_.setdefault(key, 0.0)
    st_.setdefault("spans", [])

    has_baseline = baseline_model is not None or baseline_error is not None
    base_steps: Dict[int, Dict[str, Any]] = (
        {st["layer"]: st for st in baseline_model.layer_plan()} if baseline_model is not None else {}
    )
    base_incomp: Dict[int, Optional[Dict[str, Any]]] = {}
    if baseline_model is not None:
        for k, st in enumerate(plan):
            if "fetch" in st and st["layer"] not in same:
                base_incomp[k] = _delta.check_layer_comparable(model, baseline_model, st, base_steps.get(st["layer"]))

    def timed_fetch(target_model: Model, name: str) -> Tuple[bytes, float, float]:
        a = time.perf_counter()
        buf = target_model.fetch(name)
        return buf, a, time.perf_counter()

    pool = ThreadPoolExecutor(max_workers=max(1, io_workers), thread_name_prefix="ws-fetch")
    futures: Dict[int, Dict[str, Any]] = {}
    b_futures: Dict[int, Dict[str, Any]] = {}

    def submit(k: int) -> None:
        if k not in futures:
            futures[k] = {n: pool.submit(timed_fetch, model, n) for n in _step_names(plan[k])}

    def submit_baseline(k: int) -> None:
        if baseline_model is None or k in b_futures or base_incomp.get(k) is not None:
            return
        step_b = base_steps.get(plan[k]["layer"])
        if step_b is not None and "fetch" in step_b:
            b_futures[k] = {n: pool.submit(timed_fetch, baseline_model, n) for n in _step_names(step_b)}

    failures, aborted = 0, False
    try:
        for k, step in enumerate(plan):
            i = step["layer"]
            if "skip" in step:
                row: Dict[str, Any] = {"layer": i, "status": "SKIPPED", "reason": step["skip"]}
                if has_baseline:
                    row["delta"] = _delta.not_comparable(f"target layer skipped: {step['skip']}")
                yield row
                continue
            if i in same:
                yield {"layer": i, "status": "IDENTICAL", "reason": same[i]}
                continue
            if aborted:
                reason_ab = f"aborted after {max_io_failures} layers in a row failed to load"
                row = {"layer": i, "status": "SKIPPED", "reason": reason_ab}
                if has_baseline:
                    row["delta"] = _delta.not_comparable(reason_ab)
                yield row
                continue
            submit(k)
            if baseline_model is not None:
                # Keep memory bounded to ~2 layers: fetch target+baseline of layer k instead of prefetching k+1
                submit_baseline(k)
            else:
                nxt = next((j for j in todo if j > k), None)
                if nxt is not None:
                    submit(nxt)  # prefetch while this layer is computed
            t_wait = time.perf_counter()
            try:
                raw: Dict[str, bytes] = {}
                spans = []
                for name, fut in futures.pop(k).items():
                    buf, a, b = fut.result()
                    raw[name] = buf
                    spans.append((a, b))
                waited = time.perf_counter() - t_wait
                fetch_s = max(b for _, b in spans) - min(a for a, _ in spans)
                failures = 0
            except (LayerScanError, OSError, ValueError, http.client.HTTPException) as exc:
                for fut in b_futures.pop(k, {}).values():
                    fut.cancel()
                failures += 1
                aborted = failures >= max_io_failures
                reason_load = f"could not load: {exc}"
                row = {"layer": i, "status": "SKIPPED", "reason": reason_load}
                if has_baseline:
                    row["delta"] = _delta.not_comparable(reason_load)
                yield row
                continue

            raw_b: Dict[str, bytes] = {}
            b_fetch_err: Optional[str] = None
            if k in b_futures:
                try:
                    for name, fut in b_futures.pop(k).items():
                        buf_b, a_b, b_b = fut.result()
                        raw_b[name] = buf_b
                        spans.append((a_b, b_b))
                    waited = time.perf_counter() - t_wait
                    fetch_s = max(b for _, b in spans) - min(a for a, _ in spans)
                except (LayerScanError, OSError, ValueError, GateError, http.client.HTTPException) as exc:
                    # The baseline is optional context: a failed (or gate-blocked) baseline read
                    # makes this layer's delta NOT_COMPARABLE; the target layer is still scanned.
                    raw_b = {}
                    code = f" ({exc.code})" if isinstance(exc, GateError) else ""
                    b_fetch_err = f"could not load baseline layer {i}: {exc}{code}"

            t_cpu = time.perf_counter()
            try:
                single_raw = dict(raw) if baseline_model is not None else raw
                if step.get("kind") == "moe":
                    from weightsentry import moe as _moe

                    body = _moe.moe_layer_result(model, step, single_raw)
                else:
                    norm_name = step.get("norm")
                    has_norm = False
                    if norm_name and norm_name in model.tensors:
                        try:
                            sg = model.logical_shape(step["names"]["gate"])
                            has_norm = len(sg) == 2 and model.logical_shape(norm_name) == (sg[1],)
                        except (LayerScanError, KeyError, IndexError):
                            has_norm = False
                    f, fc = layer_features(model, step, single_raw)
                    signals = triage_signals(fc if fc is not None else f)
                    if fc is None:
                        basis = "paper"
                    elif has_norm:
                        basis = "canonical"
                    else:
                        basis = "canonical-unnormed"
                    body = {"status": "TRIAGE_REVIEW" if signals else "NO_SIGNAL", "features": f,
                            "features_canonical": fc, "signals_basis": basis,
                            "signals": signals}

                if baseline_model is not None:
                    incomp = base_incomp.get(k)
                    if incomp is not None:
                        delta_res = dict(incomp)
                    elif b_fetch_err is not None:
                        step_b_ref = base_steps.get(i)
                        delta_res = _delta.not_comparable(
                            b_fetch_err, _step_names(step_b_ref) if step_b_ref and "fetch" in step_b_ref else ()
                        )
                    else:
                        delta_res = _delta.compare_layer(model, baseline_model, step, base_steps[i], raw, raw_b)
                    body["delta"] = delta_res
                    if delta_res.get("signals"):
                        body["signals"] = list(body.get("signals") or []) + [
                            f"weight delta: {s}" for s in delta_res["signals"]
                        ]
                        body["status"] = "TRIAGE_REVIEW"
                elif baseline_error is not None:
                    body["delta"] = _delta.not_comparable(baseline_error, _step_names(step))
            except (LayerScanError, ValueError) as exc:
                row = {"layer": i, "status": "SKIPPED", "reason": str(exc)}
                if has_baseline:
                    row["delta"] = _delta.not_comparable(str(exc))
                yield row
                continue
            finally:
                raw = {}
                raw_b = {}
            compute_s = time.perf_counter() - t_cpu
            st_["spans"].extend(spans)
            st_["wait_s"] += waited
            st_["compute_s"] += compute_s
            st_["bytes"] += model.nbytes(_step_names(step))
            yield {"layer": i, **body, "fetch_s": round(fetch_s, 3), "wait_s": round(waited, 3),
                   "compute_s": round(compute_s, 3)}
    finally:
        for fs in list(futures.values()) + list(b_futures.values()):
            for fut in fs.values():
                fut.cancel()
        pool.shutdown(wait=True, cancel_futures=True)


def _union_s(spans: Sequence[Tuple[float, float]]) -> float:
    """Seconds during which at least one download was running (parallel downloads counted once)."""
    total, cur_a, cur_b = 0.0, None, None
    for a, b in sorted(spans):
        if cur_b is None or a > cur_b:
            if cur_b is not None:
                total += cur_b - cur_a
            cur_a, cur_b = a, b
        else:
            cur_b = max(cur_b, b)
    if cur_b is not None:
        total += cur_b - cur_a
    return total


def _collapse_mlx_companions(names: Sequence[str]) -> List[str]:
    """Collapse MLX quantization companions (.scales/.biases) onto their .weight base name."""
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


def summarize(model: Model, results: List[Dict[str, Any]], stats: Dict[str, Any], t0: float) -> Dict[str, Any]:
    unmeasured_by_layer = [
        (r["layer"], _collapse_mlx_companions(r.get("unmeasured") or ()))
        for r in results
        if r.get("kind") == "moe" and r.get("status") in ("NO_SIGNAL", "TRIAGE_REVIEW") and (r.get("unmeasured") or ())
    ]
    layers_with_unmeasured = [lid for lid, _ in unmeasured_by_layer]
    all_unmeasured = [name for _, names in unmeasured_by_layer for name in names]
    unmeasured_tensors = len(all_unmeasured)

    stati = {r["status"] for r in results}
    reason: Optional[str] = None
    if not results:
        status = "SKIPPED"
    elif "TRIAGE_REVIEW" in stati:
        status = "TRIAGE_REVIEW"
    elif "SKIPPED" in stati:
        status = "INCOMPLETE"
        if unmeasured_tensors > 0:
            preview = ", ".join(all_unmeasured[:16])
            more = f" (+{unmeasured_tensors - 16} more)" if unmeasured_tensors > 16 else ""
            reason = (
                f"skipped layers and unmeasured MoE tensors in {len(layers_with_unmeasured)} layer(s): "
                f"{preview}{more}"
            )
    elif unmeasured_tensors > 0:
        status = "INCOMPLETE"
        preview = ", ".join(all_unmeasured[:16])
        more = f" (+{unmeasured_tensors - 16} more)" if unmeasured_tensors > 16 else ""
        reason = f"unmeasured MoE tensors in {len(layers_with_unmeasured)} layer(s): {preview}{more}"
    elif stati == {"IDENTICAL"}:
        status = "IDENTICAL_TO_BASELINE"
    else:
        status = "NO_SIGNAL"
    wall = time.perf_counter() - t0
    seen_exp: set[Tuple[int, int]] = set()
    experts_flagged: List[Dict[str, int]] = []
    for r in results:
        lid = r["layer"]
        if r.get("kind") == "moe":
            for ef in (r.get("experts") or {}).get("flagged") or ():
                key = (lid, int(ef["expert"]))
                if key not in seen_exp:
                    seen_exp.add(key)
                    experts_flagged.append({"layer": lid, "expert": int(ef["expert"])})
        d_res = r.get("delta")
        if isinstance(d_res, dict):
            for e_idx in d_res.get("experts_flagged") or ():
                key = (lid, int(e_idx))
                if key not in seen_exp:
                    seen_exp.add(key)
                    experts_flagged.append({"layer": lid, "expert": int(e_idx)})
    out: Dict[str, Any] = {
        "status": status, "format": model.fmt, "architecture": model.meta.get("architecture"),
        "layers_total": len(results),
        "layers_measured": sum(r["status"] in ("NO_SIGNAL", "TRIAGE_REVIEW") for r in results),
        "layers_identical": sum(r["status"] == "IDENTICAL" for r in results),
        "layers_moe": sum(r.get("kind") == "moe" for r in results),
        "layers_flagged": [r["layer"] for r in results if r["status"] == "TRIAGE_REVIEW"],
        "experts_flagged": experts_flagged,
        "layers_with_unmeasured": layers_with_unmeasured,
        "unmeasured_tensors": unmeasured_tensors,
        "results": results, "elapsed_ms": round(wall * 1000.0, 2),
        "timing": {"wall_s": round(wall, 2), "fetch_s": round(_union_s(stats.get("spans", [])), 2),
                   "compute_s": round(stats.get("compute_s", 0.0), 2), "wait_s": round(stats.get("wait_s", 0.0), 2),
                   "bytes_read": int(stats.get("bytes", 0)),
                   "mb_per_s": round(stats.get("bytes", 0) / 1e6 / wall, 1) if wall > 0 else None,
                   "peak_rss_mb": _peak_rss_mb()},
    }
    if reason is not None:
        out["reason"] = reason
    return out


def _delta_summary(results: Sequence[Dict[str, Any]]) -> Tuple[int, List[int], int, Optional[str]]:
    """Return (delta_layers_compared, delta_layers_flagged, delta_layers_not_comparable, first_not_comparable_reason)."""
    compared = 0
    not_comp = 0
    first_nc: Optional[str] = None
    flagged: List[int] = []
    for r in results:
        d = r.get("delta")
        if not isinstance(d, dict):
            continue
        st = d.get("status")
        if st == "COMPARED":
            compared += 1
            if d.get("signals"):
                flagged.append(r["layer"])
        elif st == "NOT_COMPARABLE":
            not_comp += 1
            if first_nc is None and d.get("reason"):
                first_nc = str(d["reason"])
    return compared, flagged, not_comp, first_nc


def scan_layers(path: Path, layers: Optional[Sequence[int]] = None,
                baseline: Optional[Path] = None) -> Dict[str, Any]:
    """
    Lazarus features for every dense SwiGLU and supported MoE layer of a GGUF file or safetensors directory.
    Overall status: TRIAGE_REVIEW if any layer has signals, INCOMPLETE if any layer could not be
    measured or has unmeasured MoE-block tensors, NO_SIGNAL only if every layer was fully measured
    and none had signals. SKIPPED if the model cannot be read at all or numpy/gguf are missing.
    When `baseline` is given (same format), each comparable layer is also compared against it via
    `delta.compare_layer`. Delta signals can only add TRIAGE_REVIEW; a quiet delta never removes
    single-model signals.
    """
    from weightsentry import delta as _delta

    t0 = time.perf_counter()
    log = StructuredLogger("weightsentry.layerscan")
    base = {"layer": "L3_LAZARUS_LAYERS", "path": str(path), "note": TRIAGE_NOTE}
    try:
        importlib.import_module("numpy")
        if Path(path).suffix.lower() == ".gguf" or Path(path).is_file():
            importlib.import_module("gguf")
    except ImportError as exc:
        return {**base, "status": "SKIPPED",
                "reason": f"optional dependency missing ({exc}); install with `pip install 'weightsentry[layers]'`"}
    try:
        model = open_model(Path(path))
    except (LayerScanError, OSError, ValueError) as exc:
        log.warn("scan_layers", "cannot read model", path=str(path), error=str(exc))
        return {**base, "status": "SKIPPED", "reason": str(exc)}

    baseline_model: Optional[Model] = None
    baseline_err: Optional[str] = None
    if baseline is not None:
        try:
            if Path(baseline).suffix.lower() == ".gguf" or Path(baseline).is_file():
                importlib.import_module("gguf")
            cand_base = open_model(Path(baseline))
            if cand_base.fmt != model.fmt:
                baseline_err = f"format mismatch ({model.fmt} vs {cand_base.fmt}); same format required"
                cand_base.close()
            else:
                baseline_model = cand_base
        except (LayerScanError, OSError, ValueError, ImportError) as exc:
            baseline_err = f"cannot read baseline model: {exc}"

    stats: Dict[str, Any] = {}
    try:
        results = list(iter_layers(
            model, layers, stats=stats,
            baseline_model=baseline_model, baseline_error=baseline_err,
        ))
    finally:
        model.close()
        if baseline_model is not None:
            baseline_model.close()

    if baseline is not None:
        _delta.apply_dense_cross_layer_signals(results)
    out = summarize(model, results, stats, t0)
    if baseline is not None:
        compared, flagged, not_comp, first_nc = _delta_summary(results)
        if baseline_err is not None:
            bl_status, bl_reason = "NOT_COMPARABLE", baseline_err
        elif compared > 0:
            bl_status = "COMPARED"
            if not_comp > 0:
                bl_reason = (
                    f"compared {compared} layer(s), {not_comp} layer(s) not comparable "
                    f"({first_nc or 'mismatch'}); delta thresholds are unmeasured heuristics"
                )
            else:
                bl_reason = f"compared {compared} layer(s); delta thresholds are unmeasured heuristics"
        else:
            bl_status = "NOT_COMPARABLE"
            bl_reason = first_nc or "no measurable layers compared"
        out["baseline"] = {
            "path": str(baseline),
            "source": "user",
            "status": bl_status,
            "reason": bl_reason,
        }
        out["delta_layers_compared"] = compared
        out["delta_layers_flagged"] = flagged
    log.info("scan_layers", f"layer scan {out['status']}", path=str(path), layers=len(results), elapsed_ms=out["elapsed_ms"])
    return {**base, **out}


# ---------------------------------------------------------------- remote (Hugging Face, HTTP Range)

_SPLIT_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")


class HttpRangeSource:
    """
    Byte ranges of one remote file. The first request goes to the Hub resolve URL (redirects are checked by
    the caller's opener); the signed CDN URL it lands on is reused for later ranges without the Hub token,
    and resolved again if it expired. Every answer must be 206 with exactly the bytes asked for.
    """

    def __init__(self, url: str, size: int, *, opener: Any, headers: Dict[str, str], timeout_s: float = 60.0,
                 retries: int = 3, name: str = "") -> None:
        self.url, self.size, self.opener, self.headers = url, int(size), opener, dict(headers)
        self.timeout_s, self.retries, self.name = float(timeout_s), max(1, retries), name or url
        self._final: Optional[Tuple[str, Dict[str, str]]] = None
        self._lock = threading.Lock()
        self.bytes_read = 0

    def _get(self, url: str, headers: Dict[str, str], offset: int, length: int) -> Tuple[bytes, str]:
        end = offset + length - 1
        req = urllib.request.Request(url, headers={**headers, "Range": f"bytes={offset}-{end}"}, method="GET")
        with self.opener.open(req, timeout=self.timeout_s) as resp:
            status = int(getattr(resp, "status", 200))
            if status != 206:
                raise LayerScanError(f"{self.name}: server answered {status} instead of 206 for a byte range")
            cr = resp.headers.get("Content-Range", "")
            if not cr.startswith(f"bytes {offset}-{end}/"):
                raise LayerScanError(f"{self.name}: unexpected Content-Range {cr!r}")
            data = resp.read(length + 1)
            final = resp.geturl()
        if len(data) != length:
            raise LayerScanError(f"{self.name}: got {len(data)} bytes, expected {length}")
        return data, final

    def _remember(self, final: str) -> None:
        from weightsentry import remote as _remote

        if not final or final == self.url or urllib.parse.urlparse(final).scheme != "https":
            return
        hdrs = dict(self.headers)
        if _remote._origin(final) != _remote._origin(self.url):
            hdrs.pop("Authorization", None)
        with self._lock:
            self._final = (final, hdrs)

    def read(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        if offset < 0 or offset + length > self.size:
            raise LayerScanError(f"{self.name}: range {offset}+{length} outside the file ({self.size} bytes)")
        last: Optional[BaseException] = None
        for attempt in range(self.retries):
            cached = self._final
            try:
                if cached is not None:
                    try:
                        data, _ = self._get(cached[0], cached[1], offset, length)
                        self.bytes_read += length
                        return data
                    except urllib.error.HTTPError as exc:
                        if exc.code not in (401, 403, 404, 410):
                            raise
                        with self._lock:
                            self._final = None  # signed URL expired: resolve again
                data, final = self._get(self.url, self.headers, offset, length)
                self._remember(final)
                self.bytes_read += length
                return data
            except urllib.error.HTTPError as exc:
                last = exc
                if exc.code in (400, 401, 403, 404, 416):
                    break  # no point retrying
            except (OSError, http.client.HTTPException, LayerScanError, ValueError) as exc:
                last = exc
            if attempt + 1 < self.retries:
                time.sleep(0.5 * (2 ** attempt))
        raise LayerScanError(f"{self.name}: byte range {offset}+{length} failed: {last}")

    def close(self) -> None:
        pass


def group_gguf_files(files: Sequence[Tuple[str, Optional[int]]]) -> Tuple[List[List[Tuple[str, int]]], List[str]]:
    """
    Group repo files into models: a plain .gguf is one model, a -0000k-of-0000N set is one model.
    Returns (complete groups with sizes, problems). Files without a known size or incomplete sets are problems.
    """
    groups: Dict[str, Dict[int, Tuple[str, int]]] = {}
    totals: Dict[str, int] = {}
    problems: List[str] = []
    for path, size in files:
        if not path.lower().endswith(".gguf"):
            continue
        if not isinstance(size, int) or size <= 0:
            problems.append(f"{path}: size unknown")
            continue
        m = _SPLIT_RE.match(path)
        if m:
            key = m.group(1)
            groups.setdefault(key, {})[int(m.group(2))] = (path, size)
            totals[key] = int(m.group(3))
        else:
            groups.setdefault(path, {})[1] = (path, size)
            totals[path] = 1
    out: List[List[Tuple[str, int]]] = []
    for key in sorted(groups):
        parts = groups[key]
        if sorted(parts) != list(range(1, totals[key] + 1)):
            problems.append(f"{key}: split set incomplete ({len(parts)} of {totals[key]} parts)")
            continue
        out.append([parts[k] for k in sorted(parts)])
    return out, problems


def bytes_needed(model: Model, layers: Optional[Sequence[int]] = None, skip: Optional[Dict[int, str]] = None) -> int:
    """Weight bytes the layer scan will download (measurable layers only, without layers in `skip`)."""
    wanted = set(layers) if layers is not None else None
    return sum(model.nbytes(_step_names(st)) for st in model.layer_plan()
               if "fetch" in st and (wanted is None or st["layer"] in wanted) and st["layer"] not in (skip or {}))


# ---------------------------------------------------------------- Xet: byte-identical layers without download

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_QUANT_TAG = re.compile(r"(?i)(?:^|[-_.])((?:I?Q\d(?:_[0-9A-Z]+)*)|BF16|F16|F32)(?=[-_.])")
_MAX_JSON = 16 * 1024 * 1024


def _get_json(opener: Any, url: str, headers: Dict[str, str], timeout_s: float, max_bytes: int = _MAX_JSON) -> Tuple[Any, Dict[str, str]]:
    from weightsentry import remote as _remote

    _, data, hdrs = _remote._http_get_bounded(opener, url, max_bytes=max_bytes + 1, timeout_s=timeout_s, headers=headers)
    if len(data) > max_bytes:
        raise LayerScanError(f"answer from {urllib.parse.urlparse(url).hostname} larger than {max_bytes} bytes")
    return json.loads(data.decode("utf-8")), hdrs


def hf_tree(base_url: str, repo_id: str, revision: str, *, opener: Any, headers: Dict[str, str],
            timeout_s: float) -> Dict[str, Dict[str, Any]]:
    """path -> {size, sha256, xet_hash} for every file of a Hub model repo (paginated, bounded)."""
    from weightsentry import remote as _remote

    url: Optional[str] = (f"{base_url}/api/models/{repo_id}/tree/{urllib.parse.quote(revision, safe='')}"
                          "?recursive=true")
    out: Dict[str, Dict[str, Any]] = {}
    for _ in range(200):
        if url is None:
            break
        page, hdrs = _get_json(opener, url, {**headers, "Accept": "application/json"}, timeout_s)
        if not isinstance(page, list):
            raise LayerScanError(f"unexpected tree listing for {repo_id}")
        for e in page:
            if not isinstance(e, dict) or e.get("type", "file") != "file" or not isinstance(e.get("path"), str):
                continue
            lfs = e.get("lfs") if isinstance(e.get("lfs"), dict) else {}
            sha = lfs.get("oid") if isinstance(lfs.get("oid"), str) and _HEX64.match(lfs["oid"]) else None
            xh = e.get("xetHash") if isinstance(e.get("xetHash"), str) and _HEX64.match(e["xetHash"]) else None
            size = lfs.get("size", e.get("size"))
            out[e["path"]] = {"size": size if isinstance(size, int) else None, "sha256": sha, "xet_hash": xh}
        url = _remote._next_page_url(hdrs.get("link", ""), url, base_url)
    else:
        raise LayerScanError(f"tree listing of {repo_id} has too many pages")
    return out


def _quant_tag(path: str) -> Optional[str]:
    m = _QUANT_TAG.search(Path(path).name.replace(".gguf", "."))
    return m.group(1).upper() if m else None


def pick_baseline(group: Sequence[Tuple[str, int]], tree_c: Dict[str, Dict[str, Any]],
                  tree_b: Dict[str, Dict[str, Any]]) -> Tuple[Optional[List[Tuple[str, int]]], str]:
    """
    Which GGUF of the baseline repo to compare with: the one with the same sha256, else the same file
    name, else the same quantization tag (Q4_K_M, Q8_0, ...). Returns (group or None, why).
    """
    b_groups, _ = group_gguf_files([(p, e["size"]) for p, e in tree_b.items()])
    if not b_groups:
        return None, "the baseline repo has no complete GGUF model"
    c_sha = [tree_c.get(p, {}).get("sha256") for p, _ in group]
    for g in b_groups:
        if None not in c_sha and [tree_b[p]["sha256"] for p, _ in g] == c_sha:
            return g, "same sha256"
    names = [Path(p).name for p, _ in group]
    for g in b_groups:
        if [Path(p).name for p, _ in g] == names:
            return g, "same file name"
    tag = _quant_tag(group[0][0])
    same_tag = [g for g in b_groups if tag and _quant_tag(g[0][0]) == tag]
    if len(same_tag) == 1:
        return same_tag[0], f"same quantization tag {tag}"
    if len(b_groups) == 1:
        return b_groups[0], "only GGUF model in the baseline repo"
    return None, (f"{len(b_groups)} GGUF models in the baseline repo and none matches by sha256, file name or "
                  f"quantization tag {tag or '(none found)'}")


class XetIndex:
    """
    Chunk lists of one Hub file from the Xet CAS server. `terms(offset, length)` names the content chunks
    that hold those bytes (xorb hash, chunk index range) and where the range starts in the first chunk.
    Equal answers for two files mean equal bytes: chunks are content-addressed. Costs ~1 KB per call.
    """

    def __init__(self, cas_url: str, token: str, xet_hash: str, *, opener: Any, timeout_s: float = 30.0,
                 allow_custom_host: bool = False) -> None:
        u = urllib.parse.urlparse(cas_url)
        host = (u.hostname or "").lower()
        if u.scheme != "https" or not host or (not allow_custom_host and not host.endswith(".hf.co")):
            raise LayerScanError(f"unexpected Xet server {cas_url!r}")
        if not _HEX64.match(xet_hash or ""):
            raise LayerScanError("missing or malformed xetHash")
        self.url = f"{cas_url.rstrip('/')}/v1/reconstructions/{xet_hash}"
        self.headers = {"User-Agent": "weightsentry", "Authorization": f"Bearer {token}", "Accept": "application/json"}
        self.opener, self.timeout_s = opener, timeout_s
        self.calls, self.bytes = 0, 0
        self._lock = threading.Lock()

    def terms(self, offset: int, length: int) -> Tuple[int, Tuple[Tuple[str, int, int, int], ...]]:
        if length <= 0:
            raise LayerScanError("empty range")
        d, _ = _get_json(self.opener, self.url, {**self.headers, "Range": f"bytes={offset}-{offset + length - 1}"},
                         self.timeout_s, max_bytes=4 * 1024 * 1024)
        with self._lock:
            self.calls += 1
            self.bytes += len(json.dumps(d))
        if not isinstance(d, dict) or not isinstance(d.get("terms"), list) or not d["terms"]:
            raise LayerScanError("unexpected reconstruction answer")
        first = d.get("offset_into_first_range", 0)
        merged: List[List[Any]] = []
        for t in d["terms"]:
            h, r, n = t.get("hash"), t.get("range") or {}, t.get("unpacked_length")
            a, b = r.get("start"), r.get("end")
            if not (isinstance(h, str) and _HEX64.match(h) and isinstance(a, int) and isinstance(b, int)
                    and isinstance(n, int) and 0 <= a < b):
                raise LayerScanError("malformed reconstruction term")
            if merged and merged[-1][0] == h and merged[-1][2] == a:
                merged[-1][2] = b
                merged[-1][3] += n
            else:
                merged.append([h, a, b, n])
        return int(first), tuple(tuple(m) for m in merged)  # type: ignore[misc]


def xet_indexes(base_url: str, repo_id: str, revision: str, entries: Sequence[Dict[str, Any]], *, opener: Any,
                headers: Dict[str, str], timeout_s: float, allow_custom_host: bool) -> List[XetIndex]:
    """One XetIndex per file part. The Hub token goes only to the Hub; the CAS server gets the read token."""
    tok, _ = _get_json(opener, f"{base_url}/api/models/{repo_id}/xet-read-token/{urllib.parse.quote(revision, safe='')}",
                       headers, timeout_s, max_bytes=64 * 1024)
    if not isinstance(tok, dict) or not isinstance(tok.get("casUrl"), str) or not isinstance(tok.get("accessToken"), str):
        raise LayerScanError(f"no Xet read token for {repo_id}")
    return [XetIndex(tok["casUrl"], tok["accessToken"], e.get("xet_hash") or "", opener=opener,
                     timeout_s=timeout_s, allow_custom_host=allow_custom_host) for e in entries]


def prove_identical_layers(model: "GGUFModel", base: "GGUFModel", idx_c: Sequence[XetIndex], idx_b: Sequence[XetIndex],
                           layers: Optional[Sequence[int]] = None, workers: int = 8) -> Tuple[Dict[int, str], Dict[str, Any]]:
    """
    Layers whose fetched tensors (MLP/experts, norm, router, shared expert) and unmeasured MoE block
    tensors (`step["identity"]`, e.g. router bias or scalar shared-expert gate) are byte-identical to the
    same set of tensors at the same layer in the baseline. A tensor counts only if name, type, shape and
    size match and both chunk lists for its byte range are equal. Anything unclear (missing or added tensor,
    other type, failed query) means "not identical": the layer gets scanned.
    """
    from concurrent.futures import ThreadPoolExecutor

    wanted = set(layers) if layers is not None else None
    steps = [st for st in model.layer_plan() if "fetch" in st and (wanted is None or st["layer"] in wanted)]
    base_id = {st["layer"]: set(_step_identity_names(st)) for st in base.layer_plan() if "fetch" in st}
    comparable = [st for st in steps if base_id.get(st["layer"]) == set(_step_identity_names(st))]
    errors: List[str] = []

    def same(name: str) -> bool:
        ic = model.tensors[name][0]
        ib = base.tensors.get(name, (None,))[0]
        if ib is None or (ic.kind, ic.shape, ic.nbytes) != (ib.kind, ib.shape, ib.nbytes) or not ic.nbytes:
            return False
        try:
            return (idx_c[model.part_of[name]].terms(ic.offset, ic.nbytes)
                    == idx_b[base.part_of[name]].terms(ib.offset, ib.nbytes))
        except Exception as exc:  # any doubt: not identical, the layer is scanned
            errors.append(f"{name}: {exc}")
            return False

    names = sorted({n for st in comparable for n in _step_identity_names(st)})
    with ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="ws-xet") as pool:
        verdict = dict(zip(names, pool.map(same, names)))
    out = {st["layer"]: "byte-identical to the baseline (Xet chunk lists match)"
           for st in comparable if all(verdict[n] for n in _step_identity_names(st))}
    return out, {"tensors_compared": len(names), "tensors_identical": sum(verdict.values()),
                 "errors": errors[:5], "error_count": len(errors)}


def _baseline_bytes_needed(
    model: Model,
    base_model: Model,
    layers: Optional[Sequence[int]] = None,
    skip: Optional[Dict[int, str]] = None,
) -> Tuple[int, int, Optional[str]]:
    """
    Weight bytes needed from `base_model` for layers not in `skip` that pass strict comparability.
    Returns (bytes_needed, comparable_layer_count, first_incomparable_reason).
    """
    from weightsentry import delta as _delta

    wanted = set(layers) if layers is not None else None
    same = skip or {}
    b_steps = {st["layer"]: st for st in base_model.layer_plan()}
    total = 0
    comp_count = 0
    first_reason: Optional[str] = None
    for st in model.layer_plan():
        lid = st["layer"]
        if "fetch" not in st or (wanted is not None and lid not in wanted) or lid in same:
            continue
        sb = b_steps.get(lid)
        incomp = _delta.check_layer_comparable(model, base_model, st, sb)
        if incomp is None and sb is not None and "fetch" in sb:
            comp_count += 1
            total += base_model.nbytes(_step_names(sb))
        elif first_reason is None and incomp is not None:
            first_reason = str(incomp.get("reason") or "")
    return total, comp_count, first_reason


def scan_remote_layers(repo_id: str, files: Sequence[Tuple[str, Optional[int]]], *, revision: str = "main",
                       hf_token: Optional[str] = None, timeout_s: float = 60.0,
                       api_base: str = "https://huggingface.co", allow_custom_host: bool = False,
                       max_bytes: Optional[int] = None, layers: Optional[Sequence[int]] = None,
                       io_workers: int = 4, baseline_repo: Optional[str] = None, baseline_revision: str = "main",
                       progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
    """
    Layer scan of one GGUF model in a Hugging Face repo, without downloading the file: only the header and
    the MLP tensors of each layer are fetched by HTTP Range, layer by layer, while the previous layer is
    computed. Status as in scan_layers, plus TOO_LARGE (stopped before any weights were fetched because
    --max-bytes is lower than what the scan needs). Anything but NO_SIGNAL needs a human.

    With `baseline_repo` (the original the user trusts), layers proven byte-identical to it are not fetched:
    same sha256 for the whole file gives IDENTICAL_TO_BASELINE without reading anything; otherwise Xet chunk
    lists decide per layer, and non-identical layers are additionally compared via weight delta.
    Without `baseline_repo`, if the repo card names `base_model` and that repo has a comparable GGUF, it is
    used for weight delta ONLY (never for identity skipping) and recorded with `"source": "model-card"`.
    """
    from weightsentry import delta as _delta
    from weightsentry import remote as _remote

    t0 = time.perf_counter()
    log = StructuredLogger("weightsentry.layerscan")
    base: Dict[str, Any] = {"layer": "L3_LAZARUS_LAYERS", "note": TRIAGE_NOTE}
    try:
        importlib.import_module("numpy")
        importlib.import_module("gguf")
    except ImportError as exc:
        return {**base, "status": "SKIPPED",
                "reason": f"optional dependency missing ({exc}); install with `pip install 'weightsentry[layers]'`"}
    repo_id = _remote._validate_repo_id(repo_id)
    revision = _remote._validate_revision(revision)
    base_url = _remote._validate_api_base(api_base, allow_custom_host=allow_custom_host)
    groups, problems = group_gguf_files(files)
    if len(groups) != 1:
        why = ("no complete GGUF model found" if not groups else
               f"{len(groups)} GGUF models in this repo; pick one with --file-filter (e.g. '*Q4_K_M*')")
        return {**base, "status": "SKIPPED", "reason": why, "problems": problems,
                "models": [[p for p, _ in g] for g in groups]}
    group = groups[0]
    headers = {"User-Agent": _remote._USER_AGENT, "Accept-Encoding": "identity"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    opener = _remote._build_opener(allow_custom_host=allow_custom_host)

    def range_sources(repo: str, rev_: str, parts: Sequence[Tuple[str, int]]) -> List[HttpRangeSource]:
        q = urllib.parse.quote(rev_, safe="")
        out = []
        for path, size in parts:
            path = _remote._validate_remote_file_path(path)
            url = f"{base_url}/{repo}/resolve/{q}/{urllib.parse.quote(path, safe='/')}"
            out.append(HttpRangeSource(url, size, opener=opener, headers=headers, timeout_s=timeout_s, name=path))
        return out

    sources = range_sources(repo_id, revision, group)
    base.update({"files": [p for p, _ in group], "file_bytes": sum(sz for _, sz in group)})

    # --- baseline, step 1: user baseline (whole-file sha256 check + tree lookup)
    bl: Optional[Dict[str, Any]] = None
    baseline_hint: Optional[str] = None
    baseline_hint_code: Optional[str] = None
    tree_c: Dict[str, Dict[str, Any]] = {}
    tree_b: Dict[str, Dict[str, Any]] = {}
    b_group: Optional[List[Tuple[str, int]]] = None
    b_repo: Optional[str] = None
    b_rev: str = baseline_revision
    b_sources: List[HttpRangeSource] = []
    b_model: Optional[GGUFModel] = None
    b_error: Optional[str] = None

    if baseline_repo:
        bl = {"repo": baseline_repo, "revision": baseline_revision, "source": "user",
              "status": "UNAVAILABLE", "reason": ""}
        try:
            b_repo = _remote._validate_repo_id(baseline_repo)
            b_rev = _remote._validate_revision(baseline_revision)
            tree_c = hf_tree(base_url, repo_id, revision, opener=opener, headers=headers, timeout_s=timeout_s)
            tree_b = hf_tree(base_url, b_repo, b_rev, opener=opener, headers=headers, timeout_s=timeout_s)
            b_group, why = pick_baseline(group, tree_c, tree_b)
            bl["picked_by"] = why
            if b_group is not None:
                bl["files"] = [p for p, _ in b_group]
                if why == "same sha256":
                    bl.update({"status": "IDENTICAL_FILE", "reason": "same sha256",
                               "sha256": [tree_c[p]["sha256"] for p, _ in group]})
                    log.info("scan_remote_layers", "file is byte-identical to the baseline", repo_id=repo_id,
                             baseline=b_repo)
                    return {**base, "status": "IDENTICAL_TO_BASELINE", "baseline": bl, "layers_identical": "all",
                            "delta_layers_compared": 0, "delta_layers_flagged": [],
                            "reason": f"same sha256 as {b_repo}: every byte equals the baseline, no weights fetched",
                            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
            else:
                bl["reason"] = why
                b_error = why
        except (LayerScanError, OSError, ValueError, GateError, http.client.HTTPException) as exc:
            bl["reason"] = f"baseline not usable: {exc}"
            b_error = bl["reason"]
            b_group = None

    try:
        model = GGUFModel(sources)
    except (LayerScanError, OSError, ValueError) as exc:
        return {**base, "status": "SKIPPED", "reason": f"cannot read the GGUF header: {exc}",
                **({"baseline": bl} if bl else {})}
    header_bytes = sum(src.bytes_read for src in sources)

    # --- baseline, step 2: open user baseline (Xet identity + delta) OR auto model-card baseline (delta ONLY)
    identical: Dict[int, str] = {}
    if bl is not None and b_group is not None and b_repo is not None:
        try:
            b_sources = range_sources(b_repo, b_rev, b_group)
            b_model = GGUFModel(b_sources)
            bl["baseline_header_bytes"] = sum(s_.bytes_read for s_ in b_sources)
        except (LayerScanError, OSError, ValueError, GateError, http.client.HTTPException) as exc:
            b_model = None
            b_sources = []
            bl.update({"status": "UNAVAILABLE", "reason": f"baseline not comparable: {exc}"})
            b_error = bl["reason"]

        if b_model is not None:
            try:
                idx_c = xet_indexes(base_url, repo_id, revision, [tree_c.get(p, {}) for p, _ in group], opener=opener,
                                    headers=headers, timeout_s=timeout_s, allow_custom_host=allow_custom_host)
                idx_b = xet_indexes(base_url, b_repo, b_rev, [tree_b.get(p, {}) for p, _ in b_group], opener=opener,
                                    headers=headers, timeout_s=timeout_s, allow_custom_host=allow_custom_host)
                identical, proof = prove_identical_layers(model, b_model, idx_c, idx_b, layers)
                bl.update({"status": "COMPARED", "layers_identical": len(identical), **proof,
                           "xet_queries": sum(i.calls for i in idx_c + idx_b),
                           "xet_bytes": sum(i.bytes for i in idx_c + idx_b)})
                log.info("scan_remote_layers", f"{len(identical)} layers byte-identical to the baseline, not fetched",
                         repo_id=repo_id, baseline=b_repo, xet_queries=bl["xet_queries"])
            except (LayerScanError, OSError, ValueError, GateError, http.client.HTTPException) as exc:
                identical = {}
                bl["xet_note"] = f"Xet identity check unavailable: {exc}"
    elif baseline_repo is None:
        # Auto model-card lookup: uploader-controlled -> NEVER used for identity skipping, delta ONLY.
        # Optional convenience only: any non-Gate error records a hint and continues without auto baseline.
        cand_model: Optional[GGUFModel] = None
        try:
            card_base, card_reason = _remote.fetch_hf_base_model(
                repo_id, revision=revision, opener=opener, headers=headers,
                timeout_s=min(float(timeout_s), 15.0), api_base=base_url, allow_custom_host=allow_custom_host,
            )
            if card_base is None:
                baseline_hint = f"{card_reason}; pass --baseline-repo to enable weight-delta comparison"
            else:
                tree_c = hf_tree(base_url, repo_id, revision, opener=opener, headers=headers, timeout_s=timeout_s)
                tree_b = hf_tree(base_url, card_base, "main", opener=opener, headers=headers, timeout_s=timeout_s)
                auto_group, auto_why = pick_baseline(group, tree_c, tree_b)
                if auto_group is None:
                    baseline_hint = (
                        f"model card names base_model {card_base!r}, but no comparable GGUF was found "
                        f"({auto_why}); pass --baseline-repo with a matching GGUF repo for weight-delta comparison"
                    )
                else:
                    cand_sources = range_sources(card_base, "main", auto_group)
                    cand_model = GGUFModel(cand_sources)
                    _, comp_cnt, first_nc = _baseline_bytes_needed(model, cand_model, layers, skip={})
                    if comp_cnt > 0:
                        b_repo = card_base
                        b_rev = "main"
                        b_group = auto_group
                        b_sources = cand_sources
                        b_model = cand_model
                        cand_model = None
                        bl = {
                            "repo": card_base,
                            "revision": "main",
                            "source": "model-card",
                            "status": "COMPARED",
                            "files": [p for p, _ in auto_group],
                            "picked_by": auto_why,
                            "baseline_header_bytes": sum(s_.bytes_read for s_ in b_sources),
                            "reason": (
                                "auto-selected from uploader model card (weight delta only; "
                                "never used for identity skipping)"
                            ),
                        }
                    else:
                        cand_model.close()
                        cand_model = None
                        baseline_hint = (
                            f"model card names base_model {card_base!r} ({auto_group[0][0]}), "
                            f"but tensors are not comparable ({first_nc or 'mismatch'}); "
                            "pass --baseline-repo with a matching quantization for weight-delta comparison"
                        )
        except GateError as exc:
            # Optional step: a gate violation on the uploader-named base repo (e.g. a blocked
            # redirect) makes the auto baseline unusable, like a user baseline that fails its
            # gate; it never aborts the mandatory scan of the target repo.
            if cand_model is not None:
                cand_model.close()
            b_model = None
            b_sources = []
            bl = None
            baseline_hint_code = exc.code
            baseline_hint = (
                f"auto model-card baseline blocked ({exc.code}): {exc}; "
                "pass --baseline-repo to enable weight-delta comparison"
            )
        except Exception as exc:
            if cand_model is not None:
                cand_model.close()
            b_model = None
            b_sources = []
            bl = None
            baseline_hint = (
                f"auto model-card baseline lookup failed ({exc}); "
                "pass --baseline-repo to enable weight-delta comparison"
            )

    need = bytes_needed(model, layers, skip=identical)
    b_need = 0
    if b_model is not None:
        b_need, _, _ = _baseline_bytes_needed(model, b_model, layers, skip=identical)
        if max_bytes is not None and bl is not None and bl.get("source") == "model-card" and need <= max_bytes < need + b_need:
            # Never fail a user's --max-bytes budget solely because of an auto model-card baseline
            b_model.close()
            b_model = None
            b_sources = []
            b_need = 0
            baseline_hint = (
                f"model card names base_model {bl.get('repo')!r}, but auto weight-delta was skipped "
                "to stay within --max-bytes"
            )
            bl = None

    base.update({"bytes_needed": need, "header_bytes": header_bytes})
    if b_need > 0:
        base["baseline_bytes_needed"] = b_need
    if bl is not None:
        base["baseline"] = bl
    if baseline_hint is not None:
        base["baseline_hint"] = baseline_hint
    if baseline_hint_code is not None:
        base["baseline_hint_code"] = baseline_hint_code

    total_need = need + b_need
    if max_bytes is not None and total_need > max_bytes:
        model.close()
        if b_model is not None:
            b_model.close()
        log.warn("scan_remote_layers", "stopped before download", repo_id=repo_id,
                 bytes_needed=total_need, max_bytes=max_bytes)
        return {**base, "status": "TOO_LARGE", "max_bytes": max_bytes, "architecture": model.meta.get("architecture"),
                "reason": f"the layer scan needs {total_need / 1e6:.0f} MB of weights, more than --max-bytes "
                          f"{max_bytes / 1e6:.0f} MB; nothing was downloaded beyond the header"}
    stats: Dict[str, Any] = {}
    results: List[Dict[str, Any]] = []
    try:
        for r in iter_layers(
            model, layers, stats=stats, io_workers=io_workers, identical=identical,
            baseline_model=b_model, baseline_error=b_error,
        ):
            results.append(r)
            if progress_cb is not None:
                progress_cb(r)
    finally:
        model.close()
        if b_model is not None:
            b_model.close()

    if bl is not None:
        _delta.apply_dense_cross_layer_signals(results)
    out = summarize(model, results, stats, t0)
    if bl is not None:
        compared, flagged, not_comp, first_nc = _delta_summary(results)
        out["delta_layers_compared"] = compared
        out["delta_layers_flagged"] = flagged
        if b_model is not None:
            if compared > 0 or len(identical) > 0:
                bl["status"] = "COMPARED"
                parts_r: List[str] = []
                if len(identical) > 0:
                    parts_r.append(f"{len(identical)} layer(s) byte-identical via Xet")
                if compared > 0:
                    parts_r.append(f"{compared} layer(s) weight-delta compared (unmeasured heuristics)")
                if not_comp > 0:
                    parts_r.append(f"{not_comp} layer(s) not comparable ({first_nc or 'mismatch'})")
                if bl.get("source") == "model-card":
                    parts_r.append("auto-selected from uploader model card (weight delta only, never identity skipping)")
                bl["reason"] = "; ".join(parts_r)
            else:
                bl["status"] = "NOT_COMPARABLE"
                bl["reason"] = first_nc or bl.get("reason") or "no layers comparable"
        base["baseline"] = bl
    base_bytes_read = sum(s_.bytes_read for s_ in b_sources)
    out["timing"]["bytes_downloaded"] = sum(src.bytes_read for src in sources) + base_bytes_read
    if bl is not None:
        bl["bytes_read"] = base_bytes_read
        out["timing"]["baseline_bytes_downloaded"] = base_bytes_read
    log.info("scan_remote_layers", f"remote layer scan {out['status']}", repo_id=repo_id, files=base["files"],
             **out["timing"])
    return {**base, **out}
