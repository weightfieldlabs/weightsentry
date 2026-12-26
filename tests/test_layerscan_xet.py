"""
scan-remote --deep --baseline-repo: layers proven byte-identical to the baseline via Xet chunk lists are not
fetched. Runs against a small Xet stand-in (content-defined chunks, dedup across repos, range queries).
No network. Needs the optional extra weightsentry[layers].
"""
from __future__ import annotations

import email.message
import hashlib
import json
import random
import sys
import threading
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("gguf")

from gguf import GGMLQuantizationType as Q  # noqa: E402

from weightsentry import cli, layerscan  # noqa: E402
from weightsentry import remote as _remote  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from test_layerscan import D, _layer, _write_gguf  # noqa: E402

HUB = "https://huggingface.co"
CAS = "https://cas.example.hf.co"
LAYERS = 6
_RNG = random.Random(7)
_GEAR = [_RNG.getrandbits(32) for _ in range(256)]


def _chunks(blob: bytes) -> List[bytes]:
    """Content-defined chunking (gear hash): equal content gives equal chunks wherever it sits in the file."""
    out, start, h = [], 0, 0
    for i, b in enumerate(blob):
        h = ((h << 1) + _GEAR[b]) & 0xFFFFFFFF
        n = i + 1 - start
        if (n >= 128 and (h & 0x1FF) == 0) or n >= 2048:
            out.append(blob[start:i + 1])
            start, h = i + 1, 0
    if start < len(blob):
        out.append(blob[start:])
    return out


class XetWorld:
    """Chunk store shared by all repos: an upload reuses chunks that already exist (dedup), like hf_xet."""

    def __init__(self) -> None:
        self.where: Dict[str, Tuple[str, int]] = {}          # chunk hash -> (xorb, index)
        self.files: Dict[str, List[Tuple[str, int, int]]] = {}  # xet hash -> [(xorb, index, length)]

    def upload(self, blob: bytes, dedup: bool = True) -> str:
        xet = hashlib.sha256(b"xet" + blob).hexdigest()
        xorb = hashlib.sha256(b"xorb" + xet.encode()).hexdigest()
        n_new, recon = 0, []
        for c in _chunks(blob):
            ch = hashlib.sha256(c).hexdigest()
            if not dedup or ch not in self.where:
                self.where[ch] = (xorb, n_new)
                n_new += 1
            recon.append((*self.where[ch], len(c)))
        self.files[xet] = recon
        return xet

    def reconstruction(self, xet: str, a: int, b: int) -> Dict[str, Any]:
        pos, first, terms = 0, None, []
        for xorb, idx, n in self.files[xet]:
            if pos + n > a and pos <= b:
                if first is None:
                    first = a - pos
                if terms and terms[-1]["hash"] == xorb and terms[-1]["range"]["end"] == idx:
                    terms[-1]["range"]["end"] = idx + 1
                    terms[-1]["unpacked_length"] += n
                else:
                    terms.append({"hash": xorb, "range": {"start": idx, "end": idx + 1}, "unpacked_length": n})
            pos += n
        return {"offset_into_first_range": first or 0, "terms": terms, "fetch_info": {}}


class _Resp:
    def __init__(self, status: int, data: bytes, headers: Dict[str, str], url: str) -> None:
        self.status, self._data, self._url = status, data, url
        self.headers = email.message.Message()
        for k, v in headers.items():
            self.headers[k] = v

    def read(self, n: int = -1) -> bytes:
        return self._data if n < 0 else self._data[:n]

    def geturl(self) -> str:
        return self._url

    def __enter__(self) -> "_Resp":
        return self

    def __exit__(self, *a: Any) -> None:
        pass


class FakeHub:
    def __init__(self) -> None:
        self.world = XetWorld()
        self.repos: Dict[str, Dict[str, Tuple[bytes, Optional[str]]]] = {}
        self.data_start: Dict[Tuple[str, str], int] = {}
        self.weight_reads: Dict[str, int] = {}
        self.cas_auth: set = set()
        self.lock = threading.Lock()

    def add(self, repo: str, name: str, blob: bytes, *, dedup: bool = True, xet: bool = True) -> None:
        self.repos.setdefault(repo, {})[name] = (blob, self.world.upload(blob, dedup) if xet else None)
        try:
            self.data_start[(repo, name)] = layerscan.read_gguf_table(lambda o, n: blob[o:o + n], len(blob))[1]["data_start"]
        except layerscan.LayerScanError:
            self.data_start[(repo, name)] = len(blob)

    def open(self, req: Any, timeout: float = 0.0) -> _Resp:
        url = req.full_url
        u = urllib.parse.urlparse(url)
        if url.startswith(CAS):
            with self.lock:
                self.cas_auth.add(req.get_header("Authorization"))
            a, b = (int(x) for x in req.get_header("Range").split("=", 1)[1].split("-"))
            body = self.world.reconstruction(u.path.rsplit("/", 1)[1], a, b)
            return _Resp(200, json.dumps(body).encode(), {}, url)
        parts = u.path.strip("/").split("/")
        if parts[:2] == ["api", "models"]:
            repo = "/".join(parts[2:4])
            if parts[4] == "tree":
                files = self.repos[repo]
                body = [{"type": "file", "path": n, "size": len(blob), "oid": "0" * 40,
                         "lfs": {"oid": hashlib.sha256(blob).hexdigest(), "size": len(blob)},
                         **({"xetHash": xh} if xh else {})} for n, (blob, xh) in files.items()]
                return _Resp(200, json.dumps(body).encode(), {}, url)
            if parts[4] == "xet-read-token":
                return _Resp(200, json.dumps({"casUrl": CAS, "accessToken": f"xet-read-{repo}", "exp": 0}).encode(), {}, url)
        repo, name = "/".join(parts[:2]), "/".join(parts[4:])
        blob = self.repos[repo][name][0]
        a, b = (int(x) for x in req.get_header("Range").split("=", 1)[1].split("-"))
        with self.lock:
            ds = self.data_start[(repo, name)]
            if a >= ds:  # tensor data (header reads start before data_start)
                self.weight_reads[repo] = self.weight_reads.get(repo, 0) + (b - a + 1)
        return _Resp(206, blob[a:b + 1], {"Content-Range": f"bytes {a}-{b}/{len(blob)}"}, url)


def _model(layers: Dict[int, Tuple[Any, Any, Any]], qtype: int = Q.Q8_0, arch: str = "llama",
           types: Optional[Dict[int, int]] = None) -> bytes:
    # as in real GGUFs: embeddings before the first layer, attention tensors between the MLPs
    rng = np.random.default_rng(11)
    tensors = [("token_embd.weight", rng.normal(0, 0.02, (1024, D)).astype(np.float32), Q.F32)]
    for i in range(LAYERS):
        g, u, d = layers[i]
        t = (types or {}).get(i, qtype)
        attn = rng.normal(0, 0.02, (2, D, D)).astype(np.float32)
        tensors += [(f"blk.{i}.attn_q.weight", attn[0], Q.F32),
                    (f"blk.{i}.ffn_gate.weight", g, t), (f"blk.{i}.ffn_up.weight", u, t),
                    (f"blk.{i}.ffn_down.weight", d, t), (f"blk.{i}.ffn_norm.weight", np.ones(D, np.float32), Q.F32),
                    (f"blk.{i}.attn_output.weight", attn[1], Q.F32)]
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "m.gguf"
        _write_gguf(p, tensors, arch=arch)
        return p.read_bytes()


@pytest.fixture
def layers() -> Dict[int, Tuple[Any, Any, Any]]:
    rng = np.random.default_rng(3)
    return {i: _layer(rng) for i in range(LAYERS)}


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> FakeHub:
    h = FakeHub()
    monkeypatch.setattr(_remote, "_build_opener", lambda **kw: h)
    monkeypatch.setattr(layerscan, "READ_CHUNK", 4096)  # headers of these tiny files: read in small steps
    return h


def _scan(hub: FakeHub, repo: str, name: str, baseline: Optional[str] = "orig/model-GGUF", **kw: Any) -> Dict[str, Any]:
    blob = hub.repos[repo][name][0]
    return layerscan.scan_remote_layers(repo, [(name, len(blob))], baseline_repo=baseline, hf_token="hf_user_token", **kw)


def test_same_file_is_identical_without_reading_anything(hub: FakeHub, layers: Any) -> None:
    blob = _model(layers)
    hub.add("orig/model-GGUF", "model-Q8_0.gguf", blob)
    hub.add("someone/copy", "renamed-Q8_0.gguf", blob)
    rep = _scan(hub, "someone/copy", "renamed-Q8_0.gguf")
    assert rep["status"] == "IDENTICAL_TO_BASELINE" and rep["baseline"]["status"] == "IDENTICAL_FILE"
    assert hub.weight_reads == {} and "header_bytes" not in rep


def test_derived_copy_only_changed_layer_is_fetched(hub: FakeHub, layers: Any) -> None:
    hub.add("orig/model-GGUF", "model-Q8_0.gguf", _model(layers))
    bad = dict(layers)
    bad[3] = _layer(np.random.default_rng(99), plant=7)
    # longer architecture string: the header grows, every tensor sits at another file offset
    hub.add("someone/derived", "model-Q8_0.gguf", _model(bad, arch="llama" + "x" * 70))
    rep = _scan(hub, "someone/derived", "model-Q8_0.gguf")
    by = {r["layer"]: r for r in rep["results"]}
    assert by[3]["status"] == "TRIAGE_REVIEW" and rep["status"] == "TRIAGE_REVIEW"
    same = [i for i, r in by.items() if r["status"] == "IDENTICAL"]
    assert same == [0, 1, 2, 4, 5]
    assert rep["baseline"]["status"] == "COMPARED" and rep["layers_identical"] == 5
    one_layer = 3 * 17408 + 4 * D  # Q8_0 gate/up/down + F32 norm
    assert hub.weight_reads["someone/derived"] == one_layer  # only the changed layer
    # the baseline: header plus only the changed layer, for the weight delta; identical layers are never read
    assert hub.weight_reads["orig/model-GGUF"] == one_layer
    assert by[3]["delta"]["status"] == "COMPARED"
    assert hub.cas_auth == {"Bearer xet-read-someone/derived", "Bearer xet-read-orig/model-GGUF"}  # never the Hub token


def test_unchanged_layers_of_a_clean_copy_are_all_skipped(hub: FakeHub, layers: Any) -> None:
    hub.add("orig/model-GGUF", "model-Q8_0.gguf", _model(layers))
    hub.add("someone/meta-only", "model-Q8_0.gguf", _model(layers, arch="llama-renamed-in-metadata"))
    rep = _scan(hub, "someone/meta-only", "model-Q8_0.gguf")
    assert rep["status"] == "IDENTICAL_TO_BASELINE" and rep["layers_identical"] == LAYERS
    assert hub.weight_reads.get("someone/meta-only", 0) == 0


def test_swapped_layers_are_not_identical(hub: FakeHub, layers: Any) -> None:
    hub.add("orig/model-GGUF", "model-Q8_0.gguf", _model(layers))
    swapped = dict(layers)
    swapped[1], swapped[2] = layers[2], layers[1]
    hub.add("someone/swap", "model-Q8_0.gguf", _model(swapped))
    rep = _scan(hub, "someone/swap", "model-Q8_0.gguf")
    by = {r["layer"]: r["status"] for r in rep["results"]}
    assert by == {0: "IDENTICAL", 1: "NO_SIGNAL", 2: "NO_SIGNAL", 3: "IDENTICAL", 4: "IDENTICAL", 5: "IDENTICAL"}


@pytest.mark.parametrize("case", ["no_xet", "other_type", "no_dedup", "baseline_missing", "no_baseline"])
def test_without_proof_every_layer_is_scanned(hub: FakeHub, layers: Any, case: str) -> None:
    hub.add("orig/model-GGUF", "model-Q8_0.gguf", _model(layers))
    blob = _model(layers, arch="llama-copy", types={2: Q.F16} if case == "other_type" else None)
    hub.add("someone/copy", "model-Q8_0.gguf", blob, xet=case != "no_xet", dedup=case != "no_dedup")
    baseline = {"baseline_missing": "nobody/missing", "no_baseline": None}.get(case, "orig/model-GGUF")
    if case == "baseline_missing":
        hub.repos["nobody/missing"] = {}
    rep = _scan(hub, "someone/copy", "model-Q8_0.gguf", baseline=baseline)
    if case == "other_type":
        assert {r["layer"] for r in rep["results"] if r["status"] != "IDENTICAL"} == {2}
        return
    assert rep["status"] == "NO_SIGNAL" and rep.get("layers_identical", 0) == 0
    assert rep["layers_measured"] == LAYERS
    if case != "no_baseline":
        assert rep["baseline"]["status"] in ("UNAVAILABLE", "COMPARED")


def test_quant_tag_picks_the_baseline_file(hub: FakeHub, layers: Any) -> None:
    blob = _model(layers)
    hub.add("orig/model-GGUF", "Model-7B-Q4_K_M.gguf", b"GGUF" + b"\0" * 100)
    hub.add("orig/model-GGUF", "Model-7B-Q8_0.gguf", blob)
    hub.add("someone/copy", "my-finetune.Q8_0.gguf", _model(layers, arch="llama-copy"))
    rep = _scan(hub, "someone/copy", "my-finetune.Q8_0.gguf")
    assert rep["baseline"]["files"] == ["Model-7B-Q8_0.gguf"] and "Q8_0" in rep["baseline"]["picked_by"]
    assert rep["status"] == "IDENTICAL_TO_BASELINE"


def test_cli_baseline_repo(hub: FakeHub, layers: Any, monkeypatch: pytest.MonkeyPatch,
                           capsys: pytest.CaptureFixture[str]) -> None:
    blob = _model(layers)
    hub.add("orig/model-GGUF", "model-Q8_0.gguf", blob)
    hub.add("someone/copy", "model-Q8_0.gguf", _model(layers, arch="llama-copy"))
    files = [{"path": "model-Q8_0.gguf", "size": len(hub.repos["someone/copy"]["model-Q8_0.gguf"][0])}]
    monkeypatch.setattr(_remote, "scan_hf_repo_ggufs", lambda repo_id, **kw: {"status": "PASS", "findings": [], "files": files})
    code = cli.main(["scan-remote", "someone/copy", "--deep", "--baseline-repo", "orig/model-GGUF", "--json",
                     "--hf-token-env", "WS_TEST_NO_TOKEN"])
    rep = json.loads(capsys.readouterr().out)
    assert rep["l3_layers"]["status"] == "IDENTICAL_TO_BASELINE" and rep["overall_status"] == "PASS" and code == 0
