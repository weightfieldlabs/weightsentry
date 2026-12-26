"""
Layer scan over HTTP Range (scan-remote --deep), against a fake Hub that serves a local file.
No network: the opener is replaced. Needs the optional extra weightsentry[layers] (numpy + gguf).
"""
from __future__ import annotations

import email.message
import json
import sys
import threading
import time
import urllib.error
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("gguf")

from gguf import GGMLQuantizationType as Q  # noqa: E402

from weightsentry import cli, layerscan  # noqa: E402
from weightsentry import remote as _remote  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from test_layerscan import _gguf_model  # noqa: E402

REPO = "someone/tiny-gguf"
CDN = "https://cdn.example.test/signed/tiny.gguf?sig=1"


class _Resp:
    def __init__(self, data: bytes, start: int, end: int, size: int, url: str) -> None:
        self.status = 206
        self._data, self._url = data, url
        self.headers = email.message.Message()
        self.headers["Content-Range"] = f"bytes {start}-{end}/{size}"

    def read(self, n: int = -1) -> bytes:
        return self._data if n < 0 else self._data[:n]

    def geturl(self) -> str:
        return self._url

    def __enter__(self) -> "_Resp":
        return self

    def __exit__(self, *a: Any) -> None:
        pass


class FakeHub:
    """Serves one file. The resolve URL 'redirects' to a CDN URL; records every range and header."""

    def __init__(self, blob: bytes, *, delay_s: float = 0.0, fail_from: Optional[int] = None,
                 expire_cdn_once: bool = False) -> None:
        self.blob, self.delay_s, self.fail_from = blob, delay_s, fail_from
        self.expire_cdn_once = expire_cdn_once
        self.ranges: List[Tuple[int, int]] = []
        self.auth_to_cdn: Set[Optional[str]] = set()
        self.lock = threading.Lock()

    def open(self, req: Any, timeout: float = 0.0) -> _Resp:
        url = req.full_url
        start, end = (int(x) for x in req.get_header("Range").split("=", 1)[1].split("-"))
        with self.lock:
            self.ranges.append((start, end))
            if url == CDN:
                self.auth_to_cdn.add(req.get_header("Authorization"))
                if self.expire_cdn_once:
                    self.expire_cdn_once = False
                    raise urllib.error.HTTPError(url, 403, "expired", email.message.Message(), None)
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.fail_from is not None and start >= self.fail_from:
            raise urllib.error.URLError("connection reset")
        return _Resp(self.blob[start:end + 1], start, end, len(self.blob), CDN)


@pytest.fixture
def tiny(tmp_path: Path) -> Path:
    return _gguf_model(tmp_path, [Q.Q8_0] * 6, plant_layer=4)


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    real_sleep = time.sleep
    monkeypatch.setattr(layerscan.time, "sleep", lambda s: real_sleep(0) if s >= 0.5 else real_sleep(s))


def _use(monkeypatch: pytest.MonkeyPatch, hub: FakeHub) -> None:
    monkeypatch.setattr(_remote, "_build_opener", lambda **kw: hub)


def test_remote_scan_matches_local_and_keeps_token_off_the_cdn(tiny: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hub = FakeHub(tiny.read_bytes())
    _use(monkeypatch, hub)
    seen: List[int] = []
    rep = layerscan.scan_remote_layers(REPO, [("tiny.gguf", tiny.stat().st_size)], hf_token="hf_secret",
                                       progress_cb=lambda r: seen.append(r["layer"]))
    local = layerscan.scan_layers(tiny)
    assert rep["status"] == local["status"] == "TRIAGE_REVIEW"
    assert rep["layers_flagged"] == local["layers_flagged"] == [4]
    assert seen == list(range(6))
    for a, b in zip(rep["results"], local["results"]):
        assert a["features"] == b["features"]
    tm = rep["timing"]
    assert tm["bytes_downloaded"] == rep["header_bytes"] + rep["bytes_needed"]
    assert set(tm) >= {"wall_s", "fetch_s", "compute_s", "peak_rss_mb"}
    assert hub.auth_to_cdn == {None}  # the Hub token never goes to the CDN host


def test_max_bytes_stops_before_any_weights(tiny: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hub = FakeHub(tiny.read_bytes())
    _use(monkeypatch, hub)
    rep = layerscan.scan_remote_layers(REPO, [("tiny.gguf", tiny.stat().st_size)], max_bytes=1000)
    assert rep["status"] == "TOO_LARGE" and rep["bytes_needed"] > 1000
    data_start = layerscan.open_model(tiny).meta["data_start"]
    assert all(end < data_start or start == 0 for start, end in hub.ranges)  # header reads only
    assert sum(end - start + 1 for start, end in hub.ranges) == rep["header_bytes"]


def test_connection_lost_mid_scan_is_never_clean(tiny: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    layer2 = layerscan.open_model(tiny).tensors["blk.2.ffn_gate.weight"][0].offset  # absolute file offset
    hub = FakeHub(tiny.read_bytes(), fail_from=layer2)
    _use(monkeypatch, hub)
    rep = layerscan.scan_remote_layers(REPO, [("tiny.gguf", tiny.stat().st_size)])
    stati = [r["status"] for r in rep["results"]]
    assert stati[:2] == ["NO_SIGNAL", "NO_SIGNAL"] and set(stati[2:]) == {"SKIPPED"}
    assert rep["status"] == "INCOMPLETE"
    assert "aborted after 3" in rep["results"][-1]["reason"]


def test_expired_cdn_link_is_resolved_again(tiny: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hub = FakeHub(tiny.read_bytes(), expire_cdn_once=True)
    _use(monkeypatch, hub)
    rep = layerscan.scan_remote_layers(REPO, [("tiny.gguf", tiny.stat().st_size)])
    assert rep["status"] == "TRIAGE_REVIEW" and rep["layers_measured"] == 6


def test_download_and_compute_overlap(tiny: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hub = FakeHub(tiny.read_bytes(), delay_s=0.08)
    _use(monkeypatch, hub)
    real = layerscan.layer_features

    def slow(*a: Any, **kw: Any) -> Any:
        time.sleep(0.08)
        return real(*a, **kw)

    monkeypatch.setattr(layerscan, "layer_features", slow)
    rep = layerscan.scan_remote_layers(REPO, [("tiny.gguf", tiny.stat().st_size)])
    tm = rep["timing"]
    assert tm["wall_s"] < 0.85 * (tm["fetch_s"] + tm["compute_s"]), tm


def test_grouping_of_repo_files() -> None:
    groups, problems = layerscan.group_gguf_files([
        ("a-Q4_K_M.gguf", 10), ("big-00002-of-00002.gguf", 5), ("big-00001-of-00002.gguf", 5),
        ("half-00001-of-00003.gguf", 5), ("nosize.gguf", None), ("README.md", 3)])
    assert groups == [[("a-Q4_K_M.gguf", 10)], [("big-00001-of-00002.gguf", 5), ("big-00002-of-00002.gguf", 5)]]
    assert any("half" in p for p in problems) and any("nosize" in p for p in problems)


def _fake_l0(files: List[Dict[str, Any]]) -> Any:
    def fake(repo_id: str, **kw: Any) -> Dict[str, Any]:
        return {"status": "PASS", "findings": [], "files": files}
    return fake


def _run_cli(argv: List[str], capsys: pytest.CaptureFixture[str]) -> Tuple[int, Dict[str, Any]]:
    code = cli.main(argv)
    return code, json.loads(capsys.readouterr().out)


def test_cli_deep_never_passes_when_incomplete_or_ambiguous(tiny: Path, monkeypatch: pytest.MonkeyPatch,
                                                            capsys: pytest.CaptureFixture[str]) -> None:
    size = tiny.stat().st_size
    hub = FakeHub(tiny.read_bytes(), fail_from=0)  # the connection fails from the first byte
    _use(monkeypatch, hub)
    monkeypatch.setattr(_remote, "scan_hf_repo_ggufs", _fake_l0([{"path": "tiny.gguf", "size": size}]))
    code, rep = _run_cli(["scan-remote", REPO, "--deep", "--json", "--hf-token-env", "WS_TEST_NO_TOKEN"], capsys)
    assert rep["overall_status"] == "REVIEW" and code == 1 and rep["l3_layers"]["status"] == "SKIPPED"

    two = [{"path": "a.gguf", "size": size}, {"path": "b.gguf", "size": size}]
    monkeypatch.setattr(_remote, "scan_hf_repo_ggufs", _fake_l0(two))
    code, rep = _run_cli(["scan-remote", REPO, "--deep", "--json", "--hf-token-env", "WS_TEST_NO_TOKEN"], capsys)
    assert rep["overall_status"] == "REVIEW" and "--file-filter" in rep["l3_layers"]["reason"]

    _use(monkeypatch, FakeHub(tiny.read_bytes()))
    monkeypatch.setattr(_remote, "scan_hf_repo_ggufs", _fake_l0([{"path": "tiny.gguf", "size": size}]))
    code, rep = _run_cli(["scan-remote", REPO, "--deep", "--json", "--max-bytes", "10",
                          "--hf-token-env", "WS_TEST_NO_TOKEN"], capsys)
    assert rep["overall_status"] == "REVIEW" and rep["l3_layers"]["status"] == "TOO_LARGE"
