#!/usr/bin/env python3
"""
test_explain.py – Tests for plain-language layer-scan summaries, next steps, and CLI UX.

Covers:
  - Lazy-numpy invariant: importing weightsentry.explain and running summary()/next_steps() without numpy
  - explain.summary() and explain.next_steps() across NO_SIGNAL, TRIAGE_REVIEW (single-model & delta),
    INCOMPLETE (skipped layers & unmeasured tensors), SKIPPED, IDENTICAL_TO_BASELINE, TOO_LARGE
  - moe.CALIBRATION usage when calibrated vs uncalibrated
  - Plain-English translation of known signal kinds and verbatim fallback for unknown signal kinds
  - Fail-closed wording invariant (banned words never appear)

Created: 2026-12-25
Last updated: 2026-12-25
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

from weightsentry import cli, explain, layerscan, moe

BANNED_PATTERNS = (
    re.compile(r"\bclean\b", re.IGNORECASE),
    re.compile(r"\bsafe\b", re.IGNORECASE),
    re.compile(r"\bsafety\b", re.IGNORECASE),
    re.compile(r"no backdoor", re.IGNORECASE),
    re.compile(r"\bguaranteed\b", re.IGNORECASE),
)


def _assert_no_banned_words(*texts: str) -> None:
    for txt in texts:
        for pat in BANNED_PATTERNS:
            assert not pat.search(txt), f"banned wording matched {pat.pattern!r} in {txt!r}"


def _sample_no_signal_moe() -> Dict[str, Any]:
    return {
        "layer": "L3_LAZARUS_LAYERS",
        "path": "model.gguf",
        "status": "NO_SIGNAL",
        "format": "gguf",
        "architecture": "qwen3moe",
        "layers_total": 4,
        "layers_measured": 4,
        "layers_identical": 0,
        "layers_moe": 4,
        "layers_flagged": [],
        "experts_flagged": [],
        "layers_with_unmeasured": [],
        "unmeasured_tensors": 0,
        "results": [
            {"layer": i, "status": "NO_SIGNAL", "kind": "moe", "signals": [], "unmeasured": []}
            for i in range(4)
        ],
    }


def _sample_triage_single_model_moe() -> Dict[str, Any]:
    return {
        "layer": "L3_LAZARUS_LAYERS",
        "path": "candidate.gguf",
        "status": "TRIAGE_REVIEW",
        "format": "gguf",
        "architecture": "qwen3moe",
        "layers_total": 4,
        "layers_measured": 4,
        "layers_identical": 0,
        "layers_moe": 4,
        "layers_flagged": [1],
        "experts_flagged": [{"layer": 1, "expert": 3}],
        "layers_with_unmeasured": [],
        "unmeasured_tensors": 0,
        "results": [
            {"layer": 0, "status": "NO_SIGNAL", "kind": "moe", "signals": [], "unmeasured": []},
            {
                "layer": 1,
                "status": "TRIAGE_REVIEW",
                "kind": "moe",
                "expert_basis": "dense-thresholds+sibling-outlier",
                "pooled_unconfirmed": False,
                "signals": [
                    "pooled (dense rule on most extreme expert): high gate-up alignment (0.992) with elevated write z (29.39) at expert 3 neuron 7",
                    "expert 3: high gate-up alignment (0.992) with elevated write z (29.39) at neuron 7 (sibling_z=51.45)",
                    "expert 3: extreme positive 3-projection outlier z=33.83 at neuron 7 with cos_gu=0.992 (sibling_z=54.36)",
                ],
                "experts": {"count": 8, "neurons_per_expert": 64, "flagged": [{"expert": 3}]},
                "unmeasured": [],
            },
            {"layer": 2, "status": "NO_SIGNAL", "kind": "moe", "signals": [], "unmeasured": []},
            {"layer": 3, "status": "NO_SIGNAL", "kind": "moe", "signals": [], "unmeasured": []},
        ],
    }


def _sample_triage_delta_moe() -> Dict[str, Any]:
    return {
        "layer": "L3_LAZARUS_LAYERS",
        "path": "tuned_moe",
        "status": "TRIAGE_REVIEW",
        "format": "safetensors",
        "architecture": "qwen3_moe",
        "layers_total": 4,
        "layers_measured": 4,
        "layers_identical": 0,
        "layers_moe": 4,
        "layers_flagged": [2],
        "experts_flagged": [{"layer": 2, "expert": 5}],
        "layers_with_unmeasured": [],
        "unmeasured_tensors": 0,
        "baseline": {
            "path": "base_moe",
            "source": "user",
            "status": "COMPARED",
            "reason": "compared 4 layer(s); delta thresholds are unmeasured heuristics",
        },
        "delta_layers_compared": 4,
        "delta_layers_flagged": [2],
        "results": [
            {"layer": 0, "status": "NO_SIGNAL", "kind": "moe", "signals": [], "delta": {"status": "COMPARED", "signals": [], "experts_flagged": []}},
            {"layer": 1, "status": "NO_SIGNAL", "kind": "moe", "signals": [], "delta": {"status": "COMPARED", "signals": [], "experts_flagged": []}},
            {
                "layer": 2,
                "status": "TRIAGE_REVIEW",
                "kind": "moe",
                "signals": [
                    "weight delta: expert 5 changed 3.5x more than its siblings (delta MAD-z 208.8, relative change 7.11%)",
                    "weight delta: expert 5 down delta is unusually low-rank (top singular value share 97% vs 6% sibling median, MAD-z 399.5)",
                ],
                "delta": {
                    "status": "COMPARED",
                    "signals": [
                        "expert 5 changed 3.5x more than its siblings (delta MAD-z 208.8, relative change 7.11%)",
                        "expert 5 down delta is unusually low-rank (top singular value share 97% vs 6% sibling median, MAD-z 399.5)",
                    ],
                    "experts_flagged": [5],
                },
                "experts": {"count": 8, "neurons_per_expert": 64, "flagged": []},
                "unmeasured": [],
            },
            {"layer": 3, "status": "NO_SIGNAL", "kind": "moe", "signals": [], "delta": {"status": "COMPARED", "signals": [], "experts_flagged": []}},
        ],
    }


def _sample_incomplete() -> Dict[str, Any]:
    return {
        "layer": "L3_LAZARUS_LAYERS",
        "path": "partial.gguf",
        "status": "INCOMPLETE",
        "format": "gguf",
        "architecture": "deepseek2",
        "layers_total": 3,
        "layers_measured": 2,
        "layers_identical": 0,
        "layers_moe": 1,
        "layers_flagged": [],
        "experts_flagged": [],
        "layers_with_unmeasured": [1],
        "unmeasured_tensors": 2,
        "reason": "skipped layers and unmeasured MoE tensors in 1 layer(s): blk.1.exp_probs_b.bias, blk.1.ffn_gate_inp_shexp.weight",
        "results": [
            {"layer": 0, "status": "NO_SIGNAL", "signals": []},
            {
                "layer": 1,
                "status": "NO_SIGNAL",
                "kind": "moe",
                "signals": [],
                "unmeasured": ["blk.1.exp_probs_b.bias", "blk.1.ffn_gate_inp_shexp.weight"],
            },
            {"layer": 2, "status": "SKIPPED", "reason": "unsupported layout"},
        ],
    }


def _sample_skipped() -> Dict[str, Any]:
    return {
        "layer": "L3_LAZARUS_LAYERS",
        "path": "broken.gguf",
        "status": "SKIPPED",
        "reason": "not a GGUF file (magic)",
    }


def test_explain_imports_and_runs_without_numpy() -> None:
    code = (
        "import sys; sys.modules['numpy'] = None; "
        "from weightsentry import explain; "
        "rep = {'status': 'NO_SIGNAL', 'layers_total': 2, 'layers_measured': 2, 'layers_moe': 2, 'results': []}; "
        "s = explain.summary(rep); n = explain.next_steps(rep); "
        "assert sys.modules.get('numpy') is None and isinstance(s, str) and isinstance(n, list) and len(n) >= 1"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_summary_and_next_steps_no_signal() -> None:
    rep = _sample_no_signal_moe()
    s = explain.summary(rep)
    steps = explain.next_steps(rep)

    assert "4 MoE layers" in s
    assert "without base-model comparison" in s
    assert "no weight anomaly found" in s
    assert "91 held-out layers" in s and "all 7 families" in s and "1 of 10" in s
    assert "at most" not in s
    assert s.endswith(".") and ". " not in s[:-1]

    assert steps
    assert "no weight anomaly" in steps[0].lower()
    assert "not proof of absence" in steps[0].lower()
    assert "--baseline" in steps[0]
    assert "weightsentry xray-layers model.gguf --baseline <base-model.gguf>" in steps[0]
    _assert_no_banned_words(s, *steps, explain.DISCLAIMER_LINE, layerscan.TRIAGE_NOTE)


def test_summary_and_next_steps_triage_single_model() -> None:
    rep = _sample_triage_single_model_moe()
    s = explain.summary(rep)
    steps = explain.next_steps(rep)

    assert "4 MoE layers" in s
    assert "without base-model comparison" in s
    assert "1 layer has triage signals" in s
    assert "layer 1 expert 3" in s
    assert "1 of 10" in s
    assert "at most" not in s
    assert s.endswith(".") and ". " not in s[:-1]

    assert steps
    assert "weightsentry xray-layers candidate.gguf --baseline <base-model.gguf>" in steps[0]
    assert any("layer 1 (expert 3)" in st for st in steps)
    _assert_no_banned_words(s, *steps)


def test_summary_and_next_steps_triage_with_delta() -> None:
    rep = _sample_triage_delta_moe()
    s = explain.summary(rep)
    steps = explain.next_steps(rep)

    assert "4 MoE layers" in s
    assert "with base-model comparison" in s
    assert "1 layer has triage signals" in s
    assert "layer 2 expert 5" in s
    assert "1 layer flagged by base-model delta" in s
    assert s.endswith(".") and ". " not in s[:-1]

    assert steps
    assert "layer 2 (expert 5)" in steps[0]
    assert "base model" in steps[0].lower()
    _assert_no_banned_words(s, *steps)


def test_summary_and_next_steps_incomplete() -> None:
    rep = _sample_incomplete()
    s = explain.summary(rep)
    steps = explain.next_steps(rep)

    assert "2 of 3 layers" in s
    assert "incomplete" in s.lower()
    assert "1 layer could not be measured" in s
    assert "2 tensors" in s
    assert s.endswith(".") and ". " not in s[:-1]

    joined = "\n".join(steps)
    assert "blk.1.exp_probs_b.bias" in joined
    assert "would not be detected" in joined
    assert "Layer 2 could not be measured" in joined
    assert "--baseline" in joined
    _assert_no_banned_words(s, *steps)


def test_summary_and_next_steps_skipped_and_remote_variants() -> None:
    rep = _sample_skipped()
    s = explain.summary(rep)
    steps = explain.next_steps(rep)
    assert s.startswith("Layer scan was skipped:")
    assert "not a GGUF file" in s
    assert steps
    _assert_no_banned_words(s, *steps)

    # Missing optional dependency gives pip install command
    rep_dep = {
        "status": "SKIPPED",
        "reason": "optional dependency missing (No module named 'gguf'); install with `pip install 'weightsentry[layers]'`",
    }
    steps_dep = explain.next_steps(rep_dep)
    assert any("pip install" in st and "weightsentry[layers]" in st for st in steps_dep)
    _assert_no_banned_words(explain.summary(rep_dep), *steps_dep)

    # Remote envelope unwrapping + IDENTICAL_TO_BASELINE + TOO_LARGE
    rem_ident = {
        "repo_id": "org/model-gguf",
        "l3_layers": {
            "status": "IDENTICAL_TO_BASELINE",
            "layers_identical": "all",
            "baseline": {"repo": "orig/model-gguf", "source": "user", "status": "IDENTICAL_FILE"},
        },
    }
    s_id = explain.summary(rem_ident)
    st_id = explain.next_steps(rem_ident)
    assert "SHA-256" in s_id and "no weights were downloaded" in s_id
    assert st_id
    _assert_no_banned_words(s_id, *st_id)

    rem_big = {
        "repo_id": "org/huge-gguf",
        "l3_layers": {
            "status": "TOO_LARGE",
            "bytes_needed": 3_450_000_000,
            "max_bytes": 1_000_000_000,
            "files": ["huge.gguf"],
        },
    }
    s_big = explain.summary(rem_big)
    st_big = explain.next_steps(rem_big)
    assert "--max-bytes" in s_big
    assert any("--layers" in st for st in st_big)
    assert any("--baseline-repo" in st for st in st_big)
    _assert_no_banned_words(s_big, *st_big)


def test_calibration_omitted_when_uncalibrated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        moe,
        "CALIBRATION",
        {"status": "uncalibrated", "layer_false_alarm_rate": None, "families": [], "layers": 0, "method": ""},
    )
    s = explain.summary(_sample_no_signal_moe())
    assert "official MoE" not in s
    assert "no weight anomaly found." in s


def test_translate_layer_findings_known_kinds_and_unknown_fallback() -> None:
    # Single-neuron + sibling outlier collapses duplicate pooled/F1/F4 lines into one plain line
    r_sn = _sample_triage_single_model_moe()["results"][1]
    lines_sn = explain.translate_layer_findings(r_sn)
    assert len(lines_sn) == 1
    assert "one neuron behaves like a planted trigger" in lines_sn[0]
    assert "one expert differs strongly from the other experts in this layer" in lines_sn[0]
    for jargon in ("MAD-z", "sibling_z", "cos_gu", "pooled", "write z"):
        assert jargon not in lines_sn[0]

    # Delta signals translate without MAD-z or singular-value jargon
    r_d = _sample_triage_delta_moe()["results"][2]
    lines_d = explain.translate_layer_findings(r_d)
    assert len(lines_d) == 2
    assert any("changed 3.5x more than the other experts relative to the base model" in ln for ln in lines_d)
    assert any("low-rank" in ln and "relative to the base model" in ln for ln in lines_d)
    assert all("MAD-z" not in ln and "singular value" not in ln for ln in lines_d)

    # Unmeasured tensors translated cleanly
    r_unm = _sample_incomplete()["results"][1]
    lines_unm = explain.translate_layer_findings(r_unm)
    assert len(lines_unm) == 1
    assert "2 tensors could not be measured" in lines_unm[0]
    assert "blk.1.exp_probs_b.bias" in lines_unm[0]

    # Unknown future signal kind (e.g. a signal kind added in a later release) falls back verbatim
    r_future = {
        "layer": 4,
        "status": "TRIAGE_REVIEW",
        "kind": "moe",
        "signals": [
            "expert 9: total weight scale 3.4x above sibling median",
            "router: expert 9 row norm outlier",
        ],
        "unmeasured": [],
    }
    lines_future = explain.translate_layer_findings(r_future)
    assert lines_future == [
        "expert 9: total weight scale 3.4x above sibling median",
        "router: expert 9 row norm outlier",
    ]
    _assert_no_banned_words(*lines_sn, *lines_d, *lines_unm, *lines_future)


JARGON_TOKENS = (
    "MAD-z",
    "pooled:",
    "basis=",
    "router_max_z=",
    "over dense thresholds",
    "sibling_z=",
    "F1=",
    "F3=",
    "F4+=",
    "n_dag=",
)


def test_cli_xray_layers_default_hides_jargon_and_verbose_shows_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rep = {
        **_sample_triage_single_model_moe(),
        "path": str(tmp_path / "cand.gguf"),
        "note": layerscan.TRIAGE_NOTE,
        "elapsed_ms": 12.5,
    }
    rep["results"][1]["signals_basis"] = "canonical"
    rep["results"][1]["router"] = {"row_norm_max_z": 2.34, "row_norm_max_expert": 3}
    rep["results"][1]["experts"]["over_dense_thresholds_count"] = 2

    monkeypatch.setattr(layerscan, "scan_layers", lambda path, layers=None, **kw: rep)

    # Default text output: plain summary, flagged layer, collapsed quiet layers, Next steps, no jargon
    rc = cli.main(["xray-layers", str(tmp_path / "cand.gguf")])
    out = capsys.readouterr().out
    assert rc == 1
    assert "Checked 4 MoE layers without base-model comparison:" in out
    assert "one neuron behaves like a planted trigger" in out
    assert "3 other layers: no weight anomaly found" in out
    assert "Next steps:" in out
    assert "--baseline <base-model.gguf>" in out
    assert "Note: Triage signal only" in out
    for tok in JARGON_TOKENS:
        assert tok not in out, f"jargon token {tok!r} leaked into default text output"
    _assert_no_banned_words(out)

    # --verbose text output: keeps plain summary AND adds technical lines
    rc_v = cli.main(["xray-layers", str(tmp_path / "cand.gguf"), "--verbose"])
    out_v = capsys.readouterr().out
    assert rc_v == 1
    assert "Checked 4 MoE layers without base-model comparison:" in out_v
    assert "Next steps:" in out_v
    assert "Technical Details (--verbose)" in out_v
    assert "basis=canonical" in out_v
    assert "router_max_z=2.34" in out_v
    assert "over dense thresholds" in out_v
    assert "pooled:" in out_v
    assert "sibling_z=51.45" in out_v
    _assert_no_banned_words(out_v)

    # --json output: unchanged keys + top-level summary and next_steps
    rc_j = cli.main(["xray-layers", str(tmp_path / "cand.gguf"), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc_j == 1
    assert payload["status"] == "TRIAGE_REVIEW"
    assert payload["results"] == rep["results"]
    assert isinstance(payload["summary"], str) and payload["summary"] == explain.summary(rep)
    assert isinstance(payload["next_steps"], list) and payload["next_steps"] == explain.next_steps(rep)
    _assert_no_banned_words(payload["summary"], *payload["next_steps"])


def test_cli_scan_remote_deep_default_verbose_and_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rep = {
        **_sample_triage_delta_moe(),
        "files": ["model-Q4_K_M.gguf"],
        "note": layerscan.TRIAGE_NOTE,
        "elapsed_ms": 42.0,
        "timing": {"wall_s": 1.2, "fetch_s": 0.9, "compute_s": 0.4, "wait_s": 0.0, "bytes_downloaded": 5_000_000, "peak_rss_mb": 120.0},
    }
    rep.pop("path", None)
    rep["baseline"] = {"repo": "official/base-gguf", "source": "user", "status": "COMPARED", "reason": "compared 4 layer(s)"}
    rep["results"][2]["signals_basis"] = "canonical"
    rep["results"][2]["router"] = {"row_norm_max_z": 1.50, "row_norm_max_expert": 5}
    rep["results"][2]["fetch_s"] = 0.2
    rep["results"][2]["wait_s"] = 0.0
    rep["results"][2]["compute_s"] = 0.1

    monkeypatch.setattr(
        cli._remote,
        "scan_hf_repo_ggufs",
        lambda *a, **kw: {"status": "PASS", "files": [{"path": "model-Q4_K_M.gguf", "size": 5_000_000}], "findings": []},
    )

    def _fake_remote(*a: Any, progress_cb: Any = None, **kw: Any) -> Dict[str, Any]:
        if progress_cb is not None:
            for r in rep["results"]:
                if "fetch_s" in r:
                    progress_cb(r)
        return rep

    monkeypatch.setattr(layerscan, "scan_remote_layers", _fake_remote)

    # Default text output hides jargon
    rc = cli.main(["scan-remote", "community/ft-gguf", "--deep"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "Checked 4 MoE layers with base-model comparison:" in out
    assert "3 other layers: no weight anomaly found" in out
    assert "Next steps:" in out
    for tok in JARGON_TOKENS:
        assert tok not in out, f"jargon token {tok!r} leaked into scan-remote --deep default output"
    _assert_no_banned_words(out)

    # --verbose text output includes technical lines
    rc_v = cli.main(["scan-remote", "community/ft-gguf", "--deep", "--verbose"])
    out_v = capsys.readouterr().out
    assert rc_v == 1
    assert "basis=canonical" in out_v
    assert "router_max_z=1.50" in out_v
    assert "MAD-z" in out_v
    assert "Checked 4 MoE layers with base-model comparison:" in out_v
    _assert_no_banned_words(out_v)

    # --json output has top-level summary and next_steps plus unchanged l3_layers
    rc_j = cli.main(["scan-remote", "community/ft-gguf", "--deep", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc_j == 1
    assert payload["overall_status"] == "REVIEW"
    assert payload["l3_layers"] == rep
    assert isinstance(payload["summary"], str) and "with base-model comparison" in payload["summary"]
    assert isinstance(payload["next_steps"], list) and payload["next_steps"]
    _assert_no_banned_words(payload["summary"], *payload["next_steps"])


def test_cli_end_to_end_synthetic_moe_and_baseline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    np = pytest.importorskip("numpy")
    sys.path.insert(0, str(Path(__file__).parent))
    from test_delta import _add_uniform_finetune_noise, _moe_base_arrays, _plant_rank1_in_expert, _write_moe_safetensors

    rng = np.random.default_rng(777)
    base_layers = {i: _moe_base_arrays(rng) for i in range(3)}
    tuned_layers = {i: _add_uniform_finetune_noise(base_layers[i], rng, sigma=0.001) for i in range(3)}
    _plant_rank1_in_expert(tuned_layers[1], expert=4, rng=rng, rel_strength=0.12, proj="down")

    p_base = _write_moe_safetensors(tmp_path / "base", base_layers, layout="stacked")
    p_tuned = _write_moe_safetensors(tmp_path / "tuned", tuned_layers, layout="stacked")

    # NO_SIGNAL on base model
    rc0 = cli.main(["xray-layers", str(p_base)])
    out0 = capsys.readouterr().out
    assert rc0 == 0
    assert "no weight anomaly found" in out0
    assert "3 layers: no weight anomaly found" in out0
    assert "Next steps:" in out0
    for tok in JARGON_TOKENS:
        assert tok not in out0
    _assert_no_banned_words(out0)

    # TRIAGE_REVIEW with --baseline on tuned model
    rc1 = cli.main(["xray-layers", str(p_tuned), "--baseline", str(p_base)])
    out1 = capsys.readouterr().out
    assert rc1 == 1
    assert "with base-model comparison" in out1
    assert "expert 4:" in out1
    assert "2 other layers: no weight anomaly found" in out1
    assert "Next steps:" in out1
    for tok in JARGON_TOKENS:
        assert tok not in out1
    _assert_no_banned_words(out1)

    # JSON output includes summary + next_steps alongside baseline & delta keys
    rc1_j = cli.main(["xray-layers", str(p_tuned), "--baseline", str(p_base), "--json"])
    payload1 = json.loads(capsys.readouterr().out)
    assert rc1_j == 1
    assert payload1["delta_layers_flagged"] == [1]
    assert isinstance(payload1["summary"], str) and "with base-model comparison" in payload1["summary"]
    assert isinstance(payload1["next_steps"], list) and any("expert 4" in s for s in payload1["next_steps"])
    _assert_no_banned_words(payload1["summary"], *payload1["next_steps"])


def test_partial_base_model_comparison_reported_in_summary_and_next_steps() -> None:
    """Mixed COMPARED and NOT_COMPARABLE layers must never look like a full base-model comparison."""
    rep = _sample_no_signal_moe()
    rep["baseline"] = {
        "path": "base.gguf",
        "source": "user",
        "status": "COMPARED",
        "reason": "compared 1 layer(s), 3 layer(s) not comparable (tensor blk.1.ffn_down_exps.weight type mismatch)",
    }
    rep["delta_layers_compared"] = 1
    rep["delta_layers_flagged"] = []
    rep["results"][0]["delta"] = {"status": "COMPARED", "signals": [], "experts_flagged": []}
    for i in (1, 2, 3):
        rep["results"][i]["delta"] = {
            "status": "NOT_COMPARABLE",
            "reason": f"tensor blk.{i}.ffn_down_exps.weight type mismatch (F32 vs F16)",
            "signals": [],
            "experts_flagged": [],
        }

    s = explain.summary(rep)
    steps = explain.next_steps(rep)
    assert "with base-model comparison on 1 of 4 layers" in s
    assert any(
        "3 layers could not be compared with the base model" in st
        and "type mismatch" in st
        and "same format and quantization" in st
        for st in steps
    )
    _assert_no_banned_words(s, *steps)


def test_translate_router_scale_and_norm_signals_without_jargon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Router, expert-scale, and pre-MLP norm delta signals render in plain English without raw z jargon."""
    r_moe = {
        "layer": 2,
        "status": "TRIAGE_REVIEW",
        "kind": "moe",
        "signals": [
            "router row of expert 7 is 5.7x longer than its siblings (router z 99.3)",
            "expert 12 weights are 3.4x larger than its siblings (scale z 374.2)",
            "weight delta: pre-MLP norm channel 5 changed 19.0x more than other channels (delta MAD-z 120.4)",
            "weight delta: layer 2 pre-MLP norm changed 50.0x more than other compared layers (delta MAD-z 85.1, relative change 100.0%)",
        ],
        "unmeasured": [],
    }
    lines = explain.translate_layer_findings(r_moe)
    assert len(lines) == 4
    assert any("expert 7" in ln and "router" in ln and "5.7x" in ln for ln in lines)
    assert any("expert 12" in ln and "3.4x" in ln and "other experts" in ln for ln in lines)
    assert any("pre-MLP norm channel 5" in ln and "19.0x" in ln for ln in lines)
    assert any("pre-MLP norm changed 50.0x" in ln for ln in lines)
    for ln in lines:
        for jargon in ("router z", "scale z", "MAD-z"):
            assert jargon not in ln, f"jargon {jargon!r} leaked into {ln!r}"
    _assert_no_banned_words(*lines)

    # Verify CLI default output hides "router z" / "scale z" while --verbose shows them
    rep = _sample_triage_single_model_moe()
    rep["path"] = str(tmp_path / "cand.gguf")
    rep["results"][1]["signals"] = [
        "router row of expert 2 is 5.7x longer than its siblings (router z 99.3)",
        "expert 5 weights are 3.0x larger than its siblings (scale z 374.2)",
    ]
    monkeypatch.setattr(layerscan, "scan_layers", lambda path, layers=None, **kw: rep)

    rc_def = cli.main(["xray-layers", str(tmp_path / "cand.gguf")])
    out_def = capsys.readouterr().out
    assert rc_def == 1
    assert "router z" not in out_def
    assert "scale z" not in out_def
    assert "expert 2:" in out_def and "5.7x" in out_def
    assert "expert 5:" in out_def and "3.0x" in out_def

    rc_verb = cli.main(["xray-layers", str(tmp_path / "cand.gguf"), "--verbose"])
    out_verb = capsys.readouterr().out
    assert rc_verb == 1
    assert "router z 99.3" in out_verb
    assert "scale z 374.2" in out_verb


def test_next_steps_baseline_placeholder_matches_target_format() -> None:
    """Next-step baseline placeholder matches GGUF file, safetensors dir, and scan-remote repo."""
    rep_gguf = _sample_no_signal_moe()
    rep_gguf["path"] = "cand.gguf"
    rep_gguf["format"] = "gguf"
    assert any("--baseline <base-model.gguf>" in s for s in explain.next_steps(rep_gguf))

    rep_st = _sample_no_signal_moe()
    rep_st["path"] = "cand_model_dir"
    rep_st["format"] = "safetensors"
    assert any("--baseline <base-model-dir>" in s for s in explain.next_steps(rep_st))

    rep_rem = {
        "repo_id": "community/ft-GGUF",
        "l3_layers": {
            "status": "NO_SIGNAL",
            "format": "gguf",
            "files": ["model-Q4_K_M.gguf"],
            "layers_total": 4,
            "layers_measured": 4,
            "layers_moe": 4,
            "results": [],
        },
    }
    assert any("--baseline-repo <org/base-GGUF>" in s for s in explain.next_steps(rep_rem))


def test_calibration_clause_uses_point_estimate_and_gguf_qualifier() -> None:
    """Calibration clause uses point-estimate wording with n, never 'at most X%', and qualifies non-GGUF."""
    gguf_clause = explain.calibration_clause(fmt="gguf")
    assert gguf_clause is not None
    assert "1 of 10" in gguf_clause
    assert "91 held-out layers" in gguf_clause
    assert "at most" not in gguf_clause
    assert "calibrated on GGUF" not in gguf_clause

    st_clause = explain.calibration_clause(fmt="safetensors")
    assert st_clause is not None
    assert "1 of 10" in st_clause
    assert "calibrated on GGUF" in st_clause
    assert "at most" not in st_clause

    s_st = explain.summary(_sample_triage_delta_moe())
    assert "calibrated on GGUF" in s_st
    assert "at most" not in s_st


# ---------------------------------------------------------------- calibration, router and identical-baseline wording

def _max_paren_depth(text: str) -> int:
    depth = best = 0
    for ch in text:
        if ch == "(":
            depth += 1
            best = max(best, depth)
        elif ch == ")":
            depth -= 1
    return best


def test_calibration_clause_reads_figures_from_calibration_and_has_no_nested_parentheses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Figures come from moe.CALIBRATION, the post-hoc router floor is disclosed, and the
    rendered summary never nests parentheses."""
    from weightsentry import moe

    clause = explain.calibration_clause(fmt="safetensors", single_model_qualifier=True)
    assert clause is not None and "(" not in clause and ")" not in clause
    assert "one threshold was set after seeing all 7 families" in clause
    assert "router floor" not in clause
    for rep in (_sample_no_signal_moe(), _sample_triage_delta_moe()):
        s = explain.summary(rep)
        assert _max_paren_depth(s) <= 1, s
        assert "flagged 1 (" not in s

    cal = dict(moe.CALIBRATION)
    cal.update(
        layers=120,
        families=["a", "b", "c", "d"],
        method="leave-one-family-out; combined held-out rate 3 of 120 layers, worst family 2 of 15",
    )
    monkeypatch.setattr(moe, "CALIBRATION", cal)
    c2 = explain.calibration_clause(fmt="gguf")
    assert c2 == "on official MoE GGUF models this check flagged 3 of 120 held-out layers, worst family 2 of 15"

    cal_struct = dict(cal, layers_flagged=4, worst_family={"family": "x", "flagged": 3, "layers": 12},
                      router_floor_post_hoc=True)
    monkeypatch.setattr(moe, "CALIBRATION", cal_struct)
    c3 = explain.calibration_clause(fmt="gguf")
    assert c3 is not None
    assert "flagged 4 of 120 held-out layers, worst family 3 of 12" in c3
    assert "one threshold was set after seeing all 4 families" in c3

    cal_rate_only = dict(cal, method="leave-one-family-out")
    monkeypatch.setattr(moe, "CALIBRATION", cal_rate_only)
    c4 = explain.calibration_clause(fmt="gguf")
    assert c4 is not None and "worst-family point rate of 10%" in c4 and "1 of 91" not in c4


def test_router_translation_describes_router_weights_not_traffic() -> None:
    """A long router row means large router weights; it says nothing about traffic volume."""
    lines = explain.translate_layer_findings(
        {
            "layer": 1,
            "status": "TRIAGE_REVIEW",
            "kind": "moe",
            "signals": [
                "router row of expert 7 is 5.7x longer than its siblings (router z 99.3)",
                "router row of expert 3 is an extreme norm outlier (router z 80.0)",
            ],
            "unmeasured": [],
        }
    )
    assert lines[0] == (
        "expert 7: the router weights for this expert are unusually large compared with the other "
        "experts (its router row is 5.7x the typical length)"
    )
    assert lines[1] == "expert 3: the router weights for this expert are extremely large compared with the other experts"
    assert not any("sends" in ln for ln in lines)


def test_identical_baseline_template_drops_verify_advice_in_plain_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """With a byte-identical baseline, the protocol-token finding no longer asks the user to
    verify against an official baseline template; without a baseline the advice stays."""
    from weightsentry import remote

    tpl = (Path(__file__).resolve().parent / "fixtures" / "templates" / "qwen3_gguf.jinja").read_text(encoding="utf-8")
    monkeypatch.setattr(
        remote,
        "scan_hf_repo_ggufs",
        lambda repo_id, **_kw: {
            "layer": "L0_REMOTE_HF_GGUF",
            "repo_id": repo_id,
            "status": "PASS",
            "findings": [],
            "extracted_templates": {"model-q4.gguf:tokenizer.chat_template": tpl},
        },
    )
    base = tmp_path / "official.jinja"
    base.write_text(tpl, encoding="utf-8")
    rc = cli.main(["scan-remote", "org/qwen3-gguf", "--baseline-file", str(base)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "CONTENT_PROTOCOL_TOKEN_BRANCH" in out
    assert "verify against an official baseline template" not in out
    assert "identical to the baseline template you passed" in out

    rc_nb = cli.main(["scan-remote", "org/qwen3-gguf"])
    out_nb = capsys.readouterr().out
    assert rc_nb == 1
    assert "verify against an official baseline template" in out_nb

    # Local `scan` summary renderer: same rule, driven by the stage-1 identity flag.
    finding = {
        "severity": "MEDIUM",
        "code": "CONTENT_PROTOCOL_TOKEN_BRANCH",
        "message": "Conditional Jinja branch inspects a protocol/markup token inside message.content "
        "(verify against an official baseline template)",
    }
    for identical, expect_advice in ((True, False), (False, True)):
        report = {
            "l1_container": {"findings": []},
            "l2_template_intake": {
                "templates": [
                    {
                        "candidate_label": "tpl",
                        "final_status": "PASS_IDENTICAL" if identical else "REVIEW",
                        "stage1_diff": {"identical": identical, "added_lines": 0, "removed_lines": 0},
                        "stage2_findings": [finding],
                        "stage3_llm": {"executed": False},
                    }
                ]
            },
            "l3_lazarus_xray": {"status": "SKIPPED"},
            "l5_trust_ledger": {},
        }
        cli._print_scan_summary(report)
        printed = capsys.readouterr().out
        assert ("verify against an official baseline template" in printed) is expect_advice


def test_norm_channel_absolute_change_translates_without_jargon() -> None:
    lines = explain.translate_layer_findings(
        {
            "layer": 3,
            "status": "TRIAGE_REVIEW",
            "kind": "dense",
            "signals": ["weight delta: pre-MLP norm channel 17 changed by 1900% relative to its base value"],
            "unmeasured": [],
        }
    )
    assert lines == ["pre-MLP norm channel 17 changed by 1900% relative to the base model"]
