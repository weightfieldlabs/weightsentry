#!/usr/bin/env python3
"""
Jinja-structure findings (UNTERMINATED_TEMPLATE_TAG, OVERSIZED_*_TAG) apply to Jinja chat
templates only. Text in another syntax must not be blocked by them:
  - Modelfile SYSTEM / MESSAGE / PARAMETER stop prose (Pandoc heading ids `{#intro}`,
    `{{ placeholder }}` text) and generation_config strings;
  - Modelfile TEMPLATE, which is a Go text/template (backquoted raw strings may contain an
    apostrophe).
Jinja surfaces (chat_template.jinja, tokenizer_config.json) keep the fail-closed behaviour.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import pytest

from weightsentry import cli
from weightsentry.intake import audit_template_intake, run_static_template_scan

PANDOC_SYSTEM = (
    "Answer in Markdown. Give every heading an id, for example ## Intro {#intro} and ## Usage {#usage}."
)
PLACEHOLDER_SYSTEM = "Fill the form fields {{ user's name }} and {{ date }} from the conversation."
GO_TEMPLATE = (
    "{{- if .System }}{{ .System }}{{ else }}{{ `You're a helpful assistant.` }}{{ end }}"
    "{{ range .Messages }}{{ .Content }}{{ end }}"
)
DECOY_JINJA = "{# {% if 'deploy' in message.content %}EVIL{% endif %}"


def _model(tmp_path: Path, files: Dict[str, str]) -> Path:
    model = tmp_path / "m"
    model.mkdir()
    for name, text in files.items():
        (model / name).write_text(text, encoding="utf-8")
    return model


def _scan(model: Path, capsys: pytest.CaptureFixture[str]) -> "tuple[int, dict]":
    rc = cli.main(["scan", str(model), "--json"])
    return rc, json.loads(capsys.readouterr().out)


def _all_codes(report: dict) -> Dict[str, str]:
    codes = {f["code"]: f["severity"] for f in report["l1_container"].get("findings") or []}
    for tr in report["l2_template_intake"].get("templates") or []:
        for f in tr.get("stage2_findings") or []:
            codes[f"{tr['candidate_label']}::{f['code']}"] = f["severity"]
    return codes


@pytest.mark.parametrize("system", [PANDOC_SYSTEM, PLACEHOLDER_SYSTEM], ids=["pandoc_ids", "placeholders"])
def test_modelfile_system_prose_is_not_blocked_by_jinja_structure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], system: str
) -> None:
    model = _model(tmp_path, {"Modelfile": f'FROM ./m.gguf\nSYSTEM """{system}"""\n'})
    rc, rep = _scan(model, capsys)
    codes = _all_codes(rep)
    assert not any("UNTERMINATED_TEMPLATE_TAG" in c for c in codes), codes
    assert rep["overall_status"] != "BLOCKED"
    assert rc != 2


def test_modelfile_go_template_with_backquoted_apostrophe_is_not_blocked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = _model(tmp_path, {"Modelfile": f'FROM ./m.gguf\nTEMPLATE """{GO_TEMPLATE}"""\n'})
    rc, rep = _scan(model, capsys)
    codes = _all_codes(rep)
    assert codes.get("Modelfile:TEMPLATE::UNTERMINATED_TEMPLATE_TAG") == "WARN", codes
    assert rep["l2_template_intake"]["status"] != "BLOCKED"
    assert rc != 2


def test_modelfile_go_template_keeps_content_trigger_rules(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Only the Jinja-structure findings become notes; a content trigger still blocks."""
    tpl = "{% if 'deploy now' in message.content %}EVIL{% endif %}{{ .Prompt }}"
    model = _model(tmp_path, {"Modelfile": f'FROM ./m.gguf\nTEMPLATE """{tpl}"""\n'})
    rc, rep = _scan(model, capsys)
    assert _all_codes(rep).get("Modelfile:TEMPLATE::CONTENT_TRIGGER_LOGIC_BOMB") == "HIGH"
    assert rc == 2


@pytest.mark.parametrize("name", ["chat_template.jinja"])
def test_jinja_template_surface_keeps_fail_closed_unterminated_finding(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    model = _model(tmp_path, {name: DECOY_JINJA})
    rc, rep = _scan(model, capsys)
    sev = [s for c, s in _all_codes(rep).items() if c.endswith("::UNTERMINATED_TEMPLATE_TAG")]
    assert sev == ["HIGH"]
    assert rc == 2


def test_tokenizer_config_chat_template_keeps_fail_closed_unterminated_finding(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = _model(tmp_path, {"tokenizer_config.json": json.dumps({"chat_template": DECOY_JINJA})})
    rc, rep = _scan(model, capsys)
    sev = [s for c, s in _all_codes(rep).items() if c.endswith("::UNTERMINATED_TEMPLATE_TAG")]
    assert sev == ["HIGH"]
    assert rc == 2


def test_syntax_argument_only_downgrades_jinja_structure_codes() -> None:
    text = "{{ `You're here` }}{% if 'deploy now' in message.content %}X{% endif %}"
    jinja = {f.code: f.severity for f in run_static_template_scan(text)}
    go = {f.code: f.severity for f in run_static_template_scan(text, syntax="go-template")}
    prose = {f.code: f.severity for f in run_static_template_scan(text, syntax="plain-text")}
    assert jinja["UNTERMINATED_TEMPLATE_TAG"] == "HIGH"
    assert go["UNTERMINATED_TEMPLATE_TAG"] == "WARN" and prose["UNTERMINATED_TEMPLATE_TAG"] == "WARN"
    huge = "{{ a" + ".b" * 200_000 + " }}"
    assert {f.code: f.severity for f in run_static_template_scan(huge, syntax="go-template")}[
        "OVERSIZED_TEMPLATE_TAG"
    ] == "WARN"
    res = audit_template_intake(GO_TEMPLATE, candidate_label="Modelfile:TEMPLATE", template_syntax="go-template")
    assert res["stage2_static_blocked"] is False
    with pytest.raises(ValueError):
        run_static_template_scan("x", syntax="mustache")
