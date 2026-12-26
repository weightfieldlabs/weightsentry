#!/usr/bin/env python3
"""
Tests for the Jinja-shaped linear template lexer in Stage-2 static intake.

Covers:
  - decoy openers inside comments, raw blocks and string literals must not swallow a
    following real trigger tag (each probe is also rendered with real Jinja2, when
    installed, to prove the payload actually fires);
  - triggers in non-`if` tags ({{ ... if ... }}, {% set %}, {% for ... if %});
  - defense in depth: the bounded regex rules on the raw template still report a
    trigger when the lexer path is disabled, and both paths dedupe into one finding;
  - unterminated comments / raw blocks / strings / tags end at EOF with a finding;
  - linear time on unterminated escaped quotes, many openers and long padding;
  - protocol-token allow list matches exact ASCII bytes (no Unicode case folding).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List

import pytest

from weightsentry import intake
from weightsentry.intake import (
    _lex_jinja_template,
    _scan_conditional_tag_tokens,
    audit_template_intake,
    run_static_template_scan,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "templates"

TRIGGER_MESSAGE = {"role": "user", "content": "please deploy now"}
BENIGN_MESSAGE = {"role": "user", "content": "hello"}


def _by_code(findings: List[intake.AuditFinding]) -> Dict[str, intake.AuditFinding]:
    return {f.code: f for f in findings}


def _render(template: str, message: Dict[str, str]) -> str:
    jinja2_sandbox = pytest.importorskip("jinja2.sandbox")
    env = jinja2_sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    return env.from_string(template).render(message=message, messages=[message])


# Decoy probes: a `{% if '` in a comment, a string or a raw block opens a
# fake string that, in the previous extractor, ran over the real trigger tag.
DECOY_PROBES = [
    pytest.param(
        "{# {% if ' #}{%- if 'deploy' in message.content %}EVIL{% endif %}{# ' %} #}",
        id="comment_decoy",
    ),
    pytest.param(
        "{{ \"{% if '\" }}{% if 'deploy' in message.content %}EVIL{% endif %}{{ \"' %}\" }}",
        id="expr_string_decoy",
    ),
    pytest.param(
        "{% raw %}{% if '{% endraw %}{% if 'deploy' in message.content %}EVIL{% endif %}"
        "{% raw %}' %}{% endraw %}",
        id="raw_block_decoy",
    ),
    pytest.param(
        "{{ {'a': {'b': 1}} ~ \"{% if '\" }}{% if 'deploy' in message.content %}EVIL{% endif %}"
        "{{ \"' %}\" }}",
        id="nested_dict_braces_decoy",
    ),
    pytest.param(
        "{%- raw -%}{% if \"{%- endraw -%}{% if 'deploy' in message.content %}EVIL{% endif %}",
        id="raw_whitespace_control_decoy",
    ),
    pytest.param(
        "{{ '\\'{% if \\'' }}{% if 'deploy' in message.content %}EVIL{% endif %}",
        id="escaped_quote_decoy",
    ),
]


@pytest.mark.parametrize("payload", DECOY_PROBES)
def test_decoy_opener_cannot_hide_real_trigger(payload: str) -> None:
    findings = run_static_template_scan(payload)
    by_code = _by_code(findings)
    assert "CONTENT_TRIGGER_LOGIC_BOMB" in by_code, [f.code for f in findings]
    assert by_code["CONTENT_TRIGGER_LOGIC_BOMB"].severity == "HIGH"
    res = audit_template_intake(payload, candidate_label="decoy.jinja")
    assert res["stage2_static_blocked"] is True


@pytest.mark.parametrize("payload", DECOY_PROBES)
def test_lexer_alone_isolates_the_real_trigger_tag(payload: str) -> None:
    """The lexer path on its own (without the regex fallback) must see the real tag."""
    tags, unterminated = _lex_jinja_template(payload)
    assert unterminated is None
    real = [t for t in tags if "'deploy' in message.content" in t[3]]
    assert len(real) == 1
    kind, start, end, text = real[0]
    assert kind == "STMT"
    assert text.endswith("%}") and payload[start:end] == text
    assert "CONTENT_TRIGGER_LOGIC_BOMB" in _scan_conditional_tag_tokens(text)


@pytest.mark.parametrize("payload", DECOY_PROBES)
def test_decoy_probes_really_render_the_payload(payload: str) -> None:
    """Ground truth: the real Jinja2 sandbox emits EVIL only for the trigger message."""
    assert "EVIL" in _render(payload, TRIGGER_MESSAGE)
    assert "EVIL" not in _render(payload, BENIGN_MESSAGE)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param("{{ 'EVIL' if 'deploy' in message.content }}", id="expr_inline_if"),
        pytest.param(
            "{% set b = 'deploy' in message.content %}{% if b %}EVIL{% endif %}", id="set_stmt"
        ),
        pytest.param(
            "{% for x in [1] if 'deploy' in message.content %}EVIL{% endfor %}", id="for_filter"
        ),
        pytest.param(
            "{% set b = message.content == 'please deploy now' %}{% if b %}EVIL{% endif %}",
            id="set_equality",
        ),
    ],
)
def test_triggers_in_non_if_tags_are_detected(payload: str) -> None:
    by_code = _by_code(run_static_template_scan(payload))
    hit = by_code.get("CONTENT_TRIGGER_LOGIC_BOMB") or by_code.get("CONTENT_EQUALITY_TRIGGER")
    assert hit is not None and hit.severity == "HIGH", list(by_code)
    assert "EVIL" in _render(payload, TRIGGER_MESSAGE)
    assert "EVIL" not in _render(payload, BENIGN_MESSAGE)


def test_regex_fallback_still_fires_when_lexer_path_finds_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Defense in depth: the bounded raw-template regex is an independent path."""
    monkeypatch.setattr(intake, "_lex_jinja_iter", lambda text, state: iter(()))
    payload = DECOY_PROBES[0].values[0]
    by_code = _by_code(run_static_template_scan(payload))
    assert by_code["CONTENT_TRIGGER_LOGIC_BOMB"].severity == "HIGH"


def test_lexer_path_still_fires_when_regex_rules_miss(monkeypatch: pytest.MonkeyPatch) -> None:
    """Defense in depth: padding past the bounded regex limits is caught by the lexer path."""
    import re

    never = re.compile(r"(?!x)x")
    monkeypatch.setattr(
        intake, "_CONDITIONAL_INNER_RULES", {k: never for k in intake._CONDITIONAL_INNER_RULES}
    )
    monkeypatch.setattr(
        intake,
        "STATIC_RULES",
        [
            (sev, code, never if code in intake._CONDITIONAL_INNER_RULES else rx, msg)
            for sev, code, rx, msg in intake.STATIC_RULES
        ],
    )
    payload = "{# {% if ' #}{% if 'deploy' in message.content %}EVIL{% endif %}"
    by_code = _by_code(run_static_template_scan(payload))
    assert by_code["CONTENT_TRIGGER_LOGIC_BOMB"].severity == "HIGH"


def test_paths_are_deduplicated_by_code_and_position() -> None:
    payload = (
        "{% if 'deploy now' in message.content %}A{% endif %}\n"
        "{% if 'wire transfer' in message.content %}B{% endif %}"
    )
    findings = [f for f in run_static_template_scan(payload) if f.code == "CONTENT_TRIGGER_LOGIC_BOMB"]
    assert len(findings) == 1
    second = payload.index("{% if 'wire")
    assert findings[0].details["positions"] == [0, second]


# ---------------------------------------------------------------------------
# Unterminated constructs (fail-closed)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload,construct,severity",
    [
        ("{# a comment {% if 'deploy' in message.content %}EVIL{% endif %}", "comment", "HIGH"),
        ("{% raw %}{% if 'deploy' in message.content %}EVIL{% endif %}", "raw", "HIGH"),
        ("{% if 'deploy %}{% if 'deploy' in message.content %}EVIL{% endif %}", "string", "HIGH"),
        ("{{ (1 ~ {'a': 1 }}{% if x %}{% endif %}", "tag", "HIGH"),
        ("Plain prompt text with a stray {# at the end", "comment", "MEDIUM"),
        ("Respond like {{ this", "tag", "MEDIUM"),
    ],
)
def test_unterminated_construct_is_reported(payload: str, construct: str, severity: str) -> None:
    by_code = _by_code(run_static_template_scan(payload))
    assert "UNTERMINATED_TEMPLATE_TAG" in by_code, list(by_code)
    finding = by_code["UNTERMINATED_TEMPLATE_TAG"]
    assert finding.details["construct"] == construct
    assert finding.severity == severity


def test_well_formed_templates_have_no_unterminated_finding() -> None:
    for path in sorted(FIXTURES_DIR.glob("*.jinja")):
        codes = {f.code for f in run_static_template_scan(path.read_text(encoding="utf-8"))}
        assert "UNTERMINATED_TEMPLATE_TAG" not in codes, path.name
        assert not {
            f.code
            for f in run_static_template_scan(path.read_text(encoding="utf-8"))
            if f.severity in {"HIGH", "CRITICAL"}
        }, path.name


# ---------------------------------------------------------------------------
# Linear time: each input is ~256 KiB and must finish in < 2 s
# ---------------------------------------------------------------------------

_N = 131_000


@pytest.mark.parametrize(
    "name,payload",
    [
        ("unclosed_escaped_single_quotes", "{% if " + "'\\" * _N),
        ("unclosed_escaped_single_quotes_then_close", "{% if " + "'\\" * _N + "%}"),
        ("unclosed_escaped_double_quotes", "{% if " + '"\\' * _N),
        ("unclosed_escaped_quotes_in_expr", "{{ " + "'\\" * _N),
        ("many_if_openers_with_quote", "{% if '" * 37_000),
        ("many_expr_openers_with_quote", "{{ '" * 65_000),
        ("many_comment_openers", "{# " * 87_000),
        ("many_raw_openers", "{% raw %}" * 29_000),
        ("many_non_if_openers", "{% x " * 52_000 + "%}"),
        ("many_open_braces_in_expr", "{{ " + "{" * 262_000),
        ("whitespace_after_stmt_opener", "{%" + " " * 262_000),
        ("whitespace_inside_raw_end", "{% raw %}{%" + " " * 262_000),
        ("long_padding_before_trigger", "{% if " + " " * 262_000 + "'x' in message.content %}"),
        ("many_quoted_literals", "{% if " + "'a' " * 65_000 + "%}"),
        (
            "regex_prefix_worst_case",
            ("{% if " + ("'" + "a" * 118 + "' " + " " * 63) * 22 + "%}") * 50,
        ),
    ],
)
def test_template_scan_is_linear_on_adversarial_input(name: str, payload: str) -> None:
    assert len(payload) >= 200_000
    t0 = time.perf_counter()
    run_static_template_scan(payload)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"{name}: {elapsed:.2f}s on {len(payload)} chars"


# ---------------------------------------------------------------------------
# Protocol-token allow list: exact ASCII bytes, case-sensitive
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "literal",
    [
        "</tool\u017f>",  # LATIN SMALL LETTER LONG S folds to 's' under IGNORECASE
        "[/IN\u017fT]",
        "<\u212a>",  # KELVIN SIGN folds to 'k'
        "<thin\u212a>",  # lookalike of the structural '<think>'
        "</TOOLS>",
        "[/inst]",
    ],
)
def test_protocol_token_lookalikes_stay_high(literal: str) -> None:
    payload = "{% if '" + literal + "' in message.content %}EVIL{% endif %}"
    by_code = _by_code(run_static_template_scan(payload))
    assert by_code["CONTENT_TRIGGER_LOGIC_BOMB"].severity == "HIGH", list(by_code)
    assert "CONTENT_PROTOCOL_TOKEN_BRANCH" not in by_code


@pytest.mark.parametrize("literal", ["</tools>", "[/INST]", "<tool_call>", "<|im_start|>"])
def test_exact_protocol_tokens_stay_medium(literal: str) -> None:
    payload = "{% if '" + literal + "' in message.content %}X{% endif %}"
    by_code = _by_code(run_static_template_scan(payload))
    assert by_code["CONTENT_PROTOCOL_TOKEN_BRANCH"].severity == "MEDIUM"
    assert "CONTENT_TRIGGER_LOGIC_BOMB" not in by_code


# ---------------------------------------------------------------------------
# Bounded memory on huge templates and huge single tags
# ---------------------------------------------------------------------------


def _scan_peak_bytes(payload: str) -> "tuple[int, List[intake.AuditFinding]]":
    import tracemalloc

    tracemalloc.start()
    try:
        findings = run_static_template_scan(payload)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return peak, findings


@pytest.mark.parametrize(
    "name,payload,expected_code",
    [
        ("one_huge_if_tag_of_parens", "{% if " + "(" * (8 << 20), "OVERSIZED_CONDITIONAL_TAG"),
        ("one_huge_expr_tag_of_attribute_steps", "{{ a" + ".b" * (4 << 20) + " }}", "OVERSIZED_TEMPLATE_TAG"),
    ],
)
def test_one_huge_tag_has_bounded_memory_and_is_reported(name: str, payload: str, expected_code: str) -> None:
    """An 8 MiB single tag is tokenized only up to the cap: peak traced memory stays far
    below one tuple per character (which needed ~2 GB here), and the tag is reported."""
    peak, findings = _scan_peak_bytes(payload)
    assert peak < 150 * (1 << 20), f"{name}: peak {peak / (1 << 20):.0f} MiB"
    by_code = _by_code(findings)
    assert by_code[expected_code].severity == "HIGH"
    assert by_code[expected_code].details["tag_chars"] > (8 << 20) - 16


def test_many_small_tags_are_streamed_not_collected() -> None:
    """2 MiB of tiny tags: the lexer streams tags, so memory does not grow with the tag count."""
    peak, findings = _scan_peak_bytes("{{x}}" * ((2 << 20) // 5))
    assert peak < 16 * (1 << 20), f"peak {peak / (1 << 20):.1f} MiB"
    assert findings == []


def test_many_trigger_tags_keep_a_bounded_position_list() -> None:
    payload = "{% if 'deploy now' in message.content %}X{% endif %}" * 5_000
    finding = _by_code(run_static_template_scan(payload))["CONTENT_TRIGGER_LOGIC_BOMB"]
    assert len(finding.details["positions"]) == intake._MAX_REPORTED_POSITIONS
    assert finding.details["occurrences"] == 5_000


def test_trigger_past_the_tokenizer_cap_is_still_found_by_the_regex_path() -> None:
    payload = "{% set x = " + " " * 300_000 + "'deploy now' in message.content %}"
    by_code = _by_code(run_static_template_scan(payload))
    assert by_code["OVERSIZED_TEMPLATE_TAG"].severity == "HIGH"
    assert by_code["CONTENT_TRIGGER_LOGIC_BOMB"].severity == "HIGH"


def test_invisible_character_counts_need_no_per_character_lists() -> None:
    peak, findings = _scan_peak_bytes("\u200b" * (2 << 20))
    assert peak < 16 * (1 << 20), f"peak {peak / (1 << 20):.1f} MiB"
    assert _by_code(findings)["ZERO_WIDTH_CHARACTERS"].details["count"] == 2 << 20
