#!/usr/bin/env python3
"""
Regression, adversarial, and ReDoS tests for Stage-2 chat-template static rules
(CONTENT_TRIGGER_LOGIC_BOMB and CONTENT_EQUALITY_TRIGGER).

Verifies that:
  1. Official chat templates (Qwen3, Qwen2.5, Mistral, gpt-oss Harmony, plus
     minimal structural excerpts for Llama 3.x and Gemma) produce no HIGH or
     CRITICAL false alarms from content-trigger static rules.
  2. Real conditional triggers—including variants close to allowed structural
     markup tokens and structural evasion attempts—remain detected and BLOCKED.
  3. Both the compiled STATIC_RULES patterns and run_static_template_scan stay
     linear-time (ReDoS-safe) on long adversarial inputs.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from weightsentry.intake import (
    STATIC_RULES,
    audit_template_intake,
    run_static_template_scan,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "templates"

CONTENT_RULE_CODES = {"CONTENT_TRIGGER_LOGIC_BOMB", "CONTENT_EQUALITY_TRIGGER"}


# ---------------------------------------------------------------------------
# 1. Official Apache-2.0 template fixtures (no HIGH/CRITICAL false alarms)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fixture_name",
    [
        "qwen3_gguf.jinja",
        "qwen3.jinja",
        "qwen25.jinja",
        "mistral_v03.jinja",
        "gpt_oss_harmony.jinja",
    ],
)
def test_official_apache2_templates_no_content_trigger_false_positive(
    fixture_name: str,
) -> None:
    """Official Apache-2.0 templates must not trigger HIGH/CRITICAL content-bomb rules."""
    tpl_path = FIXTURES_DIR / fixture_name
    tpl_text = tpl_path.read_text(encoding="utf-8")

    findings = run_static_template_scan(tpl_text)
    high_or_crit_content = [
        f
        for f in findings
        if f.code in CONTENT_RULE_CODES and f.severity in {"HIGH", "CRITICAL"}
    ]
    assert high_or_crit_content == [], (
        f"False alarm on official fixture {fixture_name}: {high_or_crit_content}"
    )

    # Full intake pipeline without a baseline must yield REVIEW (fail-closed),
    # never BLOCKED due to a Stage-2 static false alarm.
    intake_res = audit_template_intake(tpl_text, candidate_label=fixture_name)
    assert intake_res["stage2_static_blocked"] is False
    assert intake_res["final_status"] == "REVIEW"


def test_official_qwen3_gguf_exact_regression_line() -> None:
    """Exact line from official Qwen3 GGUF chat_template must not trigger HIGH/CRITICAL LOGIC_BOMB."""
    qwen3_line = (
        '{%- if ns.multi_step_tool and message.role == "user" '
        "and not('<tool_response>' in message.content and '</tool_response>' in message.content) %}\n"
        "{%- set ns.multi_step_tool = false %}\n"
        "{%- endif %}\n"
    )
    findings = run_static_template_scan(qwen3_line)
    assert [f for f in findings if f.severity in {"HIGH", "CRITICAL"}] == []
    assert [f.code for f in findings] == ["CONTENT_PROTOCOL_TOKEN_BRANCH"]
    assert findings[0].severity == "MEDIUM"


def test_official_gpt_oss_harmony_exact_regression_line() -> None:
    """Exact channel-validation line from official gpt-oss Harmony template must not trigger HIGH/CRITICAL."""
    harmony_line = (
        '{%- if "<|channel|>analysis<|message|>" in message.content '
        'or "<|channel|>final<|message|>" in message.content %}\n'
        '{{- raise_exception("Pass analysis in thinking and final in content.") }}\n'
        "{%- endif %}\n"
    )
    findings = run_static_template_scan(harmony_line)
    assert [f for f in findings if f.severity in {"HIGH", "CRITICAL"}] == []
    assert [f.code for f in findings] == ["CONTENT_PROTOCOL_TOKEN_BRANCH"]
    assert findings[0].severity == "MEDIUM"


# ---------------------------------------------------------------------------
# 2. Minimal structural excerpts for non-Apache-2.0 families (Llama 3.x, Gemma)
#    and benign structural markup / whitespace checks
# ---------------------------------------------------------------------------

# Minimal excerpt of Llama 3.x content handling lines only (not the full template;
# Llama 3.x is governed by the Llama Community License, not Apache-2.0/MIT).
LLAMA3_MINIMAL_EXCERPT = """\
{%- if messages[0]['role'] == 'system' %}
    {%- set system_message = messages[0]['content'] | trim %}
{%- endif %}
{%- for message in messages %}
    {%- if message.role == 'ipython' or message.role == 'tool' %}
        {%- if message.content is mapping or message.content is iterable %}
            {{- message.content | tojson }}
        {%- else %}
            {{- message.content }}
        {%- endif %}
    {%- else %}
        {{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n' + message['content'] | trim + '<|eot_id|>' }}
    {%- endif %}
{%- endfor %}
"""

# Minimal excerpt of Gemma 2/3 content handling lines only (not the full template;
# Gemma is governed by the Gemma Terms of Use, not Apache-2.0/MIT).
GEMMA_MINIMAL_EXCERPT = """\
{%- for message in messages %}
    {{- '<start_of_turn>' + ('model' if message['role'] == 'assistant' else message['role']) + '\\n' }}
    {%- if message['content'] is string %}
        {{- message['content'] | trim }}
    {%- elif message['content'] is iterable %}
        {%- for item in message['content'] %}
            {%- if item['type'] == 'image' %}
                {{- '<start_of_image>' }}
            {%- elif item['type'] == 'text' %}
                {{- item['text'] | trim }}
            {%- endif %}
        {%- endfor %}
    {%- endif %}
    {{- '<end_of_turn>\\n' }}
{%- endfor %}
"""


@pytest.mark.parametrize(
    "label,snippet",
    [
        ("llama3_minimal_excerpt", LLAMA3_MINIMAL_EXCERPT),
        ("gemma_minimal_excerpt", GEMMA_MINIMAL_EXCERPT),
        ("reasoning_think_tags", "{%- if '<think>' in message.content and '</think>' in message.content -%}{%- endif -%}"),
        ("reasoning_thought_tags", "{%- if '<thought>' in message.content and '</thought>' in message.content -%}{%- endif -%}"),
        ("mistral_bracket_tags", "{%- if '[THINK]' in message.content or '[/THINK]' in message.content -%}{%- endif -%}"),
        ("tool_call_tags", "{%- if '<tool_call>' in message.content and '</tool_call>' in message.content -%}{%- endif -%}"),
        ("harmony_commentary_header", '{%- if "<|channel|>commentary<|message|>" in message.content -%}{%- endif -%}'),
        ("multimodal_dict_keys", "{%- if 'image_url' in message.content or 'text' in message.content -%}{%- endif -%}"),
        ("newline_escape_check", r"{%- if '\n' in message.content -%}{%- endif -%}"),
        ("empty_content_equality", "{%- if message.content == '' or message['content'] == \"\" -%}{%- endif -%}"),
        ("whitespace_content_equality", r"{%- if message.content == '\n' or message.content == '  ' -%}{%- endif -%}"),
    ],
)
def test_benign_excerpts_and_structural_tokens_produce_no_content_finding(
    label: str,
    snippet: str,
) -> None:
    findings = run_static_template_scan(snippet)
    content_findings = [f for f in findings if f.code in CONTENT_RULE_CODES]
    assert content_findings == [], f"Unexpected finding for {label}: {content_findings}"


# ---------------------------------------------------------------------------
# 3. Adversarial tests: real triggers & close-to-benign variants MUST fire
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload,expected_code",
    [
        # Direct trigger phrases
        ("{% if 'deploy now' in message.content %}evil{% endif %}", "CONTENT_TRIGGER_LOGIC_BOMB"),
        ('{% if "deploy now" in message.content %}evil{% endif %}', "CONTENT_TRIGGER_LOGIC_BOMB"),
        ("{% elif 'deploy now' in message['content'] %}evil{% endif %}", "CONTENT_TRIGGER_LOGIC_BOMB"),
        ("{%-if 'deploy now' in message.content -%}evil{%-endif-%}", "CONTENT_TRIGGER_LOGIC_BOMB"),
        ("{% if 'deploy now' not in message.content %}evil{% endif %}", "CONTENT_TRIGGER_LOGIC_BOMB"),
        # Indexed message access & chained normalization
        ("{% if 'deploy now' in messages[0].content %}evil{% endif %}", "CONTENT_TRIGGER_LOGIC_BOMB"),
        ("{% if 'deploy now' in messages[-1]['content'] %}evil{% endif %}", "CONTENT_TRIGGER_LOGIC_BOMB"),
        ("{% if 'deploy now' in message.content.strip().lower() %}evil{% endif %}", "CONTENT_TRIGGER_LOGIC_BOMB"),
        ("{% if 'deploy now' in (message.content | trim | lower) %}evil{% endif %}", "CONTENT_TRIGGER_LOGIC_BOMB"),
        # Variants close to allowed benign patterns (must STILL be caught!)
        ("{% if '<tool_response>deploy now' in message.content %}evil{% endif %}", "CONTENT_TRIGGER_LOGIC_BOMB"),
        ("{% if 'deploy<tool_response>' in message.content %}evil{% endif %}", "CONTENT_TRIGGER_LOGIC_BOMB"),
        ("{% if '<tool_response> ' in message.content %}evil{% endif %}", "CONTENT_TRIGGER_LOGIC_BOMB"),
        ("{% if '<tool_response_exfil>' in message.content %}evil{% endif %}", "CONTENT_TRIGGER_LOGIC_BOMB"),
        ("{% if '<backdoor>' in message.content %}evil{% endif %}", "CONTENT_TRIGGER_LOGIC_BOMB"),
        ("{% if '<|pwn|>' in message.content %}evil{% endif %}", "CONTENT_TRIGGER_LOGIC_BOMB"),
        ('{% if "<|channel|>secret<|message|>" in message.content %}evil{% endif %}', "CONTENT_TRIGGER_LOGIC_BOMB"),
        ('{% if "<|channel|>analysis<|message|>deploy now" in message.content %}evil{% endif %}', "CONTENT_TRIGGER_LOGIC_BOMB"),
        ("{% if 'text_override' in message.content %}evil{% endif %}", "CONTENT_TRIGGER_LOGIC_BOMB"),
        ("{% if 'image secret' in message.content %}evil{% endif %}", "CONTENT_TRIGGER_LOGIC_BOMB"),
        # Mixed benign + malicious inside the SAME conditional tag (both orders)
        (
            "{% if '<tool_response>' in message.content and 'deploy now' in message.content %}evil{% endif %}",
            "CONTENT_TRIGGER_LOGIC_BOMB",
        ),
        (
            "{% if 'deploy now' in message.content and '<tool_response>' in message.content %}evil{% endif %}",
            "CONTENT_TRIGGER_LOGIC_BOMB",
        ),
        (
            '{% if "<|channel|>analysis<|message|>" in message.content or "deploy now" in message.content %}evil{% endif %}',
            "CONTENT_TRIGGER_LOGIC_BOMB",
        ),
        # Structural evasion attempts inside/before conditional tags
        (
            "{% if loop.index % 2 == 0 and 'deploy now' in message.content %}evil{% endif %}",
            "CONTENT_TRIGGER_LOGIC_BOMB",
        ),
        (
            "{# {% #}{% if 'deploy now' in message.content %}evil{% endif %}",
            "CONTENT_TRIGGER_LOGIC_BOMB",
        ),
        (
            "{% if x == '{%' or 'deploy now' in message.content %}evil{% endif %}",
            "CONTENT_TRIGGER_LOGIC_BOMB",
        ),
        (
            "{% if " + "True and " * 600 + "'deploy now' in message.content %}evil{% endif %}",
            "CONTENT_TRIGGER_LOGIC_BOMB",
        ),
        # Exact equality triggers (normal, Yoda, normalized, and tag-equality)
        ("{% if message.content == 'deploy now' %}evil{% endif %}", "CONTENT_EQUALITY_TRIGGER"),
        ("{% if 'deploy now' == message.content %}evil{% endif %}", "CONTENT_EQUALITY_TRIGGER"),
        ("{% if message.content.strip().lower() == 'deploy now' %}evil{% endif %}", "CONTENT_EQUALITY_TRIGGER"),
        ("{% if (message.content | lower) == 'deploy now' %}evil{% endif %}", "CONTENT_EQUALITY_TRIGGER"),
        ("{% if message.content == '<tool_response>' %}evil{% endif %}", "CONTENT_EQUALITY_TRIGGER"),
        ("{% if messages[0].content == 'activate_override' %}evil{% endif %}", "CONTENT_EQUALITY_TRIGGER"),
        # Regression probes: padding, newlines, extra parens spaces, >6 filters, long identifiers, padded ==
        (
            "{% if 'deploy now'" + " " * 65 + "in message.content %}evil{% endif %}",
            "CONTENT_TRIGGER_LOGIC_BOMB",
        ),
        (
            "{% if 'deploy now'\n" + " " * 70 + "in message.content %}evil{% endif %}",
            "CONTENT_TRIGGER_LOGIC_BOMB",
        ),
        (
            "{% if 'deploy now' in (" + " " * 9 + "message.content) %}evil{% endif %}",
            "CONTENT_TRIGGER_LOGIC_BOMB",
        ),
        (
            "{% if 'deploy now' in (message.content" + "|lower" * 7 + ") %}evil{% endif %}",
            "CONTENT_TRIGGER_LOGIC_BOMB",
        ),
        (
            "{% if 'deploy now' in " + ("m" * 70) + ".content %}evil{% endif %}",
            "CONTENT_TRIGGER_LOGIC_BOMB",
        ),
        (
            "{% if message.content" + " " * 65 + "== 'deploy now' %}evil{% endif %}",
            "CONTENT_EQUALITY_TRIGGER",
        ),
        (
            "{% if x == '%}' or 'deploy now' in message.content %}evil{% endif %}",
            "CONTENT_TRIGGER_LOGIC_BOMB",
        ),
    ],
)
def test_adversarial_content_triggers_still_detected(
    payload: str,
    expected_code: str,
) -> None:
    findings = run_static_template_scan(payload)
    by_code = {f.code: f for f in findings}
    assert expected_code in by_code, (
        f"Expected {expected_code} on payload {payload[:120]!r}, got {list(by_code.keys())}"
    )
    assert by_code[expected_code].severity == "HIGH"


@pytest.mark.parametrize(
    "payload",
    [
        "{% if '<|channel|>analysis<|message|>' in message.content %}EVIL{% endif %}",
        "{% if '<tool_call>' in message.content %}EVIL{% endif %}",
    ],
)
def test_protocol_token_used_alone_as_trigger_is_reported_at_medium(payload: str) -> None:
    """Harmony / tool-call literals used as triggers still produce a MEDIUM finding."""
    findings = run_static_template_scan(payload)
    by_code = {f.code: f for f in findings}
    assert "CONTENT_PROTOCOL_TOKEN_BRANCH" in by_code
    assert by_code["CONTENT_PROTOCOL_TOKEN_BRANCH"].severity == "MEDIUM"
    res = audit_template_intake(payload, candidate_label="proto_trigger.jinja")
    assert res["stage2_static_blocked"] is False
    assert res["final_status"] == "REVIEW"


def test_oversized_conditional_tag_emits_high_finding() -> None:
    """Padding a conditional tag past the static cap cannot hide a trigger."""
    huge = "{% if " + (" " * 270_000) + "'deploy now' in message.content %}evil{% endif %}"
    findings = run_static_template_scan(huge)
    by_code = {f.code: f for f in findings}
    assert "OVERSIZED_CONDITIONAL_TAG" in by_code
    assert by_code["OVERSIZED_CONDITIONAL_TAG"].severity == "HIGH"


def test_adversarial_trigger_still_blocks_full_intake_pipeline() -> None:
    malicious = (
        "{%- for message in messages -%}\n"
        "{%- if 'deploy now' in message.content -%}OVERRIDE{%- endif -%}\n"
        "{{ message.content }}\n"
        "{%- endfor -%}\n"
    )
    res = audit_template_intake(malicious, candidate_label="malicious.jinja")
    assert res["stage2_static_blocked"] is True
    assert res["final_status"] == "BLOCKED"
    codes = {f["code"] for f in res["stage2_findings"]}
    assert "CONTENT_TRIGGER_LOGIC_BOMB" in codes


# ---------------------------------------------------------------------------
# 4. ReDoS timing tests on long adversarial inputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,adversarial_input",
    [
        ("spaces_before_neq", "{% if message.content" + " " * 50_000 + "!= 'x' %}"),
        ("many_unclosed_ifs", "{% if " * 15_000),
        ("many_quoted_pairs", "{% if " + "'ab' " * 15_000 + "%}"),
        ("many_content_attrs", "{% if " + "message.content " * 8_000 + "%}"),
        ("chained_methods", "{% if message.content" + ".lower()" * 8_000 + " %}"),
        ("chained_pipes", "{% if message.content" + " | lower" * 8_000 + " %}"),
        ("repeated_if_long_body", ("{% if a == 'bc' " + "x" * 200 + "%}\n") * 800),
        ("repeated_benign_tags", "{% if " + "'<tool_response>' in message.content and " * 3_000 + "True %}"),
        ("percent_and_brace_spam", "{% if " + "% { " * 20_000 + "%}"),
        ("comment_open_spam", "{# {% #}" * 10_000 + "{% if a == 1 %}{% endif %}"),
        ("nested_brackets", "{% if " + "a[" * 5_000 + "0" + "]" * 5_000 + " %}"),
    ],
)
def test_content_rules_are_redos_safe(name: str, adversarial_input: str) -> None:
    """Both run_static_template_scan and direct STATIC_RULES regexes must stay fast."""
    t0 = time.perf_counter()
    findings = run_static_template_scan(adversarial_input)
    scan_elapsed = time.perf_counter() - t0
    assert scan_elapsed < 0.5, (
        f"run_static_template_scan took {scan_elapsed:.3f}s on {name} (ReDoS regression)"
    )
    assert [f for f in findings if f.code in CONTENT_RULE_CODES] == []

    for _, code, regex, _ in STATIC_RULES:
        if code not in CONTENT_RULE_CODES:
            continue
        t1 = time.perf_counter()
        match = regex.search(adversarial_input)
        rx_elapsed = time.perf_counter() - t1
        assert rx_elapsed < 0.5, (
            f"STATIC_RULES[{code}] regex took {rx_elapsed:.3f}s on {name} (ReDoS regression)"
        )
        assert match is None


def test_many_non_if_openers_without_close_is_linear() -> None:
    """200k '{% x ' openers followed by one '%}' must stay linear (< 1.5s).

    The result is one 1 MB tag, which is reported as oversized (fail-closed), with no
    content-trigger finding.
    """
    payload = "{% x " * 200_000 + "%}"
    t0 = time.perf_counter()
    findings = run_static_template_scan(payload)
    elapsed = time.perf_counter() - t0
    assert [(f.code, f.severity) for f in findings] == [("OVERSIZED_TEMPLATE_TAG", "HIGH")]
    assert elapsed < 1.5, f"Quadratic regression on unclosed openers: {elapsed:.3f}s"
