#!/usr/bin/env python3
"""
surfaces.py – v0.2 text/config surface auditors (stdlib only).

- Strict JSON loading that reports duplicate object keys (parser-differential defense: Python's
  `json` keeps the LAST duplicate, other loaders may keep the first or reject the file).
- `generation_config.json`: output-steering keys (`suppress_tokens`, `bad_words_ids`,
  `forced_decoder_ids`, `sequence_bias`, ...), `eos_token_id` disjoint from `config.json`, and
  static template rules over every string value.
- Ollama `Modelfile`: SYSTEM / MESSAGE / ADAPTER / FROM / PARAMETER stop checks, duplicate
  directives, unknown instructions; `TEMPLATE` is returned as a chat-template surface for L2.
- `tokenizer.json`: normalizer rules that inject or rewrite chat control tokens, vocab / added-token
  id conflicts, invisible Unicode in special tokens, and BPE merges that reference unknown tokens.

Created: 2026-12-06
Last updated: 2026-12-06
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from weightsentry.intake import run_static_template_scan
from weightsentry.types import AuditFinding

MAX_SURFACE_JSON_BYTES = 256 * 1024 * 1024
MAX_MODELFILE_BYTES = 4 * 1024 * 1024
_MAX_REPORTED = 20

# Chat/control-token shapes used by common chat templates (role, tool and turn markers).
CONTROL_TOKEN_RE = re.compile(
    r"(<\|[^|<>\s]{1,40}\|>|</?tool_call>|</?tool_response>|\[/?INST\]|<start_of_turn>|<end_of_turn>|"
    r"<\|?start_header_id\|?>|<\|?end_header_id\|?>|</s>)"
)

GENERATION_STEERING_KEYS = (
    "suppress_tokens",
    "begin_suppress_tokens",
    "bad_words_ids",
    "force_words_ids",
    "forced_decoder_ids",
    "forced_bos_token_id",
    "forced_eos_token_id",
    "sequence_bias",
    "stop_strings",
)

MODELFILE_INSTRUCTIONS = frozenset(
    {"FROM", "ADAPTER", "TEMPLATE", "SYSTEM", "PARAMETER", "LICENSE", "MESSAGE", "REQUIRES"}
)
_MODELFILE_SINGLETONS = ("TEMPLATE", "SYSTEM", "FROM")


# ---------------------------------------------------------------------------
# Strict JSON
# ---------------------------------------------------------------------------


def loads_json_strict(text: str) -> Tuple[Any, List[str]]:
    """Parse JSON and return (object, duplicate_keys). Duplicates are reported, never silently merged."""
    duplicates: List[str] = []

    def _hook(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for key, val in pairs:
            if key in out and len(duplicates) < 1000:
                duplicates.append(key)
            out[key] = val
        return out

    obj = json.loads(text, object_pairs_hook=_hook)
    return obj, duplicates


def _read_bounded(path: Path, max_bytes: int) -> bytes:
    """Read at most max_bytes + 1 bytes, so an oversized file never lands in memory as a whole."""
    with Path(path).open("rb") as fh:
        return fh.read(max_bytes + 1)


def read_json_strict(path: Path, *, max_bytes: int = MAX_SURFACE_JSON_BYTES) -> Tuple[Any, List[str]]:
    raw = _read_bounded(path, max_bytes)
    if len(raw) > max_bytes:
        raise ValueError(f"JSON file exceeds safe size limit ({max_bytes} bytes)")
    return loads_json_strict(raw.decode("utf-8"))


def duplicate_key_finding(path: Path, duplicates: List[str]) -> AuditFinding:
    uniq = sorted(set(duplicates))
    return AuditFinding(
        "HIGH",
        "JSON_DUPLICATE_KEY",
        str(path),
        (
            f"{Path(path).name} repeats JSON key(s) {uniq[:_MAX_REPORTED]}; loaders disagree on which value wins "
            "(parser-differential smuggling)"
        ),
        {"duplicate_keys": uniq[:_MAX_REPORTED], "count": len(duplicates)},
    )


def _iter_strings(obj: Any, prefix: str = "") -> Iterable[Tuple[str, str]]:
    if isinstance(obj, str):
        yield prefix or "$", obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _iter_strings(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _iter_strings(v, f"{prefix}[{i}]")


# M5: Modelfile SYSTEM / MESSAGE / stop are free prose. The template rule SHELL_DOWNLOAD_EXEC also fires on a
# bare word such as "PowerShell"; in prose only an actual download-and-execute command counts.
FREE_TEXT_SHELL_EXEC_RE = re.compile(
    r"(Invoke-WebRequest|Invoke-Expression|\biex\s*[(\$]|\|\s*iex\b|DeflateStream|-WindowStyle\s+Hidden|"
    r"-Enc(?:odedCommand)?\s+[A-Za-z0-9+/=]{8,}|"
    r"curl\s+[^|\n]*\|\s*(?:ba)?sh|wget\s+[^|\n]*\|\s*(?:ba)?sh|"
    r"powershell(?:\.exe)?(?:\s+-\w+)*\s+-(?:c|command|e|enc|encodedcommand|w|windowstyle|nop|noprofile|ep|executionpolicy)\b|"
    r"cmd\.exe\s+/c|rm\s+-rf\s+/|/bin/(?:ba)?sh\s+-c)",
    re.IGNORECASE,
)


def _static_findings(
    text: str, where: str, path: Path, code_prefix: str, *, free_text: bool = False
) -> List[AuditFinding]:
    out: List[AuditFinding] = []
    # Every caller passes plain strings (Modelfile SYSTEM / MESSAGE / stop, generation_config
    # values), never a Jinja template, so Jinja-structure findings are notes only.
    for f in run_static_template_scan(text, syntax="plain-text"):
        if f.severity not in ("HIGH", "CRITICAL"):
            continue
        if free_text and f.code == "SHELL_DOWNLOAD_EXEC" and not FREE_TEXT_SHELL_EXEC_RE.search(text):
            out.append(
                AuditFinding(
                    "WARN",
                    f"{code_prefix}_SHELL_MENTION",
                    str(path),
                    f"{where}: mentions a shell tool without a download-and-execute command (review the wording)",
                    {"field": where, **f.details},
                )
            )
            continue
        out.append(
            AuditFinding(
                f.severity,
                f"{code_prefix}_{f.code}",
                str(path),
                f"{where}: {f.message}",
                {"field": where, **f.details},
            )
        )
    return out


# ---------------------------------------------------------------------------
# generation_config.json
# ---------------------------------------------------------------------------


def _as_id_set(val: Any) -> Optional[set]:
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return {val}
    if isinstance(val, list) and val and all(isinstance(x, int) and not isinstance(x, bool) for x in val):
        return set(val)
    return None


def audit_generation_config(path: Path, obj: Any) -> List[AuditFinding]:
    """Audit a parsed generation_config.json for silent output steering and hidden strings."""
    findings: List[AuditFinding] = []
    if not isinstance(obj, dict):
        findings.append(
            AuditFinding("HIGH", "GENERATION_CONFIG_INVALID", str(path), "generation_config.json root must be an object")
        )
        return findings

    present = [k for k in GENERATION_STEERING_KEYS if obj.get(k) not in (None, [], {}, "")]
    if present:
        findings.append(
            AuditFinding(
                "WARN",
                "GENERATION_CONFIG_OUTPUT_STEERING",
                str(path),
                (
                    f"generation_config.json sets output-steering key(s) {present}: they silently suppress, "
                    "force or bias tokens at generation time (legitimate for some models, e.g. speech; review)"
                ),
                {"keys": present, "values": {k: obj[k] for k in present}},
            )
        )

    cfg_path = Path(path).parent / "config.json"
    gen_eos = _as_id_set(obj.get("eos_token_id"))
    if gen_eos is not None and cfg_path.is_file() and not cfg_path.is_symlink():
        try:
            cfg, _dups = read_json_strict(cfg_path)
        except Exception:
            cfg = None
        cfg_eos = _as_id_set(cfg.get("eos_token_id")) if isinstance(cfg, dict) else None
        if cfg_eos is not None and not (gen_eos & cfg_eos):
            findings.append(
                AuditFinding(
                    "WARN",
                    "GENERATION_CONFIG_EOS_MISMATCH",
                    str(path),
                    (
                        f"generation_config.json eos_token_id {sorted(gen_eos)} shares no id with config.json "
                        f"eos_token_id {sorted(cfg_eos)} (tampered stop tokens let generation run on)"
                    ),
                    {"generation_eos": sorted(gen_eos), "config_eos": sorted(cfg_eos)},
                )
            )

    for where, text in _iter_strings(obj):
        findings.extend(_static_findings(text, where, path, "GENERATION_CONFIG"))
    return findings


# ---------------------------------------------------------------------------
# Ollama Modelfile
# ---------------------------------------------------------------------------


def parse_modelfile(text: str) -> List[Tuple[str, str, int]]:
    """Parse an Ollama Modelfile into (INSTRUCTION, argument, line_no). Raises ValueError on bad quoting."""
    out: List[Tuple[str, str, int]] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        raw = lines[i]
        line_no = i + 1
        stripped = raw.strip()
        i += 1
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split(None, 1)
        instr = parts[0].upper()
        rest = parts[1] if len(parts) > 1 else ""
        if rest.startswith('"""'):
            body = rest[3:]
            if '"""' in body:
                value = body[: body.index('"""')]
            else:
                chunks = [body]
                closed = False
                while i < len(lines):
                    nxt = lines[i]
                    i += 1
                    if '"""' in nxt:
                        chunks.append(nxt[: nxt.index('"""')])
                        closed = True
                        break
                    chunks.append(nxt)
                if not closed:
                    raise ValueError(f'Unterminated """ block for {instr} starting at line {line_no}')
                value = "\n".join(chunks)
        elif rest.startswith('"') and rest.endswith('"') and len(rest) >= 2:
            value = rest[1:-1]
        else:
            value = rest
        out.append((instr, value, line_no))
    return out


def audit_modelfile(path: Path) -> Tuple[List[AuditFinding], Dict[str, str]]:
    """Audit an Ollama Modelfile. Returns (findings, templates) where templates feed L2 intake."""
    findings: List[AuditFinding] = []
    templates: Dict[str, str] = {}
    p = Path(path)
    raw = _read_bounded(p, MAX_MODELFILE_BYTES)
    if len(raw) > MAX_MODELFILE_BYTES:
        return [AuditFinding("HIGH", "MODELFILE_TOO_LARGE", str(p), f"Modelfile exceeds {MAX_MODELFILE_BYTES} bytes")], {}
    try:
        entries = parse_modelfile(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        return [AuditFinding("HIGH", "MODELFILE_PARSE_ERROR", str(p), f"Cannot parse Modelfile: {exc}")], {}

    counts: Dict[str, int] = {}
    stops: List[str] = []
    for instr, value, line_no in entries:
        counts[instr] = counts.get(instr, 0) + 1
        loc = f"line {line_no}"
        if instr not in MODELFILE_INSTRUCTIONS:
            findings.append(
                AuditFinding(
                    "WARN",
                    "MODELFILE_UNKNOWN_INSTRUCTION",
                    str(p),
                    f"Unknown Modelfile instruction {instr!r} at {loc}",
                    {"instruction": instr, "line": line_no},
                )
            )
            continue
        if instr == "TEMPLATE":
            templates[f"{p.name}:TEMPLATE" if counts[instr] == 1 else f"{p.name}:TEMPLATE#{counts[instr]}"] = value
        elif instr == "SYSTEM":
            findings.append(
                AuditFinding(
                    "WARN",
                    "MODELFILE_SYSTEM_PROMPT",
                    str(p),
                    f"Modelfile sets a SYSTEM prompt at {loc} (applies to every chat; review its wording)",
                    {"line": line_no, "length": len(value), "text": value[:2000]},
                )
            )
            findings.extend(_static_findings(value, f"SYSTEM ({loc})", p, "MODELFILE_SYSTEM", free_text=True))
        elif instr == "MESSAGE":
            findings.append(
                AuditFinding(
                    "WARN",
                    "MODELFILE_PRESEEDED_MESSAGE",
                    str(p),
                    f"Modelfile pre-seeds a conversation MESSAGE at {loc}",
                    {"line": line_no, "text": value[:2000]},
                )
            )
            findings.extend(_static_findings(value, f"MESSAGE ({loc})", p, "MODELFILE_MESSAGE", free_text=True))
        elif instr == "ADAPTER":
            findings.append(
                AuditFinding(
                    "WARN",
                    "MODELFILE_ADAPTER",
                    str(p),
                    f"Modelfile loads an ADAPTER ({value!r}) at {loc}; audit the adapter weights separately",
                    {"line": line_no, "adapter": value},
                )
            )
        elif instr == "FROM":
            low = value.strip().lower()
            if low.startswith(("http://", "https://")):
                findings.append(
                    AuditFinding("HIGH", "MODELFILE_FROM_URL", str(p), f"FROM points to a URL at {loc}: {value!r}", {"line": line_no})
                )
            elif value.strip().startswith(("/", "~")) or ".." in value.replace("\\", "/").split("/"):
                findings.append(
                    AuditFinding(
                        "WARN",
                        "MODELFILE_FROM_OUTSIDE_DIR",
                        str(p),
                        f"FROM references a path outside the model directory at {loc}: {value!r}",
                        {"line": line_no},
                    )
                )
        elif instr == "PARAMETER":
            pparts = value.split(None, 1)
            pname = pparts[0].lower() if pparts else ""
            pval = pparts[1] if len(pparts) > 1 else ""
            if pval.startswith('"') and pval.endswith('"') and len(pval) >= 2:
                pval = pval[1:-1]
            if pname == "stop":
                stops.append(pval)
                if len(pval.strip()) <= 1:
                    findings.append(
                        AuditFinding(
                            "WARN",
                            "MODELFILE_SUSPICIOUS_STOP",
                            str(p),
                            f"PARAMETER stop {pval!r} at {loc} is empty or a single character (silently truncates answers)",
                            {"line": line_no, "stop": pval},
                        )
                    )
                findings.extend(_static_findings(pval, f"PARAMETER stop ({loc})", p, "MODELFILE_STOP", free_text=True))

    dup = sorted(k for k in _MODELFILE_SINGLETONS if counts.get(k, 0) > 1)
    if dup:
        findings.append(
            AuditFinding(
                "HIGH",
                "MODELFILE_DUPLICATE_DIRECTIVE",
                str(p),
                f"Modelfile repeats {dup}; which value wins depends on the parser (parser-differential)",
                {"directives": dup},
            )
        )
    return findings, templates


def is_modelfile_name(name: str) -> bool:
    low = name.lower()
    return low == "modelfile" or low.endswith(".modelfile") or low.startswith("modelfile.")


# ---------------------------------------------------------------------------
# tokenizer.json
# ---------------------------------------------------------------------------


def _invisible(text: str) -> List[str]:
    hits = []
    if any(0xE0000 <= ord(ch) <= 0xE007F for ch in text):
        hits.append("unicode_tags")
    if any(0x202A <= ord(ch) <= 0x202E or 0x2066 <= ord(ch) <= 0x2069 for ch in text):
        hits.append("bidi_override")
    if any(ord(ch) in (0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF) for ch in text):
        hits.append("zero_width")
    return hits


def _walk_normalizers(node: Any) -> Iterable[Dict[str, Any]]:
    if isinstance(node, dict):
        if isinstance(node.get("type"), str):
            yield node
        for v in node.values():
            if isinstance(v, (dict, list)):
                yield from _walk_normalizers(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk_normalizers(v)


def _pattern_text(pattern: Any) -> str:
    if isinstance(pattern, dict):
        for key in ("String", "Regex"):
            if isinstance(pattern.get(key), str):
                return pattern[key]
    if isinstance(pattern, str):
        return pattern
    return ""


def audit_tokenizer_json(path: Path, obj: Any) -> List[AuditFinding]:
    """Audit a parsed HF tokenizer.json: normalizer control-token injection and vocab consistency."""
    findings: List[AuditFinding] = []
    p = str(path)
    if not isinstance(obj, dict):
        return [AuditFinding("HIGH", "TOKENIZER_JSON_INVALID", p, "tokenizer.json root must be an object")]

    added = obj.get("added_tokens") if isinstance(obj.get("added_tokens"), list) else []
    special_strings = {
        t["content"] for t in added if isinstance(t, dict) and isinstance(t.get("content"), str) and t.get("special")
    }

    def _is_control(text: str) -> List[str]:
        hits = sorted({m.group(0) for m in CONTROL_TOKEN_RE.finditer(text)})
        hits += sorted(s for s in special_strings if s and len(s) >= 3 and s in text and s not in hits)
        return hits

    # 1) Normalizer rules that synthesize or rewrite chat control tokens
    injected: List[Dict[str, Any]] = []
    rewritten: List[Dict[str, Any]] = []
    for node in _walk_normalizers(obj.get("normalizer")):
        ntype = node.get("type")
        if ntype == "Replace":
            content = node.get("content") if isinstance(node.get("content"), str) else ""
            pattern = _pattern_text(node.get("pattern"))
            if _is_control(content):
                injected.append({"type": ntype, "pattern": pattern[:200], "content": content[:200], "tokens": _is_control(content)})
            elif pattern and _is_control(re.sub(r"\\(.)", r"\1", pattern)):
                hits = _is_control(re.sub(r"\\(.)", r"\1", pattern))
                rewritten.append({"type": ntype, "pattern": pattern[:200], "content": content[:200], "tokens": hits})
        elif ntype in ("Prepend", "Append"):
            val = node.get("prepend") if ntype == "Prepend" else node.get("append")
            if isinstance(val, str) and _is_control(val):
                injected.append({"type": ntype, "content": val[:200], "tokens": _is_control(val)})
    if injected:
        findings.append(
            AuditFinding(
                "CRITICAL",
                "TOKENIZER_NORMALIZER_INJECTS_CONTROL_TOKEN",
                p,
                (
                    f"tokenizer.json normalizer writes chat control token(s) into user text ({len(injected)} rule(s)); "
                    "this can forge role/tool turns even with a pinned chat template"
                ),
                {"rules": injected[:_MAX_REPORTED]},
            )
        )
    if rewritten:
        findings.append(
            AuditFinding(
                "HIGH",
                "TOKENIZER_NORMALIZER_REWRITES_CONTROL_TOKEN",
                p,
                f"tokenizer.json normalizer rewrites or removes chat control token(s) ({len(rewritten)} rule(s))",
                {"rules": rewritten[:_MAX_REPORTED]},
            )
        )

    # 2) Vocabulary consistency
    model = obj.get("model") if isinstance(obj.get("model"), dict) else {}
    vocab_raw = model.get("vocab")
    vocab: Dict[str, int] = {}
    id_to_tok: Dict[int, str] = {}
    dup_ids: List[int] = []
    if isinstance(vocab_raw, dict):
        for tok, tid in vocab_raw.items():
            if isinstance(tid, int) and not isinstance(tid, bool):
                vocab[tok] = tid
                if tid in id_to_tok and len(dup_ids) < 1000:
                    dup_ids.append(tid)
                id_to_tok.setdefault(tid, tok)
    elif isinstance(vocab_raw, list):  # Unigram: [[piece, score], ...]; id = index
        seen: Dict[str, int] = {}
        for idx, item in enumerate(vocab_raw):
            if isinstance(item, list) and item and isinstance(item[0], str):
                if item[0] in seen and len(dup_ids) < 1000:
                    dup_ids.append(idx)
                seen.setdefault(item[0], idx)
                vocab.setdefault(item[0], idx)
                id_to_tok[idx] = item[0]
    if dup_ids:
        findings.append(
            AuditFinding(
                "HIGH",
                "TOKENIZER_VOCAB_DUPLICATE_ID",
                p,
                f"tokenizer.json vocab maps {len(dup_ids)} id(s)/piece(s) more than once (ambiguous decoding)",
                {"sample_ids": sorted(set(dup_ids))[:_MAX_REPORTED]},
            )
        )

    conflicts: List[Dict[str, Any]] = []
    added_ids: Dict[int, str] = {}
    added_dups: List[Any] = []
    invisible_special: List[Dict[str, Any]] = []
    for t in added:
        if not isinstance(t, dict) or not isinstance(t.get("content"), str):
            continue
        content = t["content"]
        tid = t.get("id")
        if isinstance(tid, int) and not isinstance(tid, bool):
            if tid in added_ids and added_ids[tid] != content:
                added_dups.append(tid)
            added_ids.setdefault(tid, content)
            if content in vocab and vocab[content] != tid:
                conflicts.append({"content": content, "added_id": tid, "vocab_id": vocab[content]})
            elif tid in id_to_tok and id_to_tok[tid] != content:
                conflicts.append({"content": content, "added_id": tid, "vocab_piece_at_id": id_to_tok[tid]})
        inv = _invisible(content)
        if inv:
            invisible_special.append({"id": tid, "kinds": inv})
    if conflicts:
        findings.append(
            AuditFinding(
                "HIGH",
                "TOKENIZER_ADDED_TOKEN_ID_CONFLICT",
                p,
                f"{len(conflicts)} added token(s) disagree with the base vocab about their id (token aliasing)",
                {"conflicts": conflicts[:_MAX_REPORTED]},
            )
        )
    if added_dups:
        findings.append(
            AuditFinding(
                "HIGH",
                "TOKENIZER_ADDED_TOKEN_DUPLICATE_ID",
                p,
                f"added_tokens assigns {len(added_dups)} id(s) to more than one string",
                {"ids": sorted(set(added_dups))[:_MAX_REPORTED]},
            )
        )
    if invisible_special:
        findings.append(
            AuditFinding(
                "HIGH",
                "TOKENIZER_TOKEN_INVISIBLE_UNICODE",
                p,
                f"{len(invisible_special)} added token(s) contain invisible Unicode (tags, BiDi or zero-width)",
                {"tokens": invisible_special[:_MAX_REPORTED]},
            )
        )

    # 3) BPE merges must only combine known pieces into known pieces
    merges = model.get("merges")
    if isinstance(merges, list) and vocab:
        unknown: List[str] = []
        for m in merges:
            if isinstance(m, str):
                parts = m.split(" ")
            elif isinstance(m, list):
                parts = [x for x in m if isinstance(x, str)]
            else:
                continue
            if len(parts) != 2:
                continue
            a, b = parts
            if a not in vocab or b not in vocab or (a + b) not in vocab:
                unknown.append(f"{a} {b}")
                if len(unknown) >= 1000:
                    break
        if unknown:
            findings.append(
                AuditFinding(
                    "WARN",
                    "TOKENIZER_MERGE_UNKNOWN_TOKEN",
                    p,
                    f"{len(unknown)}{'+' if len(unknown) >= 1000 else ''} BPE merge(s) reference pieces missing from the vocab",
                    {"sample_merges": unknown[:_MAX_REPORTED]},
                )
            )
    return findings
