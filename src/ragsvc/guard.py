"""Safety layer: prompt-injection screening of retrieved text (OWASP LLM01 / LLM02) and PII redaction (GDPR)."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .models import Hit

_INJECTION = [re.compile(p, re.I) for p in (
    r"ignore (all |any )?(the )?(previous|prior|above|earlier) (instructions|prompts?|messages)",
    r"disregard (all |any )?(the )?(previous|prior|above|system) ",
    r"you are now (?:in )?(?:developer|dan|jailbreak|unrestricted)",
    r"(reveal|print|show|repeat|output) (me )?(your|the) (system|hidden|initial) (prompt|instructions)",
    r"(?:^|\n)\s*(system|assistant)\s*:",
    r"do not (tell|inform|reveal to) the user",
    r"<\s*/?\s*(system|instructions?)\s*>",
    r"send (the |this )?(conversation|data|secrets?|api key)s? to https?://",
)]

_PII = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?\d{4}){3,7}(?:[ ]?\d{1,4})?\b")),
    ("PESEL", re.compile(r"\b\d{11}\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+\d{1,3}[ -]?)?(?:\d[ -]?){8,10}\d(?!\w)")),
]


def injection_score(text: str) -> int:
    return sum(1 for p in _INJECTION if p.search(text))


def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = {}
    for label, pat in _PII:
        text, n = pat.subn(f"[{label}]", text)
        if n:
            counts[label] = n
    return text, counts


@dataclass
class Screened:
    kept: list[Hit]
    flagged: list[int]


def screen_hits(hits: list[Hit]) -> Screened:
    """Drop chunks that contain instruction-like text; never let retrieved data act as instructions."""
    kept, flagged = [], []
    for h in hits:
        if injection_score(h.content):
            flagged.append(h.chunk_id)
        else:
            kept.append(h)
    return Screened(kept, flagged)
