"""Heading-aware chunking with a word-token budget and overlap."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .parsing import Section

_SENT = re.compile(r"(?<=[.!?])\s+|\n{2,}")


@dataclass(frozen=True)
class Chunk:
    ord: int
    text: str
    ntok: int
    heading: str | None
    page: int | None


def ntokens(text: str) -> int:
    """Cheap token estimate used for budgets: words, with long words counted as several tokens."""
    return sum(1 + len(w) // 12 for w in text.split())


def chunk_sections(sections: list[Section], max_tokens: int = 120, overlap: int = 20) -> list[Chunk]:
    """Pack whole sentences into chunks of <= max_tokens; never cross a section (heading / page) boundary.
    The last sentences of a chunk are repeated at the start of the next one (overlap, in tokens, best effort).
    A sentence longer than max_tokens is split on words."""
    if max_tokens < 1 or not 0 <= overlap < max_tokens:
        raise ValueError("need max_tokens >= 1 and 0 <= overlap < max_tokens")
    out: list[Chunk] = []
    for sec in sections:
        sents: list[str] = []
        for s in _SENT.split(sec.text):
            s = s.strip()
            if not s:
                continue
            if ntokens(s) > max_tokens:
                words = s.split(); cur: list[str] = []
                for w in words:
                    if ntokens(" ".join(cur + [w])) > max_tokens and cur:
                        sents.append(" ".join(cur)); cur = []
                    cur.append(w)
                if cur:
                    sents.append(" ".join(cur))
            else:
                sents.append(s)
        cur_s: list[str] = []
        cur_n = 0
        for s in sents:
            n = ntokens(s)
            if cur_s and cur_n + n > max_tokens:
                out.append(Chunk(len(out), " ".join(cur_s), cur_n, sec.heading, sec.page))
                tail: list[str] = []
                t = 0
                for prev in reversed(cur_s):
                    pn = ntokens(prev)
                    if t + pn > overlap:
                        break
                    tail.insert(0, prev); t += pn
                cur_s, cur_n = tail, t
            cur_s.append(s); cur_n += n
        if cur_s and (not out or " ".join(cur_s) != out[-1].text):
            out.append(Chunk(len(out), " ".join(cur_s), cur_n, sec.heading, sec.page))
    return out
