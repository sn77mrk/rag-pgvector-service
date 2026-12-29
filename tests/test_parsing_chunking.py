import io

import pytest
from reportlab.pdfgen import canvas

from ragsvc.chunking import chunk_sections, ntokens
from ragsvc.parsing import Section, UnsupportedFormat, parse, parse_html, parse_markdown, parse_pdf

MD = """# Title
Intro text here.

## Setup
Install it. Then run it.

```python
# not a heading
x = 1
```
More setup text.
"""

HTML = """<html><head><title>t</title><style>p{color:red}</style></head><body>
<nav>menu items</nav><h1>Guide</h1><p>First paragraph.</p><script>var secret=1;</script>
<h2>Details</h2><p>Second <b>bold</b> paragraph.</p><ul><li>one</li><li>two</li></ul><footer>footer</footer></body></html>"""


def make_pdf(pages: list[str]) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    for text in pages:
        c.drawString(72, 750, text)
        c.showPage()
    c.save()
    return buf.getvalue()


def test_markdown_sections_and_code_fence():
    secs = parse_markdown(MD)
    assert [s.heading for s in secs] == ["Title", "Setup"]
    assert "# not a heading" in secs[1].text and "More setup text." in secs[1].text


def test_html_headings_and_noise_removed():
    secs = parse_html(HTML)
    assert [s.heading for s in secs] == ["Guide", "Details"]
    joined = " ".join(s.text for s in secs)
    assert "secret" not in joined and "menu items" not in joined and "footer" not in joined
    assert "Second bold paragraph." in secs[1].text and "one" in secs[1].text


def test_pdf_pages_and_errors():
    secs = parse_pdf(make_pdf(["First page text", "Second page text"]))
    assert [s.page for s in secs] == [1, 2] and "Second page" in secs[1].text
    with pytest.raises(UnsupportedFormat):
        parse_pdf(b"not a pdf at all")


def test_parse_dispatch_and_rejections():
    assert parse("a.md", MD.encode())[0].heading == "Title"
    with pytest.raises(UnsupportedFormat):
        parse("a.exe", b"x")
    with pytest.raises(UnsupportedFormat):
        parse("a.md", b"\xff\xfe\x00")


def test_chunks_respect_budget_and_never_cross_sections():
    secs = [Section(" ".join(f"Sentence number {i} is here." for i in range(40)), "A"), Section("Short one. Another short.", "B")]
    chunks = chunk_sections(secs, max_tokens=30, overlap=6)
    assert all(c.ntok <= 30 for c in chunks)
    assert {c.heading for c in chunks} == {"A", "B"}
    assert all("Short one" not in c.text for c in chunks if c.heading == "A")
    assert [c.ord for c in chunks] == list(range(len(chunks)))


def test_overlap_repeats_tail_sentence():
    text = " ".join(f"Sentence number {i} is here." for i in range(20))
    chunks = chunk_sections([Section(text, None)], max_tokens=30, overlap=10)
    assert len(chunks) > 2
    first_last = chunks[0].text.split(". ")[-1].rstrip(".")
    assert first_last.rstrip(".") in chunks[1].text


def test_long_sentence_is_split_and_invalid_params():
    chunks = chunk_sections([Section("word " * 300, None)], max_tokens=40, overlap=0)
    assert len(chunks) > 5 and all(c.ntok <= 40 for c in chunks)
    with pytest.raises(ValueError):
        chunk_sections([], max_tokens=10, overlap=10)
    assert chunk_sections([], 10, 0) == []


def test_ntokens_counts_long_words_more():
    assert ntokens("a b c") == 3 and ntokens("internationalization") == 2


def test_grounding_checker():
    from ragsvc.models import Hit
    from ragsvc.service import check_grounding
    hits = [Hit(chunk_id=1, document_id=1, source="s", content="The socket timeout limits how long a blocking call waits.", score=0)]
    assert check_grounding("The socket timeout limits how long a blocking call waits. [1]", hits)
    assert check_grounding("The socket timeout limits blocking calls [1].", hits)
    assert not check_grounding("The socket timeout limits blocking calls.", hits)               # no citation
    assert not check_grounding("The moon is made of cheese [1].", hits)                         # cited but unsupported
    assert not check_grounding("The socket timeout limits blocking calls [2].", hits)           # citation outside the context
    assert check_grounding("I cannot answer from the provided context.", hits)
    assert not check_grounding("", hits)
    assert check_grounding("The socket timeout limits blocking calls [1, 1].", hits)             # several numbers in one bracket
    assert not check_grounding("The socket timeout limits blocking calls [1, 2].", hits)
    assert not check_grounding("The moon is made of cheese. I cannot answer the rest.", hits)   # a refusal does not cover a claim
