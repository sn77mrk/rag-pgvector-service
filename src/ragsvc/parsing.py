"""Document parsing: Markdown, HTML and PDF -> sections with heading and page metadata."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass
from html.parser import HTMLParser


@dataclass(frozen=True)
class Section:
    text: str
    heading: str | None = None
    page: int | None = None


class UnsupportedFormat(ValueError):
    pass


_MD_HEAD = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


def parse_markdown(text: str) -> list[Section]:
    sections: list[Section] = []
    heading: str | None = None
    buf: list[str] = []
    in_code = False

    def flush() -> None:
        body = re.sub(r"\n{3,}", "\n\n", "\n".join(buf)).strip()
        if body:
            sections.append(Section(body, heading))
        buf.clear()

    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            buf.append(line)
            continue
        m = None if in_code else _MD_HEAD.match(line)
        if m:
            flush()
            heading = m.group(2)
        else:
            buf.append(line)
    flush()
    return sections


class _HTMLSections(HTMLParser):
    _SKIP = {"script", "style", "nav", "footer", "head", "noscript"}
    _HEAD = {"h1", "h2", "h3", "h4", "h5", "h6"}
    _BLOCK = {"p", "li", "div", "br", "tr", "pre", "section", "article", "ul", "ol", "table", "blockquote"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.sections: list[Section] = []
        self.heading: str | None = None
        self._buf: list[str] = []
        self._skip = 0
        self._in_head = False
        self._head_buf: list[str] = []

    def _flush(self) -> None:
        body = re.sub(r"[ \t]+", " ", "".join(self._buf))
        body = re.sub(r"\n\s*\n+", "\n\n", body).strip()
        if body:
            self.sections.append(Section(body, self.heading))
        self._buf = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP:
            self._skip += 1
        elif tag in self._HEAD:
            self._flush()
            self._in_head = True
            self._head_buf = []
        elif tag in self._BLOCK:
            self._buf.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skip:
            self._skip -= 1
        elif tag in self._HEAD:
            self.heading = " ".join("".join(self._head_buf).split()) or None
            self._in_head = False
        elif tag in self._BLOCK:
            self._buf.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        (self._head_buf if self._in_head else self._buf).append(data)

    def close(self) -> None:
        super().close()
        self._flush()


def parse_html(text: str) -> list[Section]:
    p = _HTMLSections()
    p.feed(text)
    p.close()
    return p.sections


def parse_pdf(data: bytes) -> list[Section]:
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(io.BytesIO(data))
        pages = [(i + 1, (pg.extract_text() or "").replace("\0", "").strip()) for i, pg in enumerate(reader.pages)]
    except (PyPdfError, ValueError) as e:
        raise UnsupportedFormat(f"unreadable PDF: {e}") from e
    return [Section(t, None, n) for n, t in pages if t]


def parse(filename: str, data: bytes) -> list[Section]:
    name = filename.lower()
    if name.endswith(".pdf"):
        return parse_pdf(data)
    try:
        text = data.decode("utf-8").replace("\0", "")       # Postgres text cannot hold NUL characters
    except UnicodeDecodeError as e:
        raise UnsupportedFormat("text files must be UTF-8") from e
    if name.endswith((".md", ".markdown", ".txt")):
        return parse_markdown(text)
    if name.endswith((".html", ".htm")):
        return parse_html(text)
    raise UnsupportedFormat(f"unsupported file type: {filename}")
