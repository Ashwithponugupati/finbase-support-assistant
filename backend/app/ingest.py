"""PDF -> clean, section-aware chunks with metadata.

What the FinBase PDFs need:
* the rupee sign is extracted as the letter "I" (I25,000), so it is restored;
* tables lose their columns in plain text, so each row becomes "Header: value; ...";
* 14 or so "Standards N" sections per file are copies that differ only in numbering,
  and the 100 FAQs are a few questions repeated. Copies are merged into one chunk that
  remembers every place it appeared, otherwise they crowd real answers out of the top-k.
"""
import os
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import pymupdf

from . import config

CATEGORIES = {
    "sample_1.pdf": "Fixed Deposits & Wealth",
    "sample_2.pdf": "Payments & UPI",
    "sample_3.pdf": "Credit Cards",
    "sample_4.pdf": "Savings Accounts",
    "sample_5.pdf": "Personal Loans",
    "sample_6.pdf": "KYC & Security",
}

SECTION = re.compile(r"^Section (\d+): (.+)$")
SUBSECTION = re.compile(r"^(?:Section )?(\d+\.\d+):? ([A-Z].{3,90})$")
FAQ = re.compile(r"^Q(\d{3}): (.+)$")


@dataclass
class Chunk:
    text: str
    document: str          # file name
    title: str             # document title
    category: str
    section: str           # e.g. "Section 6.2: Foreclosure Charges & Rules"
    page: int
    kind: str = "policy"   # policy | faq
    also_in: list[str] = field(default_factory=list)  # merged copies

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def embed_text(self) -> str:
        """Text used for search: the headings give short chunks their context."""
        return f"{self.category} | {self.section}\n{self.text}"


def clean(text: str) -> str:
    text = re.sub(r"(?<![A-Za-z0-9])I(?=\d)", "₹", text)  # I25,000 -> ₹25,000
    text = text.replace("**", "").replace("`", "")
    return re.sub(r"[ \t]+", " ", text).strip()


def table_rows(rows: list[list[str]], header: list[str]) -> list[str]:
    return ["- " + "; ".join(f"{h}: {v}" for h, v in zip(header, row) if v) for row in rows]


def read_lines(path: Path) -> list[tuple[int, str]]:
    """(page, line) for the whole file, with tables turned into labelled rows."""
    out: list[tuple[int, str]] = []
    header: list[str] = []
    after_table = False
    for page_no, page in enumerate(pymupdf.open(path), start=1):
        tables = page.find_tables().tables if page.get_drawings() else []  # table borders are drawings
        items = []
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                x, y = line["bbox"][0], (line["bbox"][1] + line["bbox"][3]) / 2
                if any(t.bbox[1] <= y <= t.bbox[3] for t in tables):
                    continue
                items.append((y, x, "".join(s["text"] for s in line["spans"])))
        items += [(t.bbox[1], 0, t) for t in tables]
        for _, _, item in sorted(items, key=lambda i: (round(i[0]), i[1])):
            if isinstance(item, str):
                if clean(item):
                    out.append((page_no, clean(item)))
                    after_table = False
                continue
            rows = [[clean((c or "").replace("\n", " ")) for c in r] for r in item.extract()]
            # A table continued from the previous page has no header row of its own.
            continued = after_table and len(rows[0]) == len(header)
            if not continued:
                header, rows = rows[0], rows[1:]
            out += [(page_no, r) for r in table_rows(rows, header)]
            after_table = True
    return out


def join_wrapped(lines: list[str]) -> str:
    """Undo PDF line wrapping: a line that starts no new item continues the last one."""
    out: list[str] = []
    for line in lines:
        starts_item = re.match(r"^(•|- |\d\.\s|\(?\d+\))", line)
        if out and not starts_item and not out[-1].endswith((".", ":")) and not out[-1].startswith("- "):
            out[-1] += " " + line
        else:
            out.append(line)
    return "\n".join(out)


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split on line boundaries, repeating the last short line(s) as overlap."""
    parts, current = [], []
    for line in text.split("\n"):
        if current and sum(map(len, current)) + len(line) > size:
            parts.append("\n".join(current))
            tail: list[str] = []
            while current and sum(map(len, tail)) + len(current[-1]) <= overlap:
                tail.insert(0, current.pop())
            current = tail
        current.append(line)
    last = "\n".join(current)
    if parts and len(last) < size / 3:   # do not leave a lone table row on its own
        parts[-1] += last.removeprefix(parts[-1].split("\n")[-1]) if last.startswith(parts[-1].split("\n")[-1]) else "\n" + last
        return parts
    return parts + [last]


def sections(lines: list[tuple[int, str]]):
    """Yield (kind, heading, page, body lines)."""
    kind, heading, page, body = "policy", "Document information", 1, []
    parent = ""
    for page_no, line in lines:
        if line.startswith("• [Section"):        # table of contents
            continue
        sec, sub, faq = SECTION.match(line), SUBSECTION.match(line), FAQ.match(line)
        if not (sec or sub or faq):
            body.append(line)
            continue
        if body:
            yield kind, heading, page, body
        page, body = page_no, []
        if sec:
            kind, parent = "policy", line
            heading = line
        elif sub:
            kind, heading = "policy", f"Section {sub[1]}: {sub[2]}"
            if parent:
                heading += f" ({parent.split(': ', 1)[1]})"
        else:
            kind, heading, body = "faq", f"FAQ Q{faq[1]}", [faq[2]]
    if body:
        yield kind, heading, page, body


def faq_text(body: list[str]) -> str:
    """Question and answer only; the bullets under every FAQ are internal codes."""
    text = " ".join(body).split(" •")[0]
    text = re.sub(r"\s*\((?:[A-Za-z]+ ){1,4}(?:case )?\d+\)", "", text, count=1)
    text = re.sub(r"\s*\[Reference [^\]]*\]\.?", "", text)
    question, mark, answer = text.partition("? ")
    return f"Q: {question}{mark.strip()}\nA: {answer}" if mark else text


def fingerprint(kind: str, heading: str, text: str) -> str:
    """Equal for copies. "... Standards 7", "... Standards 8" are the same section with new
    numbering (tests/test_ingest.py checks that), so their heading alone identifies them."""
    if kind == "policy" and re.search(r"Standards \d+$", heading):
        return re.sub(r"\d+", "", heading)
    return text


@lru_cache(maxsize=2)
def read_all(data_dir: Path) -> dict[Path, list[tuple[int, str]]]:
    """Finding tables is slow, so the files are read in parallel and only once per process."""
    files = sorted(data_dir.glob("*.pdf"))
    if not files:
        raise FileNotFoundError(f"No PDF files in {data_dir}")
    with ProcessPoolExecutor(min(len(files), os.cpu_count() or 1, 4)) as pool:
        return dict(zip(files, pool.map(read_lines, files)))


def load_chunks(size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP,
                data_dir: Path = config.DATA_DIR, merge_copies: bool = True) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path, lines in read_all(data_dir).items():
        title = lines[0][1] if lines[1][1].startswith("Document Code") else f"{lines[0][1]} {lines[1][1]}"
        seen: dict[str, list[Chunk]] = {}
        for kind, heading, page, body in sections(lines):
            text = faq_text(body) if kind == "faq" else join_wrapped(body)
            key = fingerprint(kind, heading, text)
            if merge_copies and key in seen:
                for chunk in seen[key]:
                    chunk.also_in.append(f"{heading.split(':')[0]} (p. {page})")
                continue
            made = [Chunk(part, path.name, title, CATEGORIES.get(path.name, title), heading, page, kind)
                    for part in split_text(text, size, overlap)]
            seen[key] = made
            chunks += made
    return chunks


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    for c in load_chunks():
        print(f"\n=== {c.document} p{c.page} {c.kind} | {c.section} | copies: {len(c.also_in)}\n{c.text}")
