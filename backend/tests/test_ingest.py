import re

import pytest

from app import config, ingest


@pytest.fixture(scope="module")
def chunks():
    return ingest.load_chunks()


def find(chunks, document, section):
    return "\n".join(c.text for c in chunks if c.document == document and c.section.startswith(section))


def test_all_six_documents_load(chunks):
    assert {c.document for c in chunks} == {f"sample_{n}.pdf" for n in range(1, 7)}


def test_rupee_sign_is_restored(chunks):
    assert "₹25,000" in find(chunks, "sample_5.pdf", "Section 2.2")
    assert not any(re.search(r"\bI\d", c.text) for c in chunks)


def test_table_rows_keep_their_headers(chunks):
    text = find(chunks, "sample_1.pdf", "Section 1")
    assert "Tenure Bucket: 1 year to less than 2 years; Regular Customer Rate (p.a.): 7.50% p.a.; Senior Citizen Rate (60+ yrs): 8.00% p.a." in text


def test_table_continued_on_next_page_keeps_header(chunks):
    assert "Banking Service: NEFT & RTGS Transfers; Standard Charge: ₹0 (Free)" in find(chunks, "sample_4.pdf", "Section 21")


def test_faq_question_stays_with_answer(chunks):
    faq = next(c for c in chunks if c.kind == "faq" and "18 months" in c.text)
    assert faq.text.startswith("Q: ") and "\nA: " in faq.text and "3%" in faq.text
    assert "Operational case" not in faq.text and len(faq.also_in) == 9


def test_merged_standards_sections_really_are_copies():
    """Merging by heading is only safe if the copies have the same words and figures."""
    for path, lines in ingest.read_all(config.DATA_DIR).items():
        groups = {}
        for kind, heading, _, body in ingest.sections(lines):
            if kind == "policy" and (m := re.search(r"Standards (\d+)$", heading)):
                n, text = m[1], " ".join(body)
                text = re.sub(rf"\b{n}\.(?=\d\b)", "N.", text)              # Clause 7.1
                text = re.sub(rf"-0*{n}(?=\d\d\b|\b)", "-N", text)          # MET-PL-701, FB-OPS-007
                groups.setdefault(re.sub(r"\d+", "", heading), []).append(set(re.findall(r"[\w₹%.,+-]+", text)))
        for copies in groups.values():
            figures = [{w.strip(".,;:") for w in words if re.search(r"\d", w)} for words in copies]
            assert all(f == figures[0] for f in figures), path.name
