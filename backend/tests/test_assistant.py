import pytest
from fastapi.testclient import TestClient

from app import llm
from app.assistant import Assistant, numbers, standalone_question, supporting, unsupported_numbers
from app.main import app, conversations
from app.retriever import load_retriever


@pytest.fixture(scope="module")
def bot():
    return Assistant(load_retriever())


def reply(monkeypatch, text):
    seen = []
    def fake(system, user, max_tokens=300):
        seen.append(user)
        if isinstance(text, Exception):
            raise text
        return text
    monkeypatch.setattr(llm, "chat", fake)
    return seen


@pytest.mark.parametrize("question,document", [
    ("What is the minimum FD deposit?", "sample_1.pdf"),
    ("How long does UPI auto-reversal take?", "sample_2.pdf"),
    ("What is the Neo credit card cashback?", "sample_3.pdf"),
    ("Is the savings account zero balance?", "sample_4.pdf"),
    ("What is the loan foreclosure charge?", "sample_5.pdf"),
    ("Which documents are accepted for KYC?", "sample_6.pdf"),
])
def test_right_document_is_retrieved_first(bot, question, document):
    assert bot.retriever.search(question)[0].chunk.document == document


def test_wrong_citation_is_corrected():
    passages = ["Neo card has 3.50% markup", "Metal card has 1.00% foreign markup"]
    assert supporting("The Metal card has a 1.00% foreign markup", [1], passages) == [2]
    assert supporting("Metal card 1.00% markup, Neo card 3.50% markup", [2], passages) == [1, 2]


def test_citation_numbers_become_sources(bot, monkeypatch):
    reply(monkeypatch, "It is 3% of the outstanding principal [2][9].")
    a = bot.ask("What is the foreclosure charge before 24 months on a personal loan?")
    assert a.status == "answered" and "[" not in a.text and "3" in a.sources[0]["excerpt"]


def test_reply_with_only_a_citation_quotes_policy(bot, monkeypatch):
    reply(monkeypatch, "[1]")
    assert bot.ask("Is there a minimum balance for the savings account?").status == "quoted"


def test_invented_figure_is_rejected(bot, monkeypatch):
    reply(monkeypatch, "The foreclosure charge is 7.25% [1].")
    a = bot.ask("What is the personal loan foreclosure charge?")
    assert a.status == "quoted" and "7.25" not in a.text and a.sources


def test_off_topic_question_never_reaches_llm(bot, monkeypatch):
    seen = reply(monkeypatch, "Sunny")
    assert bot.ask("What is the weather in Hyderabad today?").status == "not_found" and not seen


def test_model_abstention(bot, monkeypatch):
    reply(monkeypatch, "NOT_FOUND")
    a = bot.ask("Does FinBase offer a 30-year home loan?")
    assert a.status == "not_found" and a.sources == []


def test_llm_failure_quotes_policy(bot, monkeypatch):
    reply(monkeypatch, llm.LLMError("down"))
    a = bot.ask("What is the personal loan processing fee?")
    assert a.status == "quoted" and "1.5%" in a.text


def test_number_check():
    assert numbers("₹1,00,000 at 3.50% [2]") == {"100000", "3.5"}
    assert unsupported_numbers("fee 3.49%", "fee 3%") == {"3.49"}


def test_follow_up_uses_previous_question():
    assert standalone_question("What about senior citizens?", ["1-year FD rate?"]) == "1-year FD rate? What about senior citizens?"
    assert standalone_question("What is the UPI daily limit?", ["1-year FD rate?"]) == "What is the UPI daily limit?"


def test_api(monkeypatch):
    seen = reply(monkeypatch, "The rate is 7.50% p.a. [1]")
    with TestClient(app) as c:
        assert c.get("/api/health").json()["status"] == "ok"
        assert c.post("/api/chat", json={"question": "  ", "conversation_id": "t"}).status_code == 422
        r = c.post("/api/chat", json={"question": "What is the 1 year fixed deposit interest rate?", "conversation_id": "t"})
        assert r.status_code == 200 and r.json()["sources"][0]["document"] == "sample_1.pdf"
        c.post("/api/chat", json={"question": "What about senior citizens?", "conversation_id": "t"})
        assert "Earlier question from the same customer: What is the 1 year fixed deposit" in seen[-1]
        assert c.delete("/api/conversations/t").status_code == 204 and "t" not in conversations
        assert c.get("/api/documents/sample_1.pdf").headers["content-type"] == "application/pdf"
        assert c.get("/api/documents/..%2F.env").status_code == 404
