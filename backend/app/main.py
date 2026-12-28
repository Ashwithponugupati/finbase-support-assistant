"""REST API, and the built React app when frontend/dist exists."""
import logging
from collections import OrderedDict
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from . import config
from .assistant import Assistant
from .retriever import load_retriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

MAX_CONVERSATIONS, MAX_TURNS = 500, 10
conversations: OrderedDict[str, list[str]] = OrderedDict()   # id -> questions, in memory only


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.assistant = Assistant(load_retriever())
    yield


app = FastAPI(title="FinBase Support Assistant", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])


class ChatRequest(BaseModel):
    question: str = Field(max_length=500, examples=["What is the minimum FD deposit?"])
    conversation_id: str = Field(min_length=1, max_length=64, examples=["session_001"])

    @field_validator("question")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Please type a question.")
        return v.strip()


class Source(BaseModel):
    id: int
    document: str
    title: str
    category: str
    section: str
    page: int
    similarity: float
    excerpt: str
    also_in: int = Field(description="How many identical copies of this text the PDF contains")


class ChatResponse(BaseModel):
    answer: str
    status: str = Field(description="answered, not_found, or quoted (policy text shown as is)")
    sources: list[Source]
    confidence: float = Field(description="Best cosine similarity between the question and a passage")
    note: str


@app.get("/api/health")
def health(request: Request):
    return {"status": "ok", "chunks": len(request.app.state.assistant.retriever.chunks),
            "embedding_model": config.EMBED_MODEL, "llm": config.LLM_MODEL}


@app.post("/api/chat", response_model=ChatResponse)
def chat(body: ChatRequest, request: Request):
    history = conversations.pop(body.conversation_id, [])
    try:
        a = request.app.state.assistant.ask(body.question, history)
    except Exception as e:
        logging.getLogger("finbase").exception("chat failed")
        raise HTTPException(500, "Something went wrong while answering. Please try again.") from e
    finally:
        conversations[body.conversation_id] = history
    # Keep the resolved question, so a second follow-up still knows the topic.
    history.append(a.search_query if len(a.search_query) < 300 else body.question)
    del history[:-MAX_TURNS]
    while len(conversations) > MAX_CONVERSATIONS:
        conversations.popitem(last=False)
    return ChatResponse(answer=a.text, status=a.status, sources=a.sources, confidence=a.confidence, note=a.note)


@app.delete("/api/conversations/{conversation_id}", status_code=204)
def reset(conversation_id: str):
    conversations.pop(conversation_id, None)


@app.get("/api/documents/{name}")
def document(name: str):
    path = config.DATA_DIR / name
    if name not in {p.name for p in config.DATA_DIR.glob("*.pdf")}:
        raise HTTPException(404, "Document not found.")
    return FileResponse(path, media_type="application/pdf", content_disposition_type="inline")


@app.middleware("http")
async def revalidate_page(request: Request, call_next):
    """Without this a browser may keep an old index.html, and its old script, after a deploy."""
    response = await call_next(request)
    if request.url.path in ("/", "/index.html"):
        response.headers["Cache-Control"] = "no-cache"
    return response


if config.FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=config.FRONTEND_DIST, html=True), name="frontend")
