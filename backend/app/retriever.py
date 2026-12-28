"""Hybrid search: FAISS (meaning) + BM25 (exact words), merged with reciprocal rank fusion."""
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass

import faiss
import numpy as np
from fastembed import TextEmbedding

from . import config, ingest
from .ingest import Chunk, split_text

STOPWORDS = set("""a an and are as at be by can could did do does for from get give has have how i if in is it
its me my of on or our please should so tell than that the their them there they this to under up us was we what
when where which who why will with would you your about any much many finbase""".split())

# Words customers use -> words the policies use. Only for the keyword half of the search.
SYNONYMS = {
    "close": "foreclosure closure", "closing": "foreclosure closure", "early": "premature foreclosure",
    "refund": "reversal reversed credited", "money": "amount", "break": "premature withdrawal",
    "fd": "fixed deposit", "abroad": "foreign international", "salary": "income", "stolen": "freeze lose",
    "lost": "freeze lose", "bitcoin": "cryptocurrency", "crypto": "cryptocurrency", "cibil": "credit score",
}


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9][a-z0-9.,]*", text.lower().replace("₹", ""))
    out = []
    for w in words:
        w = w.strip(".,")
        if w and w not in STOPWORDS:
            out.append(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w)
    return out


@dataclass
class Hit:
    chunk: Chunk
    similarity: float   # cosine, 0..1
    score: float        # fused rank score


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.counts = [Counter(d) for d in docs]
        self.lengths = [len(d) for d in docs]
        self.avg = sum(self.lengths) / len(docs)
        df = Counter(t for d in docs for t in set(d))
        self.idf = {t: math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.counts))
        for i, (count, length) in enumerate(zip(self.counts, self.lengths)):
            norm = self.k1 * (1 - self.b + self.b * length / self.avg)
            out[i] = sum(self.idf[t] * count[t] * (self.k1 + 1) / (count[t] + norm)
                         for t in query if t in count)
        return out


class Embedder:
    """bge models want an instruction in front of the question, not the documents."""
    PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model: str = config.EMBED_MODEL):
        self.model = TextEmbedding(model, cache_dir=config.EMBED_CACHE, threads=config.EMBED_THREADS,
                                   enable_cpu_mem_arena=False)   # frees memory after use; small servers need it
        self.prefix = self.PREFIX if "bge" in model else ""

    def documents(self, texts: list[str]) -> np.ndarray:
        return self._unit(list(self.model.embed(texts, batch_size=16)))

    def query(self, text: str) -> np.ndarray:
        return self._unit(list(self.model.embed([self.prefix + text])))

    @staticmethod
    def _unit(vectors) -> np.ndarray:
        v = np.asarray(vectors, dtype="float32")
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class Retriever:
    """Small-to-big: short pieces are searched, because one line about a minimum deposit gets lost
    in the vector of a whole table, but the full chunk is returned, so the LLM sees every row."""

    def __init__(self, chunks: list[Chunk], embedder: Embedder, vectors: np.ndarray | None = None,
                 piece_size: int = config.PIECE_SIZE):
        self.chunks, self.embedder = chunks, embedder
        pieces = [(i, f"{c.category} | {c.section}\n{part}") for i, c in enumerate(chunks)
                  for part in split_text(c.text, piece_size, 0)]
        self.owner = np.array([i for i, _ in pieces])   # piece -> chunk
        texts = [t for _, t in pieces]
        self.vectors = embedder.documents(texts) if vectors is None else vectors
        self.index = faiss.IndexFlatIP(self.vectors.shape[1])   # exact search; the set is small
        self.index.add(self.vectors)
        self.bm25 = BM25([tokens(t) for t in texts])

    def _best_piece(self, piece_scores: np.ndarray) -> np.ndarray:
        out = np.zeros(len(self.chunks))
        np.maximum.at(out, self.owner, piece_scores)
        return out

    def search(self, question: str, k: int = config.TOP_K, mode: str = "hybrid") -> list[Hit]:
        found, ids = self.index.search(self.embedder.query(question), len(self.owner))
        piece_sims = np.zeros(len(self.owner))
        piece_sims[ids[0]] = found[0]
        sims = self._best_piece(piece_sims)
        words = tokens(question)
        words += [w for t in words for w in tokens(SYNONYMS.get(t, ""))]
        keyword = self._best_piece(self.bm25.scores(words))

        fused = np.zeros(len(self.chunks))
        if mode in ("hybrid", "vector"):
            for rank, i in enumerate(np.argsort(-sims)[:20]):
                fused[i] += 1 / (60 + rank)
        if mode in ("hybrid", "keyword"):
            for rank, i in enumerate(np.argsort(-keyword)[:20]):
                if keyword[i] > 0:
                    fused[i] += 1 / (60 + rank)
        best = np.argsort(-fused, kind="stable")[:k]
        return [Hit(self.chunks[i], float(sims[i]), float(fused[i])) for i in best if fused[i] > 0]


def _signature() -> str:
    """Changes when a PDF, the pipeline code or a setting changes, so the index is rebuilt."""
    h = hashlib.sha256(f"{config.EMBED_MODEL}|{config.CHUNK_SIZE}|{config.CHUNK_OVERLAP}|{config.PIECE_SIZE}".encode())
    for path in [*sorted(config.DATA_DIR.glob("*.pdf")), ingest.__file__]:
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def load_retriever() -> Retriever:
    """Use the saved index when it is up to date, otherwise build and save it."""
    meta, vec = config.INDEX_DIR / "chunks.json", config.INDEX_DIR / "vectors.npy"
    signature, embedder = _signature(), Embedder()
    if meta.exists() and vec.exists():
        saved = json.loads(meta.read_text(encoding="utf-8"))
        if saved["signature"] == signature:
            return Retriever([Chunk(**c) for c in saved["chunks"]], embedder, np.load(vec))
    retriever = Retriever(ingest.load_chunks(), embedder)
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(vec, retriever.vectors)
    meta.write_text(json.dumps({"signature": signature, "chunks": [c.to_dict() for c in retriever.chunks]},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    return retriever
