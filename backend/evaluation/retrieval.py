"""Retrieval metrics without the LLM, for several configurations.  python -m evaluation.retrieval"""
import json
import sys
from pathlib import Path

from app import config, ingest
from app.retriever import Embedder, Retriever

QUESTIONS = json.loads((Path(__file__).parent / "questions.json").read_text(encoding="utf-8"))


def relevant(chunk, item) -> bool:
    return chunk.document == item["doc"] and any(s in chunk.section + ":" for s in item["sections"])


def metrics(r: Retriever, k: int, mode: str, items=None) -> dict:
    items = [i for i in (items or QUESTIONS) if "doc" in i]
    hit = mrr = precision = recall = 0.0
    for item in items:
        hits = r.search(item["q"], k, mode)
        good = [relevant(h.chunk, item) for h in hits]
        sections = {s for s in item["sections"] if any(s in c.section + ":" and c.document == item["doc"] for c in r.chunks)}
        found = {s for s in sections for h in hits if h.chunk.document == item["doc"] and s in h.chunk.section + ":"}
        hit += any(good)
        mrr += next((1 / (n + 1) for n, g in enumerate(good) if g), 0)
        precision += sum(good) / k
        recall += len(found) / max(1, len(sections))
    n = len(items)
    return {"hit": hit / n, "precision": precision / n, "recall": recall / n, "mrr": mrr / n}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    embedder = Embedder()
    print("| Search over | Vectors | k | Hit@k | Precision@k | Recall@k | MRR |\n|---|---|---|---|---|---|---|")
    chunks = ingest.load_chunks()
    built = {f"pieces of {size}" if size < 5000 else "whole chunks": Retriever(chunks, embedder, piece_size=size)
             for size in (config.PIECE_SIZE, 200, 5000)}
    for name, r in built.items():
        first = r is next(iter(built.values()))
        for mode in ("vector", "keyword", "hybrid") if first else ("hybrid",):
            for k in ((3, 4, 5) if first and mode == "hybrid" else (4,)):
                m = metrics(r, k, mode)
                print(f"| {name}, {mode} | {len(r.owner)} | {k} | {m['hit']:.2f} | {m['precision']:.2f} | {m['recall']:.2f} | {m['mrr']:.2f} |")
    r = next(iter(built.values()))
    print("\nBest similarity per question (for the abstain threshold):")
    for i in QUESTIONS:
        h = r.search(i["q"], 4)
        good = "-" if "doc" not in i else str([relevant(x.chunk, i) for x in h].count(True))
        print(f"{max(x.similarity for x in h):.2f} rel={good} {i['type']:15} {i['q'][:60]:60} -> {h[0].chunk.document} {h[0].chunk.section[:45]}")


if __name__ == "__main__":
    main()
