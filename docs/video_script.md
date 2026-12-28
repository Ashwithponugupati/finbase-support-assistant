# 5-minute video plan

Record the app and this repository. Say it in your own words; do not read it out.

| Time | Show | Say |
|---|---|---|
| 0:00 | App home | FinBase customers ask about deposits, UPI, cards, savings, loans and KYC. Wrong numbers are costly, so every answer must come from the six PDFs and show its source. |
| 0:30 | `docs/architecture.md` | Left side runs once: read, clean, chunk, embed, store. Right side runs per question: search, check, LLM, check again. |
| 1:10 | A PDF page, then `ingest.py` | The rupee sign came out as "I", tables lost their columns, and most text was repeated. I fixed the first two and merged the copies. |
| 1:50 | `load_chunks` | One chunk per section or FAQ, not fixed-size pieces. Small chunks cut the FD table and gave a wrong rate; big ones hid single facts. So I search small pieces and give the LLM the whole section. |
| 2:15 | `retriever.py` | bge-small runs on CPU. FAISS finds meaning, BM25 finds exact words like U30, rank fusion joins them. |
| 2:40 | `assistant.py`, SYSTEM prompt | Passages only, fixed "not found" reply, and a check that every figure exists in the source. |
| 3:05 | README results | Retrieval and answer results, and the questions it still gets wrong. |
| 3:35 | Live demo | 1) FD minimum. 2) Foreclosure within 18 months, open the source. 3) A follow-up. 4) 30-year home loan: it refuses. |
| 4:30 | README limitations | Trade-off: a small local model is free but slower and weaker. Next: reranker, streaming, bigger evaluation set. |

## Questions you may be asked

- **Why RAG and not only an LLM?** The model does not know FinBase's policies and would guess.
- **Why FAISS and not Chroma?** About 190 vectors; exact search in memory is enough and needs no server.
- **What is an embedding?** A list of 384 numbers for a text; texts with similar meaning get close numbers.
- **What is rank fusion?** Each search gives `1 / (60 + rank)` points to a chunk; the points are added.
- **What is Hit@4 and MRR?** Hit@4: was a right chunk in the top 4? MRR: how high was the first right one?
- **How do you stop hallucination?** Similarity limit, strict prompt, figure check, sources from metadata.
- **What can still go wrong?** A real figure used for the wrong case, for example the wrong CIBIL range.
