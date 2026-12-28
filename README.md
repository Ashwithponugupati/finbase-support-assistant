# FinBase Support Assistant

A customer support assistant for a FinTech company. It answers questions from six FinBase policy PDFs using
retrieval-augmented generation (RAG), shows the exact source under every answer, and says so when the documents
do not contain the answer.

- **Live app:** _add the deployed URL_
- **Video:** _add the video URL_
- **API docs:** `/docs` on the running app

## Architecture

Documents → Preprocessing → Chunking → Embeddings → Vector store → Retriever → LLM → Checked answer with sources.
The full diagram is in [docs/architecture.md](docs/architecture.md).

| Part | Choice | Why |
|---|---|---|
| PDF reading | PyMuPDF | Text and table detection in one library |
| Embeddings | `BAAI/bge-small-en-v1.5` (384 dimensions, ONNX through fastembed) | Good at short question to passage search, runs on CPU without PyTorch |
| Vector store | FAISS `IndexFlatIP`, saved with JSON metadata | About 190 vectors, so exact search is instant; no server to host |
| Keyword search | BM25, a small implementation in `retriever.py` | Catches codes and names such as `U30` or `Luxe` |
| LLM | Any OpenAI-compatible API; tested with Llama 3.2 3B on Ollama | Free and local for development, hosted model by changing three variables |
| API and UI | FastAPI, React | One container serves both |

## How it works

### 1. Preprocessing (`app/ingest.py`)
Reading the PDFs showed four problems that would have damaged answers:

1. **₹ is extracted as the letter "I"** (`I25,000`). It is restored.
2. **Tables lose their columns.** Each row becomes `Tenure Bucket: 1 year to less than 2 years; Regular Customer Rate: 7.50%; ...`.
   A table that continues on the next page keeps its header.
3. **Most of the text is repeated.** Each PDF has about 14 "Standards N" sections with the same content, and its 100 FAQs
   are 10 questions repeated ten times. Copies would fill the top results, so they are merged and the number of copies is kept.
   A test checks that merged sections contain the same figures.
4. **FAQ entries carry internal codes** that match nothing a customer asks. They are removed from the FAQ text.

### 2. Chunking
Chunks follow the document: one per section or subsection, one per FAQ with its answer. Only sections over 1,200 characters
are split, between lines, with up to 100 characters of overlap. Every chunk keeps its file, page, section and category.

The first version used 900 characters. It cut the FD rate table in two and the assistant answered from the wrong tenure row.
Larger chunks kept the table whole but hid single facts: "minimum deposit of ₹1,000" was lost in the vector of the table.
The solution is small-to-big: pieces of about 350 characters, each with its headings, are embedded and searched, and the
full section they belong to is given to the LLM.

### 3. Retrieval (`app/retriever.py`)
The question is searched by meaning (FAISS) and by words (BM25 with a few customer synonyms). A chunk scores as well as its
best piece. Reciprocal rank fusion merges both lists and the top 4 chunks go to the LLM. A follow-up such as "What about
senior citizens?" is searched together with the previous question. Old answers are never used as facts.

### 4. Grounded answers (`app/assistant.py`)
1. If the best similarity is below 0.55, the app says it has no answer and does not call the LLM.
2. The prompt allows only the numbered passages and gives a fixed reply for "not found".
3. Every figure in the answer must exist in the passages. If one does not, the policy text is shown instead.
4. The source list is built from stored metadata. A citation that does not match the answer's wording is corrected.
5. If the LLM is down, the closest policy text is shown and labelled as such.

## Evaluation

`evaluation/questions.json` has 33 questions: factual, numerical, conditional, comparison, table, paraphrased, excluded and
unanswerable. `evaluation/holdout.json` has 9 more that were not used for tuning.

Retrieval, on the 27 answerable questions with hybrid search and k=4:

| Search over | Hit@4 | Precision@4 | Recall@4 | MRR |
|---|---|---|---|---|
| Pieces of 350 characters (used) | 1.00 | 0.46 | 0.94 | 0.92 |
| Whole chunks | 0.96 | 0.44 | 0.91 | 0.85 |

Answers, with Llama 3.2 (3B) running locally on a 4-core laptop:

| Set | Correct | Right citation | Grounded |
|---|---|---|---|
| Development | 26/33 | 29/33 | 32/33 |
| Holdout | 9/9 | 9/9 | 9/9 |

Median answer time was 29.9 s. Correctness is checked by expected facts in the answer, so it is a guide, not a human review.
An earlier version scored 28/33 on the development set. The new search finds the right section more often, but the small
model still misreads some of them.

Known failures: the minimum FD deposit, FD interest after 5 days, the late fee for ₹7,000, the lowest foreign currency fee,
the rate for CIBIL 760 (it read the 780+ tier), Bitcoin (it said "not found" instead of "not offered"), and a prompt injection
question, where it gave the real FD rate instead of refusing. For the six answerable ones a relevant section was in the
top 4, so a larger model is the first improvement to try.

## Run it

Needs Python 3.11 or newer, Node 20 or newer, and [Ollama](https://ollama.com) (or an API key for a hosted model).

```bash
ollama pull llama3.2
cd frontend && npm install && npm run build && cd ..
cd backend
python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

Open http://localhost:8000. The first start downloads the embedding model and builds the index, which takes a few minutes.
For frontend development run `npm run dev` in `frontend` as well.

```bash
python -m pytest -q               # tests, no LLM needed
python -m evaluation.retrieval    # retrieval metrics
python -m evaluation.answers      # full answers with the configured LLM
```

### Environment variables (`backend/.env`, see `.env.example`)

| Name | Default | Meaning |
|---|---|---|
| `LLM_BASE_URL` | `http://127.0.0.1:11434/v1` | OpenAI-compatible API address |
| `LLM_API_KEY` | `ollama` | Key for a hosted model |
| `LLM_MODEL` | `llama3.2` | Model name |
| `LLM_MAX_TOKENS` | `300` | Use about `1000` for reasoning models, which also spend tokens on thinking |
| `LLM_REASONING_EFFORT` | empty | `low` for reasoning models such as `openai/gpt-oss-120b` |
| `PIECE_SIZE` | `350` | Characters in each searched piece |
| `TOP_K` | `4` | Chunks sent to the LLM |
| `MIN_SIMILARITY` | `0.55` | Below this, no answer is attempted |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | `1200`, `100` | Characters |
| `EMBED_THREADS` | one per core | The Docker image uses `1` to stay within 512 MB of memory |
| `CORS_ORIGINS` | `http://localhost:5173` | Only needed if the frontend is hosted separately |

### Deploy
The `Dockerfile` builds the frontend, downloads the embedding model and builds the index, so no persistent disk is needed.
On any Docker host (for example Render), create a web service from this repository and set `LLM_BASE_URL`, `LLM_API_KEY` and
`LLM_MODEL` in its environment settings. `render.yaml` has these settings for Render and Groq; only the API key
is typed in the dashboard.

## API

`POST /api/chat`

```json
{"question": "What is the minimum FD deposit?", "conversation_id": "session_001"}
```

Returns `answer`, `status` (`answered`, `not_found` or `quoted`), `sources` (document, section, page, similarity, excerpt),
`confidence` and `note`. Also: `DELETE /api/conversations/{id}`, `GET /api/documents/{name}`, `GET /api/health`.

## Known limitations

- `confidence` is the similarity of the best passage, not the probability that the answer is right.
- The figure check catches invented numbers, not a real number used for the wrong case.
- Follow-ups are detected with simple rules; an unusual one may need the full question.
- Conversations are kept in memory and are lost on restart.
- The documents disagree in places. The loan FAQ cites Section 4.2 for foreclosure, but the rule is in Section 6.2. Two table
  cells are malformed in the PDFs (`₹5,00,0`, `₹1,00,0`) and are left as they are.

## With more time
A cross-encoder reranker, LLM query rewriting for follow-ups, streaming answers, stored conversations, and a larger
evaluation set written by someone else.
