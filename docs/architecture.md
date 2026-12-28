# Architecture

```mermaid
flowchart TD
  subgraph Ingestion [Ingestion: runs when a PDF, setting or the pipeline changes]
    P[6 FinBase PDFs] --> X[Extract text and tables<br/>PyMuPDF]
    X --> C[Clean: restore ₹, join lines,<br/>label table cells]
    C --> S[Split by section and FAQ,<br/>merge exact copies]
    S --> E[Embed small pieces<br/>bge-small-en-v1.5]
    E --> V[(FAISS index<br/>+ metadata)]
    S --> B[(BM25 index)]
  end
  subgraph Query [Every question]
    U[React chat] -->|POST /api/chat| F[FastAPI]
    F --> Q[Follow-up? add the previous question]
    Q --> R[Hybrid search:<br/>FAISS + BM25, rank fusion]
    V --> R
    B --> R
    R --> T{Similar enough?}
    T -- no --> N[Not in our documents]
    T -- yes --> L[LLM with grounded prompt]
    L --> G{All figures in<br/>the passages?}
    G -- no --> K[Quote the policy text]
    G -- yes --> A[Answer + cited sources]
  end
  N --> U
  K --> U
  A --> U
```
