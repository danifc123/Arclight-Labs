# Compass — Arclight Labs Research Copilot

**Compass** is a Retrieval-Augmented Generation (RAG) system that lets researchers ask
natural-language questions about AI/ML papers and get answers grounded in the source
text, with citations back to the paper they came from.

It's framed as an internal tool built by **Arclight Labs**, a fictional AI research lab
whose scientists were drowning in arXiv papers on retrieval-augmented generation, LLMs,
and embeddings. The framing is fictional; the data and the retrieval/evaluation pipeline
are not — every paper indexed is a real, publicly available arXiv paper.

## Why this project exists

Most RAG demos stop at "it answers questions." Compass is built to answer a harder
question: **which RAG design choices actually matter, and by how much?** The goal is
an evaluation harness that compares chunking strategies, embedding models,
and retrieval settings (`k`, reranking on/off) against each other on faithfulness and
retrieval quality — not just vibes.

## Architecture

```
                    ┌───────────────────────────┐
                    │   Frontend (Next.js)       │
                    │   Compass chat UI           │
                    └──────────────┬──────────────┘
                                   │ HTTP (REST)
                    ┌──────────────▼──────────────┐
                    │   Backend (FastAPI)          │
                    │   /chat   /health             │
                    └──────────────┬──────────────┘
                                   │
        ┌──────────────────┬──────┴───────────┬──────────────────┐
        │                  │                  │                  │
┌───────▼────────┐ ┌───────▼────────┐ ┌───────▼────────┐ ┌───────▼────────┐
│   Ingestion      │ │   Retrieval      │ │   Generation     │ │   Evaluation     │
│ arXiv → text →   │ │ embed query →    │ │ context + query  │ │ RAGAS metrics:   │
│ chunks →         │ │ vector search    │ │ → LLM → cited    │ │ faithfulness,    │
│ embeddings       │ │ (+ optional      │ │ answer           │ │ context recall,  │
│                  │ │ rerank)          │ │                  │ │ across strategies│
└────────┬─────────┘ └────────┬─────────┘ └──────────────────┘ └──────────────────┘
         │                    │
         └──────────┬─────────┘
                     │
           ┌─────────▼──────────┐
           │  ChromaDB (local)   │
           │  persistent vector  │
           │  store               │
           └──────────────────────┘
```

## Stack

| Layer | Choice | Why |
|---|---|---|
| Backend | Python, FastAPI | async-friendly, typed, standard for ML-adjacent services |
| Embeddings | `sentence-transformers` (local) | no API cost, runs fully offline, good baseline quality |
| Vector store | ChromaDB (local, persistent) | zero external infra to get started; swappable for Qdrant later |
| Orchestration | LangChain | text splitting, document loaders, chain composition |
| Evaluation | RAGAS | standard faithfulness / context-recall metrics for RAG |
| Frontend | Next.js, React, Tailwind | production-grade chat UI, not just a notebook demo |

## Status

| Stage | State |
|---|---|
| Ingestion (arXiv → chunks → embeddings → ChromaDB) | Implemented; numbered reference lists are filtered out |
| Retrieval (vector search) | Implemented |
| Generation with cited answers (Ollama or OpenAI) | Implemented, unit tested and tried once with Ollama (llama3.1); answer quality not evaluated |
| Reranking | Planned |
| Evaluation harness (RAGAS) | Planned |
| Chat UI (Next.js) | Planned; only a placeholder page exists |

### Cited answers

`POST /chat` returns `answer`, `citations` (label, paper, chunk and arXiv link), `sources`
and `answer_status`:

- `answered`: the answer cites at least one retrieved excerpt. Labels that point to
  excerpts that were not retrieved are removed.
- `no_grounded_answer`: nothing was retrieved, the model said the excerpts are not enough,
  or it cited none of them. No answer is returned.
- `llm_unavailable`: the model could not be reached; the sources are still returned.

The citation check proves that a cited excerpt exists, not that it supports the claim.

## Getting started

### Backend

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1   # PowerShell; use .venv\Scripts\activate.bat on cmd.exe
pip install -e ".[dev,eval]"
copy .env.example .env       # defaults work for local testing as-is
python scripts/ingest.py     # fetches papers, chunks, embeds, stores in Chroma
uvicorn app.main:app --reload
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

## Repository layout

```
backend/
  app/
    api/routes/     FastAPI routers (health, chat)
    ingestion/       arXiv fetch, chunking strategies, embedding
    retrieval/       vector store access, retriever
    generation/       LLM clients, prompt assembly, citation checks
    evaluation/       RAGAS-based comparison harness (WIP)
  scripts/           CLI entry points (e.g. ingest.py)
  tests/
frontend/            Next.js app (Compass chat UI)
```

## License

MIT — see [LICENSE](LICENSE).
