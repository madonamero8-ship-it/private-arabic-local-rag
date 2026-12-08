---
name: private-arabic-local-rag
description: Run a 100% on-premise, zero-cloud-leakage Arabic and English Retrieval-Augmented Generation (RAG) service powered by FastAPI, Arabic orthographic normalization, hybrid BM25Okapi + vector cosine retrieval, optional Qdrant sync, and local Ollama LLMs with strict anti-hallucination citation refusal. Use when ingesting sensitive corporate Arabic/English documents (HR policies, contracts, SOPs), answering grounded questions with inline citations, or deploying air-gapped enterprise RAG via Docker Compose or Python.
license: MIT
metadata:
  author: Ibrahim Elghazaly (AI Solutions Lead @ ELARABY Group | Founder @ Learn AI Academy)
  version: "1.0.0"
  repository: https://github.com/madonamero8-ship-it/private-arabic-local-rag
  homepage: https://tantajobs.com/projects
  youtube: https://www.youtube.com/@LearnAIAcademyAr
  tags:
    - arabic-rag
    - local-llm
    - ollama
    - qdrant
    - hybrid-search
    - bm25
    - on-premise-ai
    - fastapi
---

# Private Arabic & English Local RAG System

100% on-premise, zero-cloud-leakage bilingual (Arabic & English) Retrieval-Augmented Generation (RAG) engine combining purpose-built Arabic NLP normalization, sentence-aware overlapping chunking, hybrid BM25Okapi + vector retrieval (with optional Qdrant sync), local Ollama inference (`qwen2.5:7b` / `nomic-embed-text`), and strict anti-hallucination refusal guardrails.

## When to Use This Skill

Trigger this skill when the user wants to:
- Ingest, index, list, or delete private Arabic or English Markdown/text corporate documents (`POST /ingest`, `GET /documents`, `DELETE /documents/{doc_id}`).
- Query internal knowledge bases in Arabic or English (`POST /query`) and receive answers strictly grounded in retrieved chunks with inline `[Source: filename | Chunk #N]` citations.
- Deploy a **Zero Cloud Data Leakage** private RAG stack locally with Docker Compose (`FastAPI + Ollama + Qdrant`) or invoke `LocalRAGService` directly in Python.
- Enforce strict anti-hallucination refusal when a question has insufficient supporting evidence (`score < MIN_GROUNDING_SCORE`).

Do **not** send confidential corporate documents from this workflow to external cloud LLM APIs; keep inference bound to the local Ollama instance or deterministic extractive fallback.

## Prerequisites & Setup

### Option A: Docker Compose (Recommended Full Local Stack)

```bash
cp .env.example .env
docker compose up --build -d
docker exec -it private-rag-ollama ollama pull qwen2.5:7b
docker exec -it private-rag-ollama ollama pull nomic-embed-text
```

### Option B: Local Python & Automated Verification

```bash
# Run all 10 unit & integration tests (zero external API keys required)
python3 -m unittest discover -s tests -v

# Start FastAPI server locally
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### Key Environment Variables (`.env.example`)

| Variable | Default | Description |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama endpoint (`http://ollama:11434` in Docker) |
| `OLLAMA_CHAT_MODEL` | `qwen2.5:7b` | Local Arabic-capable generation model |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Local embedding model when `USE_OLLAMA_EMBEDDINGS=true` |
| `USE_OLLAMA_EMBEDDINGS` | `false` | Uses dense Ollama embeddings when `true`; char n-gram TF-IDF vectors when `false` |
| `QDRANT_URL` | _(empty)_ | Optional on-premise Qdrant URL (e.g., `http://qdrant:6333`) |
| `HYBRID_ALPHA` | `0.55` | Weight blending BM25Okapi lexical score and vector cosine similarity |
| `MIN_GROUNDING_SCORE` | `0.18` | Minimum hybrid score required to answer; lower scores trigger refusal |
| `CHUNK_MAX_CHARS` / `CHUNK_OVERLAP_CHARS` | `550` / `100` | Sentence-aware chunking window and overlap |

## REST API & Python Service Invocation

Base URL: `http://localhost:8000`

| Method & Path | Purpose |
| --- | --- |
| `GET /health` | Reports privacy mode (`100%_on_premise_zero_cloud`), Ollama reachability, active model, and indexed document count |
| `POST /ingest` | Normalizes, chunks, and indexes an Arabic or English document into the persistent hybrid index (and optional Qdrant) |
| `POST /query` | Runs hybrid BM25 + vector retrieval and generates a grounded, cited answer (or anti-hallucination refusal) |
| `GET /documents` | Lists all currently indexed documents with chunk counts and IDs |
| `DELETE /documents/{doc_id}` | Removes a document and all of its chunks from the persistent index |

### Programmatic Python Facade (`LocalRAGService`)

```python
import asyncio
from app.main import LocalRAGService

rag = LocalRAGService()
rag.ingest(source="hr_policy_ar.md", content="# سياسة العمل\nساعات العمل الرسمية من 9 صباحاً حتى 5 مساءً.")
response = asyncio.run(rag.query("ما هي ساعات العمل الرسمية؟", top_k=4))
```

## Input & Output Schemas

### `POST /ingest` Request & Response

```json
// Request
{
  "source": "procurement_policy_ar.md",
  "content": "# سياسة المشتريات\nتتطلب أوامر الشراء التي تتجاوز 50,000 جنيه موافقة المدير المالي.",
  "doc_id": "procurement-v1"
}

// Response
{
  "doc_id": "procurement-v1",
  "source": "procurement_policy_ar.md",
  "chunks_indexed": 1
}
```

### `POST /query` Request & Response

```json
// Request
{
  "question": "كم عدد أيام الإجازة السنوية للموظف وما هي شروط العمل الهجين؟",
  "top_k": 4
}

// Response
{
  "question": "كم عدد أيام الإجازة السنوية للموظف وما هي شروط العمل الهجين؟",
  "answer": "... [Source: company_policy_ar.md | Chunk #1]",
  "grounded": true,
  "model": "qwen2.5:7b",
  "mode": "ollama",
  "citations": [
    {
      "source": "company_policy_ar.md",
      "section": "سياسة الإجازات",
      "chunk_index": 1,
      "hybrid_score": 0.74,
      "bm25_score": 0.81,
      "vector_score": 0.65,
      "excerpt": "..."
    }
  ]
}
```

## Security & Operational Guardrails

1. **Zero Cloud Data Leakage:** All Arabic normalization, chunking, BM25/vector indexing (`./data/hybrid_index.json`), Qdrant storage, and Ollama inference stay strictly on-premise.
2. **Strict Anti-Hallucination Refusal:** If top retrieval hits fall below `MIN_GROUNDING_SCORE` (default `0.18`), `generate_grounded` returns `grounded: false` and refuses to fabricate an answer outside the indexed documents.
3. **Arabic Orthographic Normalization (`app/arabic_normalizer.py`):** Automatically strips diacritics (`تشكيل`) and tatweel (`ـ`), unifies `أ إ آ ٱ → ا`, `ة → ه`, `ى → ي`, `ؤ → و`, `ئ → ي`, converts Arabic-Indic digits (`٠-٩ → 0-9`), and performs conservative proclitic light-stemming (`وال`, `بال`, `لل`, `ال`) so colloquial spelling differences still match policy text.
4. **Offline Resilience:** If Ollama is temporarily offline and `allow_extractive_fallback=True`, the service returns a strictly cited extractive summary (`mode: "extractive_fallback"`) rather than failing silently or hallucinating.
5. **Agent Best Practices:** Always check `response["grounded"]` before presenting an answer to the user, and preserve inline `[Source: ... | Chunk #N]` citations verbatim.

## Concrete Examples

```bash
# 1. Verify health and privacy mode
curl -s http://localhost:8000/health

# 2. Query pre-loaded Arabic enterprise policy
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "كم عدد أيام الإجازة السنوية للموظف وما هي شروط العمل الهجين؟", "top_k": 4}'

# 3. Ingest a new Arabic policy document
curl -s -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"source": "procurement_policy_ar.md", "content": "# سياسة المشتريات\nتتطلب أوامر الشراء التي تتجاوز 50,000 جنيه موافقة المدير المالي."}'

# 4. List indexed documents
curl -s http://localhost:8000/documents
```

## Author & Resources

- **Author:** Ibrahim Elghazaly (AI Solutions Lead @ ELARABY Group | Founder @ Learn AI Academy)
- **Website:** https://tantajobs.com
- **Projects Portfolio:** https://tantajobs.com/projects
- **YouTube (Learn AI Academy Arabic):** https://www.youtube.com/@LearnAIAcademyAr
- **Repository:** https://github.com/madonamero8-ship-it/private-arabic-local-rag
