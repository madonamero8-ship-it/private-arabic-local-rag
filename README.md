# Private Arabic & English Local RAG System 🔒📚

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Production-009688.svg)](https://fastapi.tiangolo.com/)
[![Ollama](https://img.shields.io/badge/Ollama-100%25%20Local-black.svg)](https://ollama.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20DB-DC244C.svg)](https://qdrant.tech/)

**100% On-Premise Private Arabic & English RAG System** powered by **Python FastAPI + Ollama + Hybrid BM25/Vector Search + Qdrant + Docker Compose** — engineered for banks, industrial enterprises, legal teams, and healthcare organizations requiring **Zero Cloud Data Leakage**.

> **نظام RAG خاص 100% محلي (On-Premise) للوثائق العربية والإنجليزية بدون أي تسريب بيانات للسحابة** — يجمع بين معالجة اللغة العربية المتقدمة (تطبيع الحروف وإزالة التشكيل)، والبحث الهجين (BM25 + Vector Search)، وتشغيل النماذج محلياً عبر **Ollama** و**Qdrant** مع استشهادات دقيقة تمنع الهلوسة.

---

## 🏗️ Architecture / معمارية النظام

```mermaid
flowchart TB
    DOCS["Internal Arabic & English Docs\n(HR Policies, Contracts, SOPs)"] --> NORM["Arabic NLP Normalizer & Chunker\n(Alef/Teh-Marbuta, Diacritics, Overlap)"]
    NORM --> BM25["BM25Okapi Lexical Index\n(Light Arabic Stemming)"]
    NORM --> VEC["Vector Index\n(TF-IDF Char N-Grams / Ollama + Qdrant)"]

    USER["Enterprise User\n(Arabic or English Question)"] --> API["FastAPI REST API\n(/ingest, /query, /documents, /health)"]
    API --> HYBRID["Hybrid Score Fusion\n(Weighted BM25 + Cosine Similarity)"]
    BM25 --> HYBRID
    VEC --> HYBRID

    HYBRID -->|Below Min Score| REFUSE["Strict Anti-Hallucination Refusal\n(Zero Guessing Outside Docs)"]
    HYBRID -->|Grounded Context Chunks| OLLAMA["Local Ollama LLM\n(qwen2.5:7b / llama3.1 / gemma)"]
    OLLAMA --> ANS["Cited Answer\n[Source: filename | Chunk #N]"]
```

---

## ✨ Key Capabilities / المميزات الرئيسية

- **Zero Cloud Data Leakage:** All text preprocessing, hybrid indexing, vector storage, and LLM inference stay 100% inside your private network or air-gapped Docker host.
- **Purpose-Built Arabic NLP Pipeline (`app/arabic_normalizer.py`):**
  - Strips diacritics (`تشكيل`) and tatweel (`تطويل`)
  - Unifies orthographic variants (`أ إ آ ٱ → ا`, `ة → ه`, `ى → ي`, `ؤ → و`, `ئ → ي`)
  - Converts Arabic-Indic numerals (`٠-٩ → 0-9`)
  - Conservative Arabic proclitic light-stemming (`وال`, `بال`, `لل`, `ال`) + character 3-grams for morphological resilience
  - Sentence-aware overlapping chunking with preserved Markdown section headings
- **Hybrid BM25 + Vector Retrieval (`app/retriever.py`):** Fuses BM25Okapi lexical precision with TF-IDF / dense Ollama cosine similarity and optional on-premise **Qdrant** synchronization.
- **Strict Grounded Prompting & Refusal (`app/ollama_client.py`):** Every answer carries inline `[Source: filename | Chunk #N]` citations and refuses to answer out-of-scope questions when evidence falls below `MIN_GROUNDING_SCORE`.
- **FastAPI REST API (`app/main.py`):** Ready-to-deploy endpoints (`/health`, `/ingest`, `/query`, `/documents`, `DELETE /documents/{doc_id}`).

---

## 🚀 Quickstart / التشغيل السريع

### Option 1: Docker Compose (FastAPI + Ollama + Qdrant — Recommended)

```bash
git clone https://github.com/madonamero8-ship-it/private-arabic-local-rag.git
cd private-arabic-local-rag

cp .env.example .env
docker compose up --build -d

# Pull an Arabic-capable local model inside Ollama once
docker exec -it private-rag-ollama ollama pull qwen2.5:7b
docker exec -it private-rag-ollama ollama pull nomic-embed-text
```

### Option 2: Local Python Environment & Automated Tests

```bash
# Run the full automated unit & integration test suite (zero external API keys needed)
python3 -m unittest discover -s tests -v

# Start the FastAPI server locally
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### Query Examples (`curl`)

```bash
# 1. Health check
curl http://localhost:8000/health

# 2. Ask in Arabic (automatically grounded in sample_docs/company_policy_ar.md)
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "كم عدد أيام الإجازة السنوية للموظف وما هي شروط العمل الهجين؟", "top_k": 4}'

# 3. Ingest a new internal document
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "source": "procurement_policy_ar.md",
    "content": "# سياسة المشتريات\nتتطلب أوامر الشراء التي تتجاوز 50,000 جنيه موافقة المدير المالي."
  }'

# 4. List indexed documents
curl http://localhost:8000/documents
```

---

## 📁 Project Structure

```text
private-arabic-local-rag/
├── app/
│   ├── __init__.py
│   ├── arabic_normalizer.py   # Arabic/English normalizer, light stemmer, overlapping chunker
│   ├── retriever.py           # Hybrid BM25Okapi + Cosine Vector retriever + Qdrant adapter
│   ├── ollama_client.py       # Async Ollama /api/generate & /api/embeddings + grounding guardrails
│   └── main.py                # FastAPI REST API + LocalRAGService facade
├── sample_docs/
│   ├── company_policy_ar.md   # Sample Arabic enterprise HR & Zero-Cloud AI policy
│   └── academy_overview_en.md # Sample English Learn AI Academy overview
├── tests/
│   └── test_rag.py            # Automated unittest suite
├── SKILL.md                   # Standard AI Agent Skill spec (Claude Code / Cursor / Codex / Agensi.io)
├── Dockerfile
├── docker-compose.yml         # FastAPI + Ollama + Qdrant stack
├── requirements.txt
└── .env.example
```

---

## 🤖 Use as an AI Agent Skill (`SKILL.md`)

This repository ships with a standard [`SKILL.md`](SKILL.md) definition compatible with **Claude Code**, **Cursor**, **OpenAI Codex**, **Antigravity**, and **Agensi.io**.

```bash
# Install into your local skills directory
git clone https://github.com/madonamero8-ship-it/private-arabic-local-rag.git \
  ~/.claude/skills/private-arabic-local-rag
```

Agents reading [`SKILL.md`](SKILL.md) know how to bootstrap the on-premise FastAPI + Ollama + Qdrant stack, ingest private Arabic/English documents via `POST /ingest`, query with strict citation checks via `POST /query`, and honor zero-cloud-leakage guardrails.

---

## 👨‍🏫 Author & Maintainer / المطور والجهة الداعمة

**Ibrahim Elghazaly (م. إبراهيم الغزالي)**  
**AI Solutions Lead @ ELARABY Group | Founder @ Learn AI Academy**

- 🌐 **Official Website:** [https://tantajobs.com](https://tantajobs.com)
- 🧩 **Projects Portfolio:** [https://tantajobs.com/projects](https://tantajobs.com/projects)
- 📺 **YouTube (Learn AI Academy Arabic):** [https://www.youtube.com/@LearnAIAcademyAr](https://www.youtube.com/@LearnAIAcademyAr)
- 📚 **Local LLMs & Private RAG Curriculum:** [https://tantajobs.com/curricula/local-llms-rag](https://tantajobs.com/curricula/local-llms-rag)
- 🏢 **Enterprise On-Premise AI Consulting:** [https://tantajobs.com/services](https://tantajobs.com/services)
- 💬 **International WhatsApp:** [+20 109 803 0332](https://wa.me/201098030332)
- 💼 **LinkedIn (Personal):** [https://www.linkedin.com/in/ibrahim-elghazaly-ai/](https://www.linkedin.com/in/ibrahim-elghazaly-ai/)
- 🎓 **LinkedIn (Learn AI Academy):** [https://www.linkedin.com/company/learn-ai-academy-online/](https://www.linkedin.com/company/learn-ai-academy-online/)
- 📘 **Facebook:** [https://www.facebook.com/Learn.AI.Academy](https://www.facebook.com/Learn.AI.Academy)

Licensed under the [MIT License](LICENSE).
