"""FastAPI REST API for the 100% On-Premise Private Arabic & English RAG System."""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.ollama_client import OllamaClient
from app.retriever import HybridRetriever, QdrantVectorAdapter


class LocalRAGService:
    """Framework-independent service facade powering both FastAPI endpoints and CLI/tests."""

    def __init__(
        self,
        *,
        data_dir: Optional[Path] = None,
        sample_docs_dir: Optional[Path] = None,
        ollama_base_url: Optional[str] = None,
        ollama_chat_model: Optional[str] = None,
        ollama_embed_model: Optional[str] = None,
        use_ollama_embeddings: bool = False,
        qdrant_url: Optional[str] = None,
        min_grounding_score: float = 0.18,
    ) -> None:
        self.data_dir = Path(data_dir or os.getenv("DATA_DIR", "./data"))
        self.sample_docs_dir = Path(sample_docs_dir or os.getenv("SAMPLE_DOCS_DIR", "./sample_docs"))
        self.min_grounding_score = float(os.getenv("MIN_GROUNDING_SCORE", str(min_grounding_score)))

        self.ollama = OllamaClient(
            base_url=ollama_base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            chat_model=ollama_chat_model or os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5:7b"),
            embed_model=ollama_embed_model or os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
        )

        qdrant_target = qdrant_url if qdrant_url is not None else os.getenv("QDRANT_URL", "").strip()
        qdrant_adapter = (
            QdrantVectorAdapter(
                base_url=qdrant_target,
                collection=os.getenv("QDRANT_COLLECTION", "private_arabic_rag"),
            )
            if qdrant_target
            else None
        )

        embed_enabled = use_ollama_embeddings or os.getenv("USE_OLLAMA_EMBEDDINGS", "false").lower() == "true"
        self.retriever = HybridRetriever(
            index_path=self.data_dir / "hybrid_index.json",
            alpha=float(os.getenv("HYBRID_ALPHA", "0.55")),
            max_chars=int(os.getenv("CHUNK_MAX_CHARS", "550")),
            overlap_chars=int(os.getenv("CHUNK_OVERLAP_CHARS", "100")),
            embed_fn=self.ollama.embed_sync if embed_enabled else None,
            qdrant_adapter=qdrant_adapter,
        )

        if not self.retriever.list_documents() and self.sample_docs_dir.exists():
            self.retriever.ingest_directory(self.sample_docs_dir)

    def ingest(self, source: str, content: str, doc_id: Optional[str] = None) -> Dict[str, Any]:
        return self.retriever.ingest_text(source=source, content=content, doc_id=doc_id)

    def documents(self) -> List[Dict[str, Any]]:
        return self.retriever.list_documents()

    def delete_document(self, doc_id: str) -> int:
        return self.retriever.delete_document(doc_id)

    async def query(
        self,
        question: str,
        *,
        top_k: int = 4,
        allow_extractive_fallback: bool = True,
    ) -> Dict[str, Any]:
        hits = self.retriever.search(question, top_k=top_k)
        result = await self.ollama.generate_grounded(
            question,
            hits,
            min_score=self.min_grounding_score,
            allow_extractive_fallback=allow_extractive_fallback,
        )
        return {
            "question": question,
            "answer": result.answer,
            "grounded": result.grounded,
            "model": result.model,
            "mode": result.mode,
            "citations": [asdict(c) for c in result.citations],
        }


def create_app(service: Optional[LocalRAGService] = None):
    """Creates the FastAPI application instance."""
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field

    rag = service or LocalRAGService()

    class IngestRequest(BaseModel):
        source: str = Field(..., min_length=1, description="Logical filename or document title")
        content: str = Field(..., min_length=5, description="Full Arabic or English document text")
        doc_id: Optional[str] = Field(default=None, description="Optional deterministic document ID")

    class QueryRequest(BaseModel):
        question: str = Field(..., min_length=2, description="Arabic or English question")
        top_k: int = Field(default=4, ge=1, le=12, description="Number of hybrid chunks to retrieve")

    app = FastAPI(
        title="Private Arabic & English Local RAG API",
        description=(
            "100% On-Premise Hybrid BM25 + Vector RAG System with Ollama & Qdrant — Zero Cloud Data Leakage. "
            "Maintained by Eng. Ibrahim Elghazaly (AI Solutions Lead @ ELARABY Group | Founder @ Learn AI Academy)."
        ),
        version="1.0.0",
    )

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        ollama_up = await rag.ollama.is_available()
        docs = rag.documents()
        return {
            "status": "ok",
            "privacy_mode": "100%_on_premise_zero_cloud",
            "ollama_connected": ollama_up,
            "chat_model": rag.ollama.chat_model,
            "indexed_documents": len(docs),
            "maintainer": "Eng. Ibrahim Elghazaly — AI Solutions Lead @ ELARABY Group | Founder @ Learn AI Academy",
            "curriculum": "https://tantajobs.com/curricula/local-llms-rag",
        }

    @app.post("/ingest")
    async def ingest_document(payload: IngestRequest) -> Dict[str, Any]:
        try:
            return rag.ingest(source=payload.source, content=payload.content, doc_id=payload.doc_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/query")
    async def query_knowledge_base(payload: QueryRequest) -> Dict[str, Any]:
        return await rag.query(payload.question, top_k=payload.top_k)

    @app.get("/documents")
    async def list_documents() -> Dict[str, Any]:
        docs = rag.documents()
        return {"count": len(docs), "documents": docs}

    @app.delete("/documents/{doc_id}")
    async def remove_document(doc_id: str) -> Dict[str, Any]:
        removed = rag.delete_document(doc_id)
        if removed == 0:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
        return {"doc_id": doc_id, "chunks_removed": removed}

    return app


try:  # Allow `uvicorn app.main:app` while keeping module importable in stdlib-only tests
    import fastapi as _fastapi  # noqa: F401

    app = create_app()
except ImportError:  # pragma: no cover
    app = None
