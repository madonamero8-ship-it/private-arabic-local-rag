"""Async on-premise Ollama client with strict grounded anti-hallucination prompting."""

from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import List, Optional, Sequence

from app.arabic_normalizer import is_arabic
from app.retriever import RetrievedChunk

try:
    import httpx  # type: ignore
except ImportError:  # pragma: no cover
    httpx = None


GROUNDED_SYSTEM_PROMPT = """You are a 100% On-Premise Enterprise Knowledge Assistant built by Learn AI Academy (Eng. Ibrahim Elghazaly — AI Solutions Lead @ ELARABY Group).

STRICT GROUNDING RULES:
1. Answer ONLY using facts explicitly stated in the <context> blocks below.
2. NEVER invent policies, numbers, names, URLs, or external knowledge not present in <context>.
3. Reply in the EXACT language of the user's question (Arabic for Arabic questions, English for English questions).
4. Cite every factual statement inline using the exact bracket format: [Source: <filename> | Chunk #<index>].
5. If <context> does not contain sufficient information to answer the question, respond clearly that the indexed internal documents do not contain this information — do NOT guess.
"""


@dataclass
class Citation:
    """Structured citation returned alongside every RAG answer."""

    source: str
    section: str
    chunk_index: int
    hybrid_score: float
    bm25_score: float
    vector_score: float
    excerpt: str


@dataclass
class GroundedAnswer:
    """Final grounded RAG response."""

    answer: str
    grounded: bool
    model: str
    mode: str
    citations: List[Citation]


def format_context_blocks(chunks: Sequence[RetrievedChunk]) -> str:
    """Formats retrieved chunks into numbered XML context blocks for the local LLM."""
    blocks: List[str] = []
    for chunk in chunks:
        blocks.append(
            f'<chunk source="{chunk.source}" section="{chunk.section}" index="{chunk.chunk_index}" '
            f'score="{chunk.hybrid_score:.3f}">\n{chunk.text}\n</chunk>'
        )
    return "\n\n".join(blocks)


def build_grounded_prompt(question: str, chunks: Sequence[RetrievedChunk]) -> str:
    """Builds the grounded user prompt sent to Ollama /api/generate."""
    context_xml = format_context_blocks(chunks)
    return (
        f"<context>\n{context_xml}\n</context>\n\n"
        f"Question: {question}\n\n"
        "Answer strictly from <context> and include inline citations [Source: filename | Chunk #N]:"
    )


def build_citations(chunks: Sequence[RetrievedChunk]) -> List[Citation]:
    return [
        Citation(
            source=c.source,
            section=c.section,
            chunk_index=c.chunk_index,
            hybrid_score=c.hybrid_score,
            bm25_score=c.bm25_score,
            vector_score=c.vector_score,
            excerpt=c.text[:240] + ("..." if len(c.text) > 240 else ""),
        )
        for c in chunks
    ]


def build_refusal_answer(question: str, model: str = "guardrail-refusal") -> GroundedAnswer:
    """Returns a strict anti-hallucination refusal when retrieval confidence is insufficient."""
    if is_arabic(question):
        msg = (
            "عذراً، لا تحتوي المستندات الداخلية المفهرسة حالياً على معلومات كافية للإجابة بدقة على هذا السؤال. "
            "لحماية الدقة ومنع الهلوسة، لا يقوم النظام بالتخمين خارج المصادر الموثقة."
        )
    else:
        msg = (
            "I could not find sufficient evidence in the indexed on-premise documents to answer this question. "
            "To prevent hallucination, this private RAG system strictly refuses to guess beyond verified sources."
        )
    return GroundedAnswer(
        answer=msg,
        grounded=False,
        model=model,
        mode="refusal",
        citations=[],
    )


def build_extractive_grounded_answer(
    question: str,
    chunks: Sequence[RetrievedChunk],
    *,
    min_score: float = 0.18,
) -> GroundedAnswer:
    """Deterministic local extractive synthesis when Ollama server is offline or in unit tests."""
    relevant = [c for c in chunks if c.hybrid_score >= min_score]
    if not relevant:
        return build_refusal_answer(question, model="extractive-local")

    lines: List[str] = []
    if is_arabic(question):
        lines.append("بناءً على المستندات الداخلية الموثقة:")
    else:
        lines.append("Based strictly on the indexed on-premise documents:")

    for chunk in relevant[:2]:
        lines.append(f"- {chunk.text} [Source: {chunk.source} | Chunk #{chunk.chunk_index}]")

    return GroundedAnswer(
        answer="\n".join(lines),
        grounded=True,
        model="extractive-local",
        mode="extractive_fallback",
        citations=build_citations(relevant),
    )


class OllamaClient:
    """Clean async client for on-premise Ollama `/api/generate` and `/api/embeddings`."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        chat_model: str = "qwen2.5:7b",
        embed_model: str = "nomic-embed-text",
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.chat_model = chat_model
        self.embed_model = embed_model
        self.timeout = timeout

    def _post_sync(self, endpoint: str, payload: dict) -> dict:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{endpoint}",
            data=data,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    async def _post(self, endpoint: str, payload: dict) -> dict:
        if httpx is not None:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(f"{self.base_url}{endpoint}", json=payload)
                response.raise_for_status()
                return response.json()
        return await asyncio.to_thread(self._post_sync, endpoint, payload)

    async def is_available(self) -> bool:
        try:
            if httpx is not None:
                async with httpx.AsyncClient(timeout=3.0) as client:
                    res = await client.get(f"{self.base_url}/api/tags")
                    return res.status_code == 200
            def _ping() -> bool:
                with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=3.0) as resp:
                    return resp.status == 200
            return await asyncio.to_thread(_ping)
        except Exception:
            return False

    async def embed(self, text: str) -> List[float]:
        """Generates a dense embedding vector via Ollama `/api/embeddings`."""
        data = await self._post(
            "/api/embeddings",
            {"model": self.embed_model, "prompt": text},
        )
        embedding = data.get("embedding")
        if not isinstance(embedding, list) or not embedding:
            raise ValueError("Ollama /api/embeddings returned an empty vector")
        return [float(x) for x in embedding]

    def embed_sync(self, text: str) -> Optional[List[float]]:
        """Synchronous embedding helper for index ingestion pipelines."""
        try:
            data = self._post_sync("/api/embeddings", {"model": self.embed_model, "prompt": text})
            embedding = data.get("embedding")
            if isinstance(embedding, list) and embedding:
                return [float(x) for x in embedding]
        except Exception:
            return None
        return None

    async def generate_grounded(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
        *,
        min_score: float = 0.18,
        allow_extractive_fallback: bool = True,
    ) -> GroundedAnswer:
        """Generates a strictly grounded answer from retrieved chunks via Ollama `/api/generate`."""
        relevant = [c for c in chunks if c.hybrid_score >= min_score]
        if not relevant:
            return build_refusal_answer(question, model=self.chat_model)

        prompt = build_grounded_prompt(question, relevant)
        try:
            data = await self._post(
                "/api/generate",
                {
                    "model": self.chat_model,
                    "system": GROUNDED_SYSTEM_PROMPT,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.1,
                        "top_p": 0.9,
                    },
                },
            )
            text = str(data.get("response", "")).strip()
            if not text:
                raise ValueError("Empty generation from Ollama")
            return GroundedAnswer(
                answer=text,
                grounded=True,
                model=self.chat_model,
                mode="ollama",
                citations=build_citations(relevant),
            )
        except (urllib.error.URLError, Exception):
            if allow_extractive_fallback:
                return build_extractive_grounded_answer(question, relevant, min_score=min_score)
            raise
