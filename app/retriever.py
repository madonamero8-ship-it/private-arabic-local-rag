"""Hybrid BM25 + Cosine Vector Retriever with optional on-premise Qdrant & Ollama embeddings."""

from __future__ import annotations

import hashlib
import json
import math
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

from app.arabic_normalizer import char_ngrams, chunk_text, tokenize


@dataclass
class IndexedChunk:
    """Persisted chunk record inside the local hybrid index."""

    chunk_id: str
    doc_id: str
    source: str
    section: str
    chunk_index: int
    text: str
    tokens: List[str]
    vector_terms: List[str]
    dense_embedding: Optional[List[float]] = None


@dataclass
class RetrievedChunk:
    """Ranked retrieval hit with transparent BM25, Vector, and Hybrid scores."""

    chunk_id: str
    doc_id: str
    source: str
    section: str
    chunk_index: int
    text: str
    bm25_score: float
    vector_score: float
    hybrid_score: float


def _cosine_dense(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, dot / (norm_a * norm_b))


def _cosine_sparse(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    dot = sum(val * vec_b.get(term, 0.0) for term, val in vec_a.items())
    if dot <= 0.0:
        return 0.0
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class QdrantVectorAdapter:
    """Lightweight HTTP adapter for optional on-premise Qdrant synchronization."""

    def __init__(self, base_url: str, collection: str = "private_arabic_rag", timeout: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.collection = collection
        self.timeout = timeout

    def _request(self, method: str, path: str, payload: Optional[dict] = None) -> dict:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body) if body else {}

    def ensure_collection(self, vector_size: int) -> None:
        try:
            self._request("GET", f"/collections/{self.collection}")
        except Exception:
            self._request(
                "PUT",
                f"/collections/{self.collection}",
                {"vectors": {"size": vector_size, "distance": "Cosine"}},
            )

    def upsert_points(self, chunks: Sequence[IndexedChunk]) -> int:
        points = []
        for idx, chunk in enumerate(chunks):
            if not chunk.dense_embedding:
                continue
            point_id = int(hashlib.sha256(chunk.chunk_id.encode("utf-8")).hexdigest()[:12], 16)
            points.append(
                {
                    "id": point_id,
                    "vector": chunk.dense_embedding,
                    "payload": {
                        "chunk_id": chunk.chunk_id,
                        "doc_id": chunk.doc_id,
                        "source": chunk.source,
                        "section": chunk.section,
                        "chunk_index": chunk.chunk_index,
                        "text": chunk.text,
                    },
                }
            )
        if not points:
            return 0
        self.ensure_collection(len(points[0]["vector"]))
        self._request("PUT", f"/collections/{self.collection}/points?wait=true", {"points": points})
        return len(points)


class HybridRetriever:
    """Combines BM25Okapi lexical scoring with TF-IDF / Dense Cosine vector similarity."""

    def __init__(
        self,
        index_path: Optional[Path] = None,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        alpha: float = 0.55,
        max_chars: int = 550,
        overlap_chars: int = 100,
        embed_fn: Optional[Callable[[str], Optional[List[float]]]] = None,
        qdrant_adapter: Optional[QdrantVectorAdapter] = None,
    ) -> None:
        self.index_path = Path(index_path) if index_path else None
        self.k1 = k1
        self.b = b
        self.alpha = alpha
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars
        self.embed_fn = embed_fn
        self.qdrant_adapter = qdrant_adapter

        self._chunks: List[IndexedChunk] = []
        self._bm25_df: Counter[str] = Counter()
        self._vec_df: Counter[str] = Counter()
        self._avg_doc_len: float = 0.0

        if self.index_path and self.index_path.exists():
            self.load()

    def _rebuild_statistics(self) -> None:
        self._bm25_df.clear()
        self._vec_df.clear()
        if not self._chunks:
            self._avg_doc_len = 0.0
            return

        total_tokens = 0
        for chunk in self._chunks:
            total_tokens += len(chunk.tokens)
            for term in set(chunk.tokens):
                self._bm25_df[term] += 1
            for term in set(chunk.vector_terms):
                self._vec_df[term] += 1
        self._avg_doc_len = total_tokens / len(self._chunks)

    def _tfidf_vector(self, terms: Sequence[str]) -> Dict[str, float]:
        if not terms:
            return {}
        n_docs = max(1, len(self._chunks))
        counts = Counter(terms)
        vec: Dict[str, float] = {}
        for term, tf in counts.items():
            df = self._vec_df.get(term, 0)
            idf = math.log((n_docs + 1.0) / (df + 1.0)) + 1.0
            vec[term] = (1.0 + math.log(tf)) * idf
        return vec

    def ingest_text(
        self,
        source: str,
        content: str,
        *,
        doc_id: Optional[str] = None,
        replace_existing: bool = True,
    ) -> Dict[str, object]:
        """Normalizes, chunks, indexes, and persists a document."""
        if not content.strip():
            raise ValueError("Document content cannot be empty")

        resolved_doc_id = doc_id or hashlib.sha256(source.encode("utf-8")).hexdigest()[:12]
        if replace_existing:
            self._chunks = [c for c in self._chunks if c.doc_id != resolved_doc_id]

        chunks = chunk_text(content, max_chars=self.max_chars, overlap_chars=self.overlap_chars)
        new_records: List[IndexedChunk] = []

        for ch in chunks:
            tokens = tokenize(ch.text)
            vector_terms = tokens + char_ngrams(ch.text, n=3)
            dense_vec: Optional[List[float]] = None
            if self.embed_fn is not None:
                try:
                    dense_vec = self.embed_fn(ch.text)
                except Exception:
                    dense_vec = None

            record = IndexedChunk(
                chunk_id=f"{resolved_doc_id}:{ch.chunk_index}",
                doc_id=resolved_doc_id,
                source=source,
                section=ch.section,
                chunk_index=ch.chunk_index,
                text=ch.text,
                tokens=tokens,
                vector_terms=vector_terms,
                dense_embedding=dense_vec,
            )
            new_records.append(record)

        self._chunks.extend(new_records)
        self._rebuild_statistics()

        if self.qdrant_adapter is not None:
            try:
                self.qdrant_adapter.upsert_points(new_records)
            except Exception:
                # Keep local hybrid index authoritative even if Qdrant is temporarily offline
                pass

        if self.index_path is not None:
            self.save()

        return {
            "doc_id": resolved_doc_id,
            "source": source,
            "chunks_indexed": len(new_records),
        }

    def ingest_directory(self, directory: Path, extensions: Iterable[str] = (".md", ".txt")) -> List[Dict[str, object]]:
        """Ingests all markdown/text files inside a directory."""
        results: List[Dict[str, object]] = []
        allowed = {ext.lower() for ext in extensions}
        if not directory.exists():
            return results
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix.lower() in allowed:
                text = path.read_text(encoding="utf-8")
                results.append(self.ingest_text(source=path.name, content=text))
        return results

    def delete_document(self, doc_id: str) -> int:
        before = len(self._chunks)
        self._chunks = [c for c in self._chunks if c.doc_id != doc_id]
        removed = before - len(self._chunks)
        if removed:
            self._rebuild_statistics()
            if self.index_path is not None:
                self.save()
        return removed

    def list_documents(self) -> List[Dict[str, object]]:
        grouped: Dict[str, Dict[str, object]] = {}
        for chunk in self._chunks:
            if chunk.doc_id not in grouped:
                grouped[chunk.doc_id] = {
                    "doc_id": chunk.doc_id,
                    "source": chunk.source,
                    "chunk_count": 0,
                    "sections": [],
                }
            entry = grouped[chunk.doc_id]
            entry["chunk_count"] = int(entry["chunk_count"]) + 1
            sections = entry["sections"]
            if isinstance(sections, list) and chunk.section not in sections:
                sections.append(chunk.section)
        return list(grouped.values())

    def search(self, query: str, *, top_k: int = 4) -> List[RetrievedChunk]:
        """Runs hybrid BM25 + Vector search and returns ranked grounded chunks."""
        if not query.strip() or not self._chunks:
            return []

        query_tokens = tokenize(query)
        query_vec_terms = query_tokens + char_ngrams(query, n=3)
        query_sparse = self._tfidf_vector(query_vec_terms)

        query_dense: Optional[List[float]] = None
        if self.embed_fn is not None and any(c.dense_embedding for c in self._chunks):
            try:
                query_dense = self.embed_fn(query)
            except Exception:
                query_dense = None

        n_docs = len(self._chunks)
        avg_dl = max(1.0, self._avg_doc_len)

        bm25_raw: List[float] = []
        vec_raw: List[float] = []

        for chunk in self._chunks:
            # 1. BM25Okapi score
            tf_counts = Counter(chunk.tokens)
            dl = max(1, len(chunk.tokens))
            bm25 = 0.0
            for term in query_tokens:
                tf = tf_counts.get(term, 0)
                if tf == 0:
                    continue
                df = self._bm25_df.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avg_dl))
                bm25 += idf * ((tf * (self.k1 + 1.0)) / denom)
            bm25_raw.append(bm25)

            # 2. Vector cosine score (dense Ollama embedding if present, otherwise TF-IDF sparse cosine)
            if query_dense is not None and chunk.dense_embedding is not None:
                vec_score = _cosine_dense(query_dense, chunk.dense_embedding)
            else:
                chunk_sparse = self._tfidf_vector(chunk.vector_terms)
                vec_score = _cosine_sparse(query_sparse, chunk_sparse)
            vec_raw.append(vec_score)

        max_bm25 = max(bm25_raw) if bm25_raw else 0.0
        # Normalize BM25 to [0, 1] using soft saturation so weak single-word hits don't get inflated to 1.0
        bm25_scale = max(max_bm25, 3.0)

        hits: List[RetrievedChunk] = []
        for chunk, b_score, v_score in zip(self._chunks, bm25_raw, vec_raw):
            norm_bm25 = (b_score / bm25_scale) if b_score > 0.0 else 0.0
            hybrid = self.alpha * norm_bm25 + (1.0 - self.alpha) * v_score
            if hybrid <= 0.0:
                continue
            hits.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    source=chunk.source,
                    section=chunk.section,
                    chunk_index=chunk.chunk_index,
                    text=chunk.text,
                    bm25_score=round(b_score, 4),
                    vector_score=round(v_score, 4),
                    hybrid_score=round(hybrid, 4),
                )
            )

        hits.sort(key=lambda item: (item.hybrid_score, item.bm25_score, item.vector_score), reverse=True)
        return hits[: max(1, top_k)]

    def save(self) -> None:
        if self.index_path is None:
            return
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.index_path.with_suffix(".tmp")
        payload = [asdict(chunk) for chunk in self._chunks]
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(self.index_path)

    def load(self) -> None:
        if self.index_path is None or not self.index_path.exists():
            return
        raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        self._chunks = [IndexedChunk(**item) for item in raw]
        self._rebuild_statistics()
