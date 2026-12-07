"""Comprehensive unittest suite for the 100% On-Premise Private Arabic & English RAG System."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from app.arabic_normalizer import chunk_text, normalize_arabic, tokenize
from app.main import LocalRAGService
from app.ollama_client import (
    GROUNDED_SYSTEM_PROMPT,
    build_extractive_grounded_answer,
    build_grounded_prompt,
)
from app.retriever import HybridRetriever

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DOCS = REPO_ROOT / "sample_docs"


class TestArabicNormalizationAndChunking(unittest.TestCase):
    def test_normalize_arabic_variants_diacritics_and_digits(self) -> None:
        raw = "سِيَاسَةُ الإِجَازَاتِ السَّنَوِيَّةِ — ٢١ يَوْماً فِى الشَّرِكَةِ العَرَبِيَّةِ"
        norm = normalize_arabic(raw)
        self.assertIn("21", norm)
        self.assertIn("الاجازات", norm)
        self.assertIn("الشركه", norm)
        self.assertIn("في", norm)
        # No tashkeel or tatweel should remain
        self.assertNotIn("\u0640", norm)
        self.assertNotIn("\u064e", norm)

    def test_tokenizer_strips_stopwords_and_arabic_proclitics(self) -> None:
        tokens = tokenize("بالسياسة والخصوصية للموظفين في الشركة")
        self.assertIn("سياسه", tokens)
        self.assertIn("خصوصيه", tokens)
        self.assertNotIn("في", tokens)

    def test_sentence_aware_overlapping_chunker(self) -> None:
        doc = (
            "# سياسة الأمن\n"
            + "يجب تفعيل المصادقة الثنائية لجميع الحسابات المؤسسية. " * 6
            + "\n\n"
            + "يمنع رفع المستندات السرية إلى أي خادم سحابي خارجي. " * 6
        )
        chunks = chunk_text(doc, max_chars=240, overlap_chars=70)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(chunks[0].section, "سياسة الأمن")
        self.assertTrue(chunks[0].text.startswith("[سياسة الأمن]"))
        # Verify overlap between consecutive chunks inside the same section
        words_c0 = set(chunks[0].normalized_text.split())
        words_c1 = set(chunks[1].normalized_text.split())
        self.assertGreater(len(words_c0 & words_c1), 3)


class TestHybridRetrieverAndGrounding(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.index_path = Path(self.tmp_dir.name) / "hybrid_index.json"
        self.retriever = HybridRetriever(index_path=self.index_path)
        ingested = self.retriever.ingest_directory(SAMPLE_DOCS)
        self.assertEqual(len(ingested), 2)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_arabic_policy_retrieval_accuracy(self) -> None:
        hits = self.retriever.search("كم عدد أيام الإجازة السنوية للموظف الجديد؟", top_k=3)
        self.assertGreater(len(hits), 0)
        top = hits[0]
        self.assertEqual(top.source, "company_policy_ar.md")
        self.assertIn("21", top.text)
        self.assertGreater(top.bm25_score, 0.0)
        self.assertGreater(top.vector_score, 0.0)
        self.assertGreater(top.hybrid_score, 0.25)

    def test_arabic_privacy_and_zero_cloud_query(self) -> None:
        hits = self.retriever.search("هل يسمح برفع العقود القانونية على السحابة أم Ollama محلي؟", top_k=3)
        self.assertGreater(len(hits), 0)
        self.assertEqual(hits[0].source, "company_policy_ar.md")
        self.assertIn("Ollama", hits[0].text)

    def test_english_academy_retrieval_accuracy(self) -> None:
        hits = self.retriever.search("Who founded Learn AI Academy and what is the WhatsApp contact?", top_k=3)
        self.assertGreater(len(hits), 0)
        self.assertEqual(hits[0].source, "academy_overview_en.md")
        combined_text = " ".join(h.text for h in hits[:2])
        self.assertIn("Eng. Ibrahim Elghazaly", combined_text)
        self.assertIn("+20 109 803 0332", combined_text)

    def test_grounded_citation_formatting_and_prompt(self) -> None:
        question = "ما هي أيام العمل عن بُعد في نظام العمل الهجين؟"
        hits = self.retriever.search(question, top_k=3)
        prompt = build_grounded_prompt(question, hits)
        self.assertIn("<context>", prompt)
        self.assertIn("company_policy_ar.md", prompt)
        self.assertIn("STRICT GROUNDING RULES", GROUNDED_SYSTEM_PROMPT)

        grounded = build_extractive_grounded_answer(question, hits, min_score=0.18)
        self.assertTrue(grounded.grounded)
        self.assertIn("[Source: company_policy_ar.md | Chunk #", grounded.answer)
        self.assertIn("الثلاثاء والخميس", grounded.answer)
        self.assertGreaterEqual(len(grounded.citations), 1)

    def test_refusal_prevents_hallucination_on_out_of_scope_query(self) -> None:
        question = "What is the current Mars weather forecast for next Tuesday in Crater Alpha?"
        hits = self.retriever.search(question, top_k=3)
        answer = build_extractive_grounded_answer(question, hits, min_score=0.22)
        self.assertFalse(answer.grounded)
        self.assertEqual(answer.mode, "refusal")
        self.assertEqual(answer.citations, [])
        self.assertIn("prevent hallucination", answer.answer.lower())

    def test_disk_persistence_and_delete_lifecycle(self) -> None:
        reloaded = HybridRetriever(index_path=self.index_path)
        docs = reloaded.list_documents()
        self.assertEqual(len(docs), 2)

        added = reloaded.ingest_text(
            source="custom_sop.md",
            content="# SOP\nAll production backups run daily at 02:00 Cairo time with AES-256 encryption.",
            doc_id="sop-001",
        )
        self.assertEqual(added["doc_id"], "sop-001")
        self.assertEqual(len(reloaded.list_documents()), 3)

        removed = reloaded.delete_document("sop-001")
        self.assertGreaterEqual(removed, 1)
        self.assertEqual(len(reloaded.list_documents()), 2)

    def test_service_end_to_end_async_query_with_offline_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as svc_dir:
            service = LocalRAGService(
                data_dir=Path(svc_dir),
                sample_docs_dir=SAMPLE_DOCS,
                # Point to unreachable port to verify clean offline fallback without crashing
                ollama_base_url="http://127.0.0.1:19999",
            )
            self.assertEqual(len(service.documents()), 2)
            response = asyncio.run(
                service.query("كم عدد أيام الإجازة السنوية؟", top_k=3, allow_extractive_fallback=True)
            )
            self.assertTrue(response["grounded"])
            self.assertEqual(response["mode"], "extractive_fallback")
            self.assertIn("21", response["answer"])
            self.assertGreaterEqual(len(response["citations"]), 1)


if __name__ == "__main__":
    unittest.main()
