"""
Unit and Integration Tests for DocuMind AI RAG Pipeline
"""

import unittest
from pathlib import Path
from src.config import SAMPLE_DOCS_DIR, CHROMA_PERSIST_DIR
from src.utils import generate_sample_enterprise_pdf
from src.document_loader import DocumentProcessor
from src.vector_store import VectorStoreManager
from src.rag_engine import RAGEngine


class TestDocuMindPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.test_pdf = SAMPLE_DOCS_DIR / "enterprise_security_policy.pdf"
        if not cls.test_pdf.exists():
            generate_sample_enterprise_pdf(cls.test_pdf)

        cls.processor = DocumentProcessor(chunk_size=1000, chunk_overlap=200)
        cls.vector_manager = VectorStoreManager(
            persist_dir=CHROMA_PERSIST_DIR,
            embedding_provider="huggingface",
        )
        # Index chunks once so all tests have access to the knowledge base
        docs = cls.processor.load_pdf(cls.test_pdf)
        chunks, _ = cls.processor.chunk_documents(docs)
        cls.vector_manager.add_documents(chunks)

    def test_pdf_loading(self):
        docs = self.processor.load_pdf(self.test_pdf)
        self.assertGreater(len(docs), 0, "PDF should contain at least 1 page")
        self.assertIn("source", docs[0].metadata)
        self.assertIn("page", docs[0].metadata)
        self.assertEqual(docs[0].metadata["page"], 1)

    def test_chunking_and_metadata(self):
        docs = self.processor.load_pdf(self.test_pdf)
        chunks, stats = self.processor.chunk_documents(docs)
        self.assertGreater(len(chunks), 0)
        self.assertIn("chunk_id", chunks[0].metadata)
        self.assertGreater(stats["total_chunks"], 0)

    def test_vector_indexing_and_search(self):
        docs = self.processor.load_pdf(self.test_pdf)
        chunks, _ = self.processor.chunk_documents(docs)
        count_added = self.vector_manager.add_documents(chunks)
        self.assertGreater(count_added, 0)

        # Query testing MFA and Password Complexity
        results = self.vector_manager.similarity_search("MFA hardware security keys password complexity", k=2)
        self.assertGreater(len(results), 0)
        top_doc, score = results[0]
        self.assertIn("Multi-Factor Authentication", top_doc.page_content)
        self.assertGreater(score, 0.2)

    def test_rag_engine_guardrails(self):
        engine = RAGEngine(vector_store_manager=self.vector_manager)
        
        # Test 1: Grounded answer lookup
        grounded_res = engine.query("What is the required password length and complexity?", top_k=2)
        self.assertIn("retrieved_chunks", grounded_res)
        self.assertGreater(len(grounded_res["retrieved_chunks"]), 0)
        self.assertGreater(grounded_res["total_latency_sec"], 0.0)

        # Test 2: Out of scope refusal guardrail
        unrelated_res = engine.query("What is the recipe for chocolate chip cookies?", top_k=2, score_threshold=0.6)
        if not unrelated_res["retrieved_chunks"]:
            self.assertIn("could not find information", unrelated_res["answer"].lower())


if __name__ == "__main__":
    unittest.main()
