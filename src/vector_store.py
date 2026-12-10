"""
DocuMind AI: ChromaDB Vector Store Manager
Handles embedding model selection, vector indexing, persistence, and
similarity search with cosine relevance scoring.
"""

import os
import shutil
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from langchain_core.documents import Document
from langchain_chroma import Chroma

from src.config import (
    CHROMA_PERSIST_DIR,
    DEFAULT_COLLECTION_NAME,
    DEFAULT_TOP_K,
    DEFAULT_SCORE_THRESHOLD,
    DEFAULT_HUGGINGFACE_EMBEDDING,
    DEFAULT_GEMINI_EMBEDDING,
)


class VectorStoreManager:
    """
    Manages persistent ChromaDB vector operations, embedding models,
    and similarity retrieval.
    """

    def __init__(
        self,
        persist_dir: Path = CHROMA_PERSIST_DIR,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embedding_provider: str = "huggingface",
        google_api_key: Optional[str] = None,
    ):
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self.embedding_provider = embedding_provider
        self.google_api_key = google_api_key

        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_function = self._init_embeddings()
        self.vector_store = self._init_chroma()

    def _init_embeddings(self):
        """
        Initializes the embedding function.
        Defaults to local HuggingFace embeddings (all-MiniLM-L6-v2) to provide
        instant, free, and offline vector representations.
        Falls back or switches to Google Gemini embeddings if requested.
        """
        if self.embedding_provider == "gemini" and self.google_api_key:
            try:
                from langchain_google_genai import GoogleGenerativeAIEmbeddings
                return GoogleGenerativeAIEmbeddings(
                    model=DEFAULT_GEMINI_EMBEDDING,
                    google_api_key=self.google_api_key,
                )
            except Exception as e:
                print(f"[Warning] Failed to init Gemini embeddings: {e}. Falling back to HuggingFace.")

        # Default local embeddings: all-MiniLM-L6-v2 (imported lazily to prevent startup lag)
        # Dimensions: 384, highly optimized for semantic retrieval
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name=DEFAULT_HUGGINGFACE_EMBEDDING,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    def _init_chroma(self) -> Chroma:
        """
        Initializes or connects to an existing persistent ChromaDB instance.
        """
        return Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embedding_function,
            persist_directory=str(self.persist_dir),
        )

    def add_documents(self, documents: List[Document]) -> int:
        """
        Batches and indexes chunked documents into ChromaDB.
        Returns the number of documents added.
        """
        if not documents:
            return 0

        self.vector_store.add_documents(documents)
        return len(documents)

    def similarity_search(
        self,
        query: str,
        k: int = DEFAULT_TOP_K,
        score_threshold: Optional[float] = None,
    ) -> List[Tuple[Document, float]]:
        """
        Executes similarity search on indexed vector embeddings.
        Returns a list of tuples containing: (Document, relevance_score).
        A higher score means higher semantic similarity.
        """
        if not query.strip():
            return []

        # similarity_search_with_relevance_scores returns tuples of (doc, score)
        raw_results = self.vector_store.similarity_search_with_relevance_scores(query=query, k=k)

        # Normalize score into a clean [0.0, 1.0] range
        results = []
        for doc, score in raw_results:
            normalized_score = max(0.0, min(1.0, float(score)))
            if score_threshold is None or normalized_score >= score_threshold:
                results.append((doc, normalized_score))

        return results

    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Returns diagnostic statistics about current vector store state.
        Useful for UI status badges and interview demonstrations.
        """
        try:
            collection = self.vector_store._collection
            count = collection.count()

            # Retrieve distinct documents if collection is non-empty
            unique_sources = set()
            if count > 0:
                metadata_sample = collection.get(include=["metadatas"])
                for meta in metadata_sample.get("metadatas", []):
                    if meta and "source" in meta:
                        unique_sources.add(meta["source"])

            return {
                "total_chunks": count,
                "unique_documents": list(sorted(unique_sources)),
                "document_count": len(unique_sources),
                "collection_name": self.collection_name,
                "persist_directory": str(self.persist_dir),
            }
        except Exception as e:
            return {
                "total_chunks": 0,
                "unique_documents": [],
                "document_count": 0,
                "error": str(e),
            }

    def reset_database(self) -> bool:
        """
        Clears the ChromaDB collection and database files.
        """
        try:
            # Delete collection
            self.vector_store.delete_collection()
            # Recreate empty instance
            self.vector_store = self._init_chroma()
            return True
        except Exception:
            # Fallback: remove directory and recreate
            try:
                shutil.rmtree(self.persist_dir, ignore_errors=True)
                self.persist_dir.mkdir(parents=True, exist_ok=True)
                self.vector_store = self._init_chroma()
                return True
            except Exception as e:
                print(f"Error resetting database: {e}")
                return False
