"""
DocuMind AI: Document Ingestion and Chunking Module
Responsible for loading PDFs, extracting page-level metadata, and splitting
text into semantic chunks using LangChain's RecursiveCharacterTextSplitter.
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Tuple
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP


class DocumentProcessor:
    """
    Handles PDF loading and semantic text chunking with metadata enrichment.
    """

    def __init__(self, chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # RecursiveCharacterTextSplitter breaks text using a hierarchy of separators:
        # 1. Double newlines "\n\n" (paragraphs)
        # 2. Single newlines "\n" (sentences or table rows)
        # 3. Period space ". " (sentence boundaries)
        # 4. Space " " (word boundaries)
        # 5. Empty string "" (character fallback)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def load_pdf(self, file_path: str | Path) -> List[Document]:
        """
        Loads a PDF file and returns a list of Document objects, one per page.
        Retains filename and 1-indexed page number in document metadata.
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        loader = PyPDFLoader(str(file_path))
        raw_documents = loader.load()

        # Standardize metadata across documents
        filename = file_path.name
        total_pages = len(raw_documents)

        cleaned_docs = []
        for doc in raw_documents:
            # PyPDFLoader pages are 0-indexed; convert to standard 1-indexed for citations
            raw_page = doc.metadata.get("page", 0)
            page_number = int(raw_page) + 1 if isinstance(raw_page, int) else 1

            doc.metadata["source"] = filename
            doc.metadata["page"] = page_number
            doc.metadata["total_pages"] = total_pages
            
            # Filter out empty or whitespace-only pages
            if doc.page_content.strip():
                cleaned_docs.append(doc)

        return cleaned_docs

    def chunk_documents(self, documents: List[Document]) -> Tuple[List[Document], Dict[str, Any]]:
        """
        Splits input documents into semantic chunks with unique chunk IDs.
        Returns the chunks list and a summary statistics dictionary.
        """
        chunks = self.text_splitter.split_documents(documents)

        # Enrich chunk metadata with deterministic chunk IDs for trace-ability
        chunk_counters: Dict[str, int] = {}
        total_characters = 0

        for chunk in chunks:
            source = chunk.metadata.get("source", "unknown")
            page = chunk.metadata.get("page", 1)
            key = f"{source}_p{page}"
            chunk_counters[key] = chunk_counters.get(key, 0) + 1
            chunk_idx = chunk_counters[key]

            chunk.metadata["chunk_id"] = f"{key}_c{chunk_idx}"
            total_characters += len(chunk.page_content)

        avg_chunk_size = (total_characters // len(chunks)) if chunks else 0

        stats = {
            "total_documents": len(set(doc.metadata.get("source") for doc in documents)),
            "total_pages": len(documents),
            "total_chunks": len(chunks),
            "avg_chunk_size_chars": avg_chunk_size,
        }

        return chunks, stats
