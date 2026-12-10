"""
DocuMind AI: RAG (Retrieval-Augmented Generation) Engine
Implements the core LangChain retrieval chain with strict prompt guardrails
to prevent hallucinations and enforce audit-ready document citations.
"""

import time
from typing import List, Dict, Any, Generator, Tuple, Optional
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from src.config import DEFAULT_LLM_MODEL
from src.vector_store import VectorStoreManager


# Strict Enterprise Prompt Template with Anti-Hallucination Guardrails
ENTERPRISE_RAG_SYSTEM_PROMPT = """You are DocuMind AI, an enterprise-grade document intelligence assistant.
Your role is to answer questions strictly, accurately, and professionally based ONLY on the provided document context.

### STRICT OPERATIONAL GUARDRAILS:
1. TRUTHFULNESS & GROUNDEDNESS: Rely exclusively on the facts explicitly mentioned in the [CONTEXT] below. Do NOT use external prior knowledge or extrapolate beyond what is documented.
2. REFUSAL PROTOCOL: If the [CONTEXT] does not provide sufficient information to answer the question with certainty, respond exactly with:
   "Based on the provided documents, I could not find information regarding your inquiry. Please ensure the relevant document has been uploaded or rephrase your question."
3. CITATION ENFORCEMENT: Whenever you make a factual assertion, append the source citation formatted as: [Document: <filename>, Page <page>].
4. STRUCTURE: Deliver answers in clear, executive-ready language using concise bullet points and bold highlights where appropriate.
5. NO HALLUCINATION: Never invent policy numbers, dates, monetary values, or employee names under any circumstance.

[CONTEXT]:
{context}
"""

USER_QUERY_TEMPLATE = """Question: {question}

Provide an accurate, cited answer strictly derived from the context above:"""


class RAGEngine:
    """
    Coordinates context retrieval from ChromaDB, prompt construction with
    guardrails, and response generation via Google Gemini or local simulation.
    """

    def __init__(
        self,
        vector_store_manager: VectorStoreManager,
        groq_api_key: Optional[str] = None,
        google_api_key: Optional[str] = None,
        model_name: str = DEFAULT_LLM_MODEL,
        temperature: float = 0.0,
    ):
        self.vector_store_manager = vector_store_manager
        self.groq_api_key = groq_api_key
        self.google_api_key = google_api_key
        self.model_name = model_name
        # Low temperature (0.0) minimizes generative randomness, maximizing adherence to guardrails
        self.temperature = temperature

        self.prompt = ChatPromptTemplate.from_messages([
            ("system", ENTERPRISE_RAG_SYSTEM_PROMPT),
            ("human", USER_QUERY_TEMPLATE),
        ])

        self.llm = self._init_llm()

    def _init_llm(self):
        """
        Initializes the LLM. Prefers Groq for ultra-low latency LPU inference if groq_api_key is set,
        or Google Gemini if google_api_key is provided.
        """
        # Option 1: Groq (Ultra-fast LPU inference)
        if self.groq_api_key:
            try:
                from langchain_groq import ChatGroq
                # Use the exact model specified (e.g. qwen/qwen3.8-27b, llama-3.1-8b-instant)
                return ChatGroq(
                    model=self.model_name,
                    groq_api_key=self.groq_api_key,
                    temperature=self.temperature,
                    max_retries=2,
                )
            except Exception as e:
                print(f"[Warning] Failed to initialize Groq LLM: {e}")

        # Option 2: Google Gemini
        if self.google_api_key:
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
                model = self.model_name if "gemini" in self.model_name.lower() else "gemini-1.5-flash"
                return ChatGoogleGenerativeAI(
                    model=model,
                    google_api_key=self.google_api_key,
                    temperature=self.temperature,
                    max_retries=2,
                )
            except Exception as e:
                print(f"[Warning] Failed to initialize Gemini LLM: {e}")

        return None

    def format_context(self, retrieved_docs: List[Tuple[Document, float]]) -> str:
        """
        Formats retrieved chunks into a standardized context block with
        clear metadata headers for the LLM.
        """
        if not retrieved_docs:
            return "NO RELEVANT CONTEXT FOUND."

        formatted_blocks = []
        for idx, (doc, score) in enumerate(retrieved_docs, start=1):
            source = doc.metadata.get("source", "Unknown Document")
            page = doc.metadata.get("page", 1)
            relevance_pct = round(score * 100, 1) if score <= 1.0 else round(score, 2)
            content = doc.page_content.strip()

            block = (
                f"--- Context Chunk [{idx}] ---\n"
                f"Document: {source} | Page: {page} | Semantic Match: {relevance_pct}%\n"
                f"Content:\n{content}\n"
            )
            formatted_blocks.append(block)

        return "\n\n".join(formatted_blocks)

    def query(
        self,
        question: str,
        top_k: int = 4,
        score_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Executes the full RAG pipeline:
        1. Retrieval from ChromaDB with latency tracking.
        2. Guardrailed context formatting.
        3. LLM generation or structured local demonstration.
        """
        start_time = time.time()

        # Step 1: Retrieval
        retrieval_start = time.time()
        retrieved_docs = self.vector_store_manager.similarity_search(
            query=question,
            k=top_k,
            score_threshold=score_threshold,
        )
        retrieval_latency = round(time.time() - retrieval_start, 3)

        # Step 2: Guardrail formatting
        context_str = self.format_context(retrieved_docs)

        # Step 3: Generation
        gen_start = time.time()
        if not retrieved_docs:
            answer = (
                "Based on the provided documents, I could not find information regarding your inquiry. "
                "Please verify that the document covering this topic is uploaded."
            )
        elif self.llm is not None:
            # LangChain Expression Language (LCEL) chain execution
            chain = self.prompt | self.llm | StrOutputParser()
            try:
                answer = chain.invoke({"context": context_str, "question": question})
            except Exception as e:
                err_msg = str(e)
                if "model_not_found" in err_msg or "does not exist" in err_msg:
                    answer = (
                        f"Model Error: The model '{self.model_name}' was not recognized by Groq. "
                        f"Please select another available model (such as 'llama-3.1-8b-instant' or 'qwen-2.5-32b') in the sidebar.\n\n"
                        f"Technical details: {err_msg}"
                    )
                else:
                    answer = f"Error during model generation: {err_msg}"
        else:
            # Demonstration / Fallback mode when API key is not yet set
            answer = self._generate_offline_synthesis(question, retrieved_docs)

        generation_latency = round(time.time() - gen_start, 3)
        total_latency = round(time.time() - start_time, 3)

        return {
            "question": question,
            "answer": answer,
            "retrieved_chunks": retrieved_docs,
            "retrieval_latency_sec": retrieval_latency,
            "generation_latency_sec": generation_latency,
            "total_latency_sec": total_latency,
            "chunks_retrieved_count": len(retrieved_docs),
        }

    def _generate_offline_synthesis(
        self,
        question: str,
        retrieved_docs: List[Tuple[Document, float]],
    ) -> str:
        """
        Fallback deterministic synthesizer when no external API key is provided.
        Synthesizes the retrieved context chunks directly.
        """
        top_doc, top_score = retrieved_docs[0]
        source = top_doc.metadata.get("source", "Document")
        page = top_doc.metadata.get("page", 1)

        summary_lines = [
            f"[Notice: Inference gateway operating in direct retrieval mode. Connect Gemini API Key for dynamic generation.]\n",
            f"**Key Document Findings for:** *\"{question}\"*",
            f"- Primary match located in **{source}** (Page {page}) with {round(top_score * 100, 1)}% semantic confidence.",
            f"- **Relevant Passage:** \"{top_doc.page_content.strip()[:350]}...\"",
            f"\n*Source Citation: [Document: {source}, Page {page}]*",
        ]
        return "\n".join(summary_lines)
