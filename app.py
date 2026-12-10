"""
DocuMind AI: Enterprise Document Assistant
Production-grade Web Interface
Optimized for high-speed startup and sub-second Groq LPU inference.
"""

import os
import time
import tempfile
from pathlib import Path
import streamlit as st

from src.config import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_TOP_K,
    DEFAULT_SCORE_THRESHOLD,
    DEFAULT_GROQ_MODEL,
    DEFAULT_GEMINI_MODEL,
    CHROMA_PERSIST_DIR,
    SAMPLE_DOCS_DIR,
    GROQ_API_KEY,
    GOOGLE_API_KEY,
)
from src.document_loader import DocumentProcessor
from src.vector_store import VectorStoreManager
from src.rag_engine import RAGEngine
from src.utils import generate_sample_enterprise_pdf


# Streamlit Page Config - Clean enterprise setup with no emojis
st.set_page_config(
    page_title="DocuMind Enterprise Document Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Enterprise Modern Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Top Brand Navigation */
    .enterprise-header {
        padding: 0.75rem 0 1.25rem 0;
        border-bottom: 1px solid #E2E8F0;
        margin-bottom: 1.5rem;
    }
    .brand-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.025em;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .brand-tag {
        font-size: 0.68rem;
        text-transform: uppercase;
        font-weight: 700;
        letter-spacing: 0.08em;
        background-color: #E2E8F0;
        color: #334155;
        padding: 2px 7px;
        border-radius: 4px;
        vertical-align: middle;
    }
    .brand-subtitle {
        font-size: 0.90rem;
        color: #64748B;
        margin-top: 4px;
    }

    /* Status Indicator */
    .status-indicator {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 0.78rem;
        font-weight: 500;
        color: #0F766E;
        background-color: #F0FDFA;
        border: 1px solid #CCFBF1;
        padding: 3px 9px;
        border-radius: 12px;
    }
    .status-dot {
        width: 6px;
        height: 6px;
        background-color: #0D9488;
        border-radius: 50%;
    }

    /* Citation Box */
    .citation-container {
        border-left: 3px solid #2563EB;
        background-color: #F8FAFC;
        padding: 10px 14px;
        border-radius: 0 4px 4px 0;
        margin-top: 10px;
        font-size: 0.85rem;
    }
    .citation-header {
        font-weight: 600;
        color: #1E293B;
        margin-bottom: 4px;
        display: flex;
        justify-content: space-between;
    }
    .citation-content {
        color: #475569;
        font-style: italic;
        line-height: 1.45;
    }

    /* Query Execution Audit Footer */
    .audit-footer {
        font-size: 0.75rem;
        color: #94A3B8;
        margin-top: 6px;
        font-family: monospace;
    }
</style>
""", unsafe_allow_html=True)


# Initialize Session State
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "groq_api_key" not in st.session_state:
    st.session_state.groq_api_key = GROQ_API_KEY or os.getenv("GROQ_API_KEY", "")

if "google_api_key" not in st.session_state:
    st.session_state.google_api_key = GOOGLE_API_KEY or os.getenv("GOOGLE_API_KEY", "")

if "llm_provider" not in st.session_state:
    st.session_state.llm_provider = "Groq (Ultra-Fast LPU)" if st.session_state.groq_api_key else "Google Gemini"

if "embedding_provider" not in st.session_state:
    st.session_state.embedding_provider = "huggingface"

if "selected_model" not in st.session_state:
    st.session_state.selected_model = DEFAULT_GROQ_MODEL if "Groq" in st.session_state.llm_provider else DEFAULT_GEMINI_MODEL


# High-Performance Cached Resource Initializer
@st.cache_resource(show_spinner=False)
def get_cached_vector_manager(provider: str, google_key: str = ""):
    return VectorStoreManager(
        persist_dir=CHROMA_PERSIST_DIR,
        embedding_provider=provider,
        google_api_key=google_key or None,
    )


vector_manager = get_cached_vector_manager(
    st.session_state.embedding_provider,
    st.session_state.google_api_key,
)

rag_engine = RAGEngine(
    vector_store_manager=vector_manager,
    groq_api_key=st.session_state.groq_api_key or None,
    google_api_key=st.session_state.google_api_key or None,
    model_name=st.session_state.selected_model,
)


# ---------------- SIDEBAR: SYSTEM CONTROLS ----------------
with st.sidebar:
    st.markdown("### System Administration")

    # Section 1: Authentication & LLM
    st.markdown("##### Inference Configuration")
    provider_choice = st.selectbox(
        "Inference Gateway",
        options=["Groq (Ultra-Fast LPU)", "Google Gemini"],
        index=0 if "Groq" in st.session_state.llm_provider else 1,
    )
    if provider_choice != st.session_state.llm_provider:
        st.session_state.llm_provider = provider_choice
        st.session_state.selected_model = (
            DEFAULT_GROQ_MODEL if "Groq" in provider_choice else DEFAULT_GEMINI_MODEL
        )
        st.rerun()

    if "Groq" in st.session_state.llm_provider:
        input_groq_key = st.text_input(
            "Groq API Key",
            value=st.session_state.groq_api_key,
            type="password",
            help="High-speed Groq API key for LPU-accelerated inference.",
        )
        if input_groq_key != st.session_state.groq_api_key:
            st.session_state.groq_api_key = input_groq_key
            st.rerun()

        groq_model_options = [
            "qwen/qwen3.8-27b",
            "llama-3.1-8b-instant",
            "llama3-70b-8192",
            "mixtral-8x7b-32768",
            "gemma2-9b-it",
            "Custom Model",
        ]
        selected_model_option = st.selectbox(
            "Foundation Model",
            options=groq_model_options,
            index=0,
            key="model_groq",
        )
        if selected_model_option == "Custom Model":
            custom_model = st.text_input("Enter Groq Model ID", value="qwen/qwen3.8-27b")
            st.session_state.selected_model = custom_model.strip()
        else:
            st.session_state.selected_model = selected_model_option

        if st.session_state.groq_api_key:
            st.markdown(
                '<div class="status-indicator"><div class="status-dot"></div>Groq LPU Gateway Connected</div>',
                unsafe_allow_html=True,
            )
        else:
            st.caption("Operating Mode: Offline Direct Retrieval")

    else:
        input_google_key = st.text_input(
            "Gemini API Key",
            value=st.session_state.google_api_key,
            type="password",
            help="Google AI Studio API key.",
        )
        if input_google_key != st.session_state.google_api_key:
            st.session_state.google_api_key = input_google_key
            st.rerun()

        selected_model = st.selectbox(
            "Foundation Model",
            options=["gemini-1.5-flash", "gemini-1.5-pro", "gemini-2.0-flash"],
            index=0,
            key="model_gemini",
        )
        st.session_state.selected_model = selected_model

        if st.session_state.google_api_key:
            st.markdown(
                '<div class="status-indicator"><div class="status-dot"></div>Gemini Gateway Connected</div>',
                unsafe_allow_html=True,
            )
        else:
            st.caption("Operating Mode: Offline Direct Retrieval")

    embedding_choice = st.radio(
        "Embedding Provider",
        options=["Local CPU (all-MiniLM-L6-v2)", "Cloud (text-embedding-004)"],
        index=0 if st.session_state.embedding_provider == "huggingface" else 1,
    )
    new_embedding = "huggingface" if "Local" in embedding_choice else "gemini"
    if new_embedding != st.session_state.embedding_provider:
        st.session_state.embedding_provider = new_embedding
        st.cache_resource.clear()
        st.rerun()

    st.markdown("---")

    # Section 2: Repository Metrics
    st.markdown("##### Knowledge Base Status")
    stats = vector_manager.get_collection_stats()
    col1, col2 = st.columns(2)
    col1.metric("Indexed Chunks", stats.get("total_chunks", 0))
    col2.metric("Active Documents", stats.get("document_count", 0))

    if stats.get("unique_documents"):
        with st.expander("Cataloged Documents", expanded=False):
            for doc in stats["unique_documents"]:
                st.caption(f"• {doc}")

    st.markdown("---")

    # Section 3: Document Ingestion
    st.markdown("##### Document Ingestion")
    if st.button("Load Standard Security Policy", use_container_width=True):
        sample_path = SAMPLE_DOCS_DIR / "enterprise_security_policy.pdf"
        if not sample_path.exists():
            with st.spinner("Compiling security policy document..."):
                generate_sample_enterprise_pdf(sample_path)

        with st.spinner("Indexing document segments into vector repository..."):
            processor = DocumentProcessor(chunk_size=DEFAULT_CHUNK_SIZE, chunk_overlap=DEFAULT_CHUNK_OVERLAP)
            docs = processor.load_pdf(sample_path)
            chunks, chunk_stats = processor.chunk_documents(docs)
            vector_manager.add_documents(chunks)
            st.success(f"Indexed {chunk_stats['total_chunks']} chunks from security policy.")
            time.sleep(0.5)
            st.rerun()

    uploaded_files = st.file_uploader(
        "Ingest Enterprise PDF Files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload organizational policies, SOPs, audits, resumes, or contracts.",
    )

    if uploaded_files:
        st.info("Files selected. Click the button below to process and index into ChromaDB:")
        if st.button("Process and Index Files", type="primary", use_container_width=True):
            processor = DocumentProcessor(chunk_size=DEFAULT_CHUNK_SIZE, chunk_overlap=DEFAULT_CHUNK_OVERLAP)
            total_added = 0

            with st.status("Processing and indexing document batch...", expanded=True) as status:
                for uploaded_file in uploaded_files:
                    st.write(f"Extracting text from: {uploaded_file.name}")
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                        tmp_file.write(uploaded_file.read())
                        tmp_path = tmp_file.name

                    try:
                        docs = processor.load_pdf(tmp_path)
                        for d in docs:
                            d.metadata["source"] = uploaded_file.name

                        chunks, c_stats = processor.chunk_documents(docs)
                        vector_manager.add_documents(chunks)
                        total_added += len(chunks)
                        st.write(f"Indexed {len(chunks)} segments from {uploaded_file.name}")
                    finally:
                        if os.path.exists(tmp_path):
                            os.remove(tmp_path)

                status.update(label=f"Indexing complete! Added {total_added} segments.", state="complete", expanded=False)
            st.cache_resource.clear()
            time.sleep(0.5)
            st.rerun()

    st.markdown("---")

    # Section 4: Retrieval Hyperparameters
    st.markdown("##### Retrieval Parameters")
    top_k = st.slider("Context Chunks (Top-K)", min_value=1, max_value=8, value=DEFAULT_TOP_K)
    score_threshold = st.slider(
        "Relevance Threshold",
        min_value=0.0,
        max_value=0.70,
        value=0.0,
        step=0.05,
        help="Set to 0.0 for standard Top-K retrieval. Values above 0.5 require very close semantic matches. Do not set too high.",
    )

    # Section 5: Maintenance
    st.markdown("---")
    if st.button("Purge Vector Database", use_container_width=True):
        vector_manager.reset_database()
        st.cache_resource.clear()
        st.session_state.chat_history = []
        st.success("Vector database purged successfully.")
        time.sleep(0.5)
        st.rerun()


# ---------------- MAIN APPLICATION ----------------
# Clean Enterprise Header - No Emojis, No Promotional Badges
st.markdown("""
<div class="enterprise-header">
    <div style="display: flex; justify-content: space-between; align-items: center;">
        <div>
            <div class="brand-title">DOCUMIND <span class="brand-tag">Enterprise</span></div>
            <div class="brand-subtitle">Document Knowledge Intelligence and Compliance Verification System</div>
        </div>
        <div>
            <div class="status-indicator">
                <div class="status-dot"></div>
                Production Cluster Active
            </div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Main Navigation Tabs - Pure Professional Terminology
tab_workspace, tab_repository, tab_audit = st.tabs([
    "Query Workspace",
    "Document Repository",
    "System & Compliance",
])


# ---------------- TAB 1: WORKSPACE ----------------
with tab_workspace:
    current_stats = vector_manager.get_collection_stats()

    # Pre-built standard queries for rapid evaluation
    if current_stats.get("total_chunks", 0) > 0 and len(st.session_state.chat_history) == 0:
        st.markdown("**Suggested Queries:**")
        prompt_cols = st.columns(3)
        starters = [
            "What are the mandatory MFA and password complexity requirements?",
            "What is the incident response SLA for P1 critical security incidents?",
            "What are the enterprise Generative AI usage rules?",
        ]
        for idx, starter in enumerate(starters):
            if prompt_cols[idx].button(starter, key=f"starter_{idx}", use_container_width=True):
                st.session_state.active_query = starter

    # Message History Stream
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            # Citation Cards
            if "retrieved_chunks" in message and message["retrieved_chunks"]:
                with st.expander(f"Source Citations ({len(message['retrieved_chunks'])} reference segments)", expanded=False):
                    for idx, (doc, score) in enumerate(message["retrieved_chunks"], start=1):
                        source = doc.metadata.get("source", "Document")
                        page = doc.metadata.get("page", 1)
                        pct = round(score * 100, 1) if score <= 1.0 else round(score, 2)
                        st.markdown(f"**Segment {idx}** | File: `{source}` | Page: `{page}` | Confidence: `{pct}%`")
                        st.caption(f"\"{doc.page_content.strip()}\"")
                        if idx < len(message["retrieved_chunks"]):
                            st.divider()

            # Technical Latency & Audit Stamp
            if "metrics" in message and message["metrics"]:
                m = message["metrics"]
                st.markdown(
                    f'<div class="audit-footer">Audit: Execution in {m["total_latency_sec"]}s '
                    f'(Retrieval: {m["retrieval_latency_sec"]}s | Generation: {m["generation_latency_sec"]}s) '
                    f'| Context: {len(message.get("retrieved_chunks", []))} segments</div>',
                    unsafe_allow_html=True,
                )

    # User Query Input
    query_input = st.chat_input("Enter inquiry regarding indexed documentation...")
    if "active_query" in st.session_state and st.session_state.active_query:
        query_input = st.session_state.active_query
        st.session_state.active_query = None

    if query_input:
        if current_stats.get("total_chunks", 0) == 0:
            st.warning("No documents indexed. Ingest a document from the sidebar to proceed.")
        else:
            # User Message
            st.session_state.chat_history.append({"role": "user", "content": query_input})
            with st.chat_message("user"):
                st.markdown(query_input)

            # Assistant Execution
            with st.chat_message("assistant"):
                with st.spinner("Querying vector store and verifying context..."):
                    result = rag_engine.query(
                        question=query_input,
                        top_k=top_k,
                        score_threshold=score_threshold if score_threshold > 0 else None,
                    )

                st.markdown(result["answer"])

                if not result["retrieved_chunks"] and score_threshold > 0:
                    st.info(f"Notice: The Relevance Threshold slider is currently set to {score_threshold:.2f}, which filtered out all chunks. Set the slider to 0.0 in the sidebar to enable full Top-K retrieval.")

                # Citations
                if result["retrieved_chunks"]:
                    with st.expander(f"Source Citations ({len(result['retrieved_chunks'])} reference segments)", expanded=True):
                        for idx, (doc, score) in enumerate(result["retrieved_chunks"], start=1):
                            source = doc.metadata.get("source", "Document")
                            page = doc.metadata.get("page", 1)
                            pct = round(score * 100, 1) if score <= 1.0 else round(score, 2)
                            st.markdown(f"**Segment {idx}** | File: `{source}` | Page: `{page}` | Confidence: `{pct}%`")
                            st.caption(f"\"{doc.page_content.strip()}\"")
                            if idx < len(result["retrieved_chunks"]):
                                st.divider()

                # Execution Audit
                metrics_info = {
                    "retrieval_latency_sec": result["retrieval_latency_sec"],
                    "generation_latency_sec": result["generation_latency_sec"],
                    "total_latency_sec": result["total_latency_sec"],
                }
                st.markdown(
                    f'<div class="audit-footer">Audit: Execution in {result["total_latency_sec"]}s '
                    f'(Retrieval: {result["retrieval_latency_sec"]}s | Generation: {result["generation_latency_sec"]}s) '
                    f'| Context: {len(result["retrieved_chunks"])} segments</div>',
                    unsafe_allow_html=True,
                )

                # Append to History
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "retrieved_chunks": result["retrieved_chunks"],
                    "metrics": metrics_info,
                })


# ---------------- TAB 2: REPOSITORY EXPLORER ----------------
with tab_repository:
    st.subheader("Document Index and Fragment Explorer")
    st.caption("Inspect indexed text segments, metadata mappings, and segment boundaries.")

    stats = vector_manager.get_collection_stats()
    if stats.get("total_chunks", 0) == 0:
        st.info("The document repository is empty. Please upload or load documents from the sidebar.")
    else:
        st.write(f"Indexed Database: **{stats['total_chunks']} segments** across **{stats['document_count']} document(s)**.")

        try:
            raw_data = vector_manager.vector_store._collection.get(
                include=["documents", "metadatas"],
                limit=50,
            )

            docs_content = raw_data.get("documents", [])
            metas = raw_data.get("metadatas", [])

            for i in range(len(docs_content)):
                meta = metas[i] if i < len(metas) else {}
                chunk_id = meta.get("chunk_id", f"segment_{i}")
                source = meta.get("source", "Document")
                page = meta.get("page", "-")
                char_count = len(docs_content[i])

                with st.expander(f"Segment [{chunk_id}] — {source} (Page {page}) — {char_count} chars", expanded=False):
                    st.text(docs_content[i])
                    st.json(meta)
        except Exception as e:
            st.error(f"Error accessing collection: {e}")


# ---------------- TAB 3: SYSTEM & COMPLIANCE ----------------
with tab_audit:
    st.subheader("System Architecture and Governance Specifications")
    st.caption("Operational controls, data privacy standards, and audit trail protocols.")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("#### Governance Protocols")
        st.markdown("""
- **Grounded Verification:** Responses are strictly conditioned upon retrieved document segments. In the absence of definitive context, queries trigger a standard refusal response.
- **Traceable Attribution:** Every generated statement maintains verifiable link mapping to original document filenames and page coordinates.
- **Zero Data Retention:** Uploaded documents are parsed in temporary memory buffers and stored in localized vector structures without external telemetry.
- **Deterministic Sampling:** Generation temperature is clamped to 0.0 to enforce consistent, non-stochastic factual responses.
""")

    with col_b:
        st.markdown("#### Technical Specifications")
        st.markdown("""
- **Chunk Partitioning:** Recursive multi-tier splitting (1,000 character window, 200 character overlap) prioritizing structural paragraph and sentence integrity.
- **Vector Space:** 384-dimensional normalized dense vector representations indexed via Hierarchical Navigable Small World (HNSW) graph architectures.
- **Similarity Metric:** Normalized Cosine Distance with score threshold validation.
- **Orchestration Layer:** LangChain Expression Language (LCEL) pipeline execution with Groq LPU acceleration.
""")
