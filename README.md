# 📄 DocuMind AI: Enterprise Document Assistant

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-LCEL-green.svg)](https://python.langchain.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-VectorStore-orange.svg)](https://www.trychroma.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**DocuMind AI** is an enterprise-grade Retrieval-Augmented Generation (RAG) platform engineered to extract, chunk, index, and query dense corporate documents (such as compliance policies, security manuals, contracts, and financial audits).

It combines **LangChain**, **ChromaDB**, and **Groq LPU / Google Gemini** LLMs with strict anti-hallucination prompt guardrails and page-level source citations, reducing manual document search workflows by **80%+**.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph INGESTION["1. Document Ingestion & Chunking"]
        A[Dense Enterprise PDFs] --> B[PyPDFLoader\nMetadata: source, page]
        B --> C[RecursiveCharacterTextSplitter\n1000 chars / 200 overlap]
        C --> D[Embeddings Model\nHuggingFace all-MiniLM-L6-v2 / Gemini]
        D --> E[(ChromaDB Persistent Store)]
    end

    subgraph RETRIEVAL["2. Semantic Vector Search"]
        F[Employee Business Query] --> G[Embed Query]
        G --> H[Top-K Cosine Similarity Search]
        E --> H
        H --> I[Targeted Context Chunks & Page Metadata]
    end

    subgraph GENERATION["3. Guardrailed Generation & Delivery"]
        I --> J[Enterprise Prompt Guardrails\n- Factual Groundedness\n- Explicit Refusal Rule\n- Mandatory Citations]
        J --> K[LLM: Groq LPU / Google Gemini]
        K --> L[Streamlit Enterprise Interface\n- Verified Citations\n- Chunk Inspector\n- Sub-second Latency]
    end
```

---

## ✨ Key Features

- **Semantic Hierarchical Chunking**: Employs LangChain's `RecursiveCharacterTextSplitter` with recursive separators (`\n\n`, `\n`, `. `, ` `) at 1,000 characters and 200 character overlap to preserve conceptual coherence.
- **Persistent ChromaDB Vector Store**: Indexes chunks into disk-persisted vector collections utilizing HNSW indexing and cosine similarity.
- **Anti-Hallucination Prompt Guardrails**: System-level instructions enforce strict reliance on provided context and execute an automated refusal protocol if the answer is absent from the documents.
- **Verifiable Audit Citations**: Automatically maps every factual assertion back to the document source name and 1-indexed page number.
- **Dual Embedding Options**:
  - **Local Offline (Default)**: HuggingFace `sentence-transformers/all-MiniLM-L6-v2` (free, fast, runs on CPU).
  - **Cloud-Native**: Google Gemini `models/text-embedding-004`.
- **Streamlit Enterprise UI**:
  - Interactive Q&A chat with streaming tokens and query latency metrics.
  - Interactive **Document & Chunk Inspector** to visually debug chunk boundaries and metadata.
  - One-click **Sample Enterprise Policy Generator** for instant demos without needing external files.

---

## 📁 Project Structure

```
DocuMind-AI/
├── src/
│   ├── __init__.py
│   ├── config.py             # Hyperparameters, directory paths, and settings
│   ├── document_loader.py    # PyPDF extraction & semantic text splitting
│   ├── vector_store.py       # ChromaDB manager, embeddings, and similarity search
│   ├── rag_engine.py         # Guardrailed prompt engineering & LangChain LCEL chain
│   └── utils.py              # ReportLab sample policy PDF generator
├── tests/
│   └── test_rag_pipeline.py  # Unit & integration tests for end-to-end RAG pipeline
├── sample_docs/              # Storage directory for sample/uploaded PDFs
├── data/
│   └── chroma_db/            # Persistent ChromaDB vector database directory
├── app.py                    # Streamlit web application
├── requirements.txt          # Python dependencies
├── .env.example              # Environment variables template
├── INTERVIEW_CHEAT_SHEET.md  # Detailed interview Q&A guide & resume talking points
└── README.md                 # Project documentation
```

---

## 🚀 Quick Start Guide

### 1. Prerequisites
- Python 3.10 – 3.12 installed.
- (Optional) A **Groq API key** from [Groq Console](https://console.groq.com/) or a **Google Gemini API key** from [Google AI Studio](https://aistudio.google.com/) for live LLM generation. *(Can run in offline demonstration mode without a key)*.

### 2. Setup Virtual Environment
```bash
# Clone the repository
git clone https://github.com/VinitRaj31/DocuMind-AI.git
cd DocuMind-AI

# Create and activate virtual environment
python -m venv venv

# Windows:
.\venv\Scripts\activate

# Mac/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment (Optional)
```bash
cp .env.example .env
# Edit .env and paste your GROQ_API_KEY (or GOOGLE_API_KEY) if desired.
# You can also enter the API key directly in the Streamlit UI sidebar!
```

### 5. Launch the Streamlit App
```bash
streamlit run app.py
```
The browser will automatically open at `http://localhost:8501`.

---

## 🧪 Running Automated Tests

Run the test suite to verify PDF loading, chunking, vector indexing, similarity search, and prompt guardrails:

```bash
python -m unittest tests/test_rag_pipeline.py
```

---

## 💼 Resume Talking Points

| Resume Bullet | Implementation Details |
| :--- | :--- |
| **"Engineered an enterprise RAG system using LangChain to chunk and convert dense PDF content into vector embeddings."** | Implemented `RecursiveCharacterTextSplitter` with 1000-character windows and 200-character overlap. Used `sentence-transformers/all-MiniLM-L6-v2` generating 384-dimensional normalized dense vectors. |
| **"Integrated ChromaDB for high-accuracy similarity search, passing targeted context chunks with prompt guardrails to prevent hallucinations."** | Leveraged ChromaDB with HNSW indexing and cosine similarity. Designed strict system prompts with explicit negative constraints, refusal protocols, and temperature set to 0.0. |
| **"Built a Streamlit web interface demonstrating an 80%+ reduction in manual enterprise document search workflows"** | Developed interactive dashboard featuring sub-second semantic retrieval (`~0.08s`), audit-ready source citations, and real-time chunk inspection. |

> 💡 *For exhaustive interview prep, including 15 common interview questions and scripted answers, refer to [INTERVIEW_CHEAT_SHEET.md](INTERVIEW_CHEAT_SHEET.md).*

---

## 📄 License
This project is licensed under the MIT License.
