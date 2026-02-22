# RAG Pipeline Tutorial Series 🚀

A comprehensive, step-by-step tutorial series on building **Retrieval-Augmented Generation (RAG)** pipelines using LangChain — from document loading and chunking to hybrid search, reranking, and a full-stack chatbot with memory.

---

## 📚 Tutorial Steps (in Order)

| Step | Notebook | Description |
|------|----------|-------------|
| **1** | `1-document_loaders_chunking.ipynb` | Document Loaders & Text Chunking |
| **2** | `2-embedding_lecture.ipynb` | Embeddings — Concepts & Theory |
| **3** | `3-openai_embed_lecture.ipynb` | Embeddings with OpenAI |
| **4** | `4-ollama_embed_lecture.ipynb` | Embeddings with Ollama (Local LLM) |
| **5** | `5-vectordb_lecture.ipynb` | Vector DB with ChromaDB + Cosine Similarity |
| **5b** | `5b-lecture.ipynb` | Hybrid Search + Reranking (BM25 + Dense + Cross-Encoder) |
| **6a** | `6a-retrival_pipeline_complete.ipynb` | Complete RAG Pipeline: PDF → Retrieval + Reranking |
| **6b** | `6b-complete-pipeline.ipynb` | End-to-End RAG Pipeline with Generation |
| **7** | `7_complete-rag_pipeline.ipynb` | Hybrid RAG Pipeline — Indian Constitution |

---

## 🗺️ RAG Pipeline Overview

```
📄 Document Loaders  →  ✂️ Text Splitter  →  🔢 Embeddings  →  🗄️ ChromaDB  →  🔍 Retriever  →  🤖 LLM
     (Notebook 1)          (Notebook 1)        (Notebooks 2–4)    (Notebook 5)     (Notebooks 5b, 6a, 6b, 7)
```

### Hybrid Retrieval (Advanced)
```
📄 PDF  →  ✂️ Chunks  →  BM25 Retriever (sparse)  ┐
                       →  Dense Retriever (OpenAI)  ┤ → 🔀 EnsembleRetriever → 🎯 Reranker → 🤖 LLM
                                                    ┘
```

---

## 🗂️ Project Structure

```
rag-26/
├── 1-document_loaders_chunking.ipynb       # Step 1: Load & chunk documents
├── 2-embedding_lecture.ipynb               # Step 2: Embedding concepts
├── 3-openai_embed_lecture.ipynb            # Step 3: OpenAI embeddings
├── 4-ollama_embed_lecture.ipynb            # Step 4: Ollama local embeddings
├── 5-vectordb_lecture.ipynb                # Step 5: ChromaDB vector store & retrieval
├── 5b-lecture.ipynb                        # Step 5b: Hybrid search + reranking
├── 6a-retrival_pipeline_complete.ipynb     # Step 6a: Full retrieval pipeline + reranking
├── 6b-complete-pipeline.ipynb              # Step 6b: Full pipeline with generation
├── 7_complete-rag_pipeline.ipynb           # Step 7: Hybrid RAG pipeline (Indian Constitution)
├── rag_api.py                              # FastAPI backend — RAG chatbot with memory
├── frontend/                               # React + Vite chatbot UI
│   ├── src/
│   │   ├── App.jsx                         # Chat interface with conversation history
│   │   └── App.css                         # Styling
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── data/
│   ├── indian_constitution.pdf             # Source PDF for the chatbot
│   ├── ai_summit.pdf                       # Sample PDF document
│   ├── SCHEMES.pdf                         # Additional PDF document
│   ├── dc.txt                              # Sample text file
│   ├── gc1.txt                             # Sample text file
│   ├── gc2.txt                             # Sample text file
│   ├── sample.html                         # Sample HTML file
│   └── sample_products.csv                 # Sample CSV file
├── chroma_hybrid_rag/                      # Persisted ChromaDB vector store (gitignored)
├── pyproject.toml                          # Project dependencies (uv)
├── .gitignore                              # Git ignore rules
└── README.md
```

---

## ⚙️ Setup & Installation

This project uses [uv](https://docs.astral.sh/uv/) for dependency management.

### 1. Install `uv` (if not already installed)
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Clone the repository
```bash
git clone https://github.com/bipinpateliitd/rag-26.git
cd rag-26
```

### 3. Install dependencies
```bash
uv sync
```

### 4. Set up environment variables

Create a `.env` file in the root directory and add your API keys:
```env
OPENAI_API_KEY=your_openai_api_key
GOOGLE_API_KEY=your_google_api_key
GROQ_API_KEY=your_groq_api_key
```

> ⚠️ **Never commit `.env` to Git!** It is already listed in `.gitignore`.

### 5. Launch Jupyter
```bash
uv run jupyter lab
```

---

## 🤖 Running the RAG Chatbot (Full-Stack)

The project includes a **FastAPI backend** + **React frontend** chatbot that answers questions about the Indian Constitution, with short-term conversation memory.

### Start the API backend
```bash
uv run uvicorn rag_api:app --reload --port 8000
```

- API docs available at: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`

### Start the React frontend
```bash
cd frontend
npm install
npm run dev
```

- Opens at: `http://localhost:5173`

### How it works
1. Loads `data/indian_constitution.pdf` at startup
2. Chunks and indexes into **ChromaDB** (persisted — only re-indexes if empty)
3. Uses **Hybrid Retrieval** (BM25 sparse + OpenAI dense, 20/80 weight)
4. Sends retrieved context + last **3 conversation turns** to `gpt-4.1-nano`
5. Returns answer with source page references

---

## 🧰 Tech Stack

| Library | Purpose |
|---------|---------|
| `langchain` | Core RAG framework |
| `langchain-openai` | OpenAI LLM & embeddings |
| `langchain-google-genai` | Google Gemini integration |
| `langchain-groq` | Groq LLM integration |
| `langchain-ollama` | Local Ollama LLM integration |
| `langchain-community` | Community loaders & tools (BM25, PyPDF) |
| `langchain-chroma` | ChromaDB vector store integration |
| `langchain-classic` | EnsembleRetriever for hybrid search |
| `chromadb` | Local vector database (no server needed) |
| `flashrank` | Cross-Encoder reranking |
| `rank-bm25` | BM25 sparse retrieval |
| `sentence-transformers` | Sentence embeddings |
| `fastapi` + `uvicorn` | REST API backend |
| `docling` | Advanced document parsing |
| `markitdown` | Markdown conversion |
| `pypdf` / `pymupdf` | PDF processing |
| `python-dotenv` | Environment variable management |
| React + Vite | Frontend chatbot UI |

---

## 📋 Prerequisites

- Python **3.12+**
- `uv` package manager
- Node.js **18+** (for the React frontend)
- API keys for OpenAI / Google / Groq (as needed per notebook)
- [Ollama](https://ollama.com/) installed locally (for Step 4)

---

## 📓 Notebook Highlights

### 🗄️ Notebook 5 — ChromaDB Vector Store
- What is a Vector Database? (vs SQL DB)
- Cosine Similarity — math, intuition, visualization
- ChromaDB setup with **local persistent storage**
- `similarity_search()` and `similarity_search_with_score()`
- Metadata filtering, `as_retriever()`, MMR search
- Full end-to-end RAG indexing pipeline

### 🔀 Notebook 5b — Hybrid Search + Reranking
- BM25 sparse retrieval
- Dense retrieval with OpenAI embeddings
- `EnsembleRetriever` combining sparse + dense (weighted)
- Cross-Encoder reranking with `FlashRank`

### 🚀 Notebooks 6a & 6b — Complete RAG Pipeline
- End-to-end: PDF loading → chunking → embeddings → ChromaDB → retrieval → reranking → generation
- LangChain LCEL chains for generation

### 🇮🇳 Notebook 7 — Hybrid RAG (Indian Constitution)
- Full hybrid RAG pipeline on the Indian Constitution PDF
- Foundation for the live chatbot API

---

## 📝 Notes

- Follow the notebooks **in order (1 → 7)** for the best learning experience.
- Each notebook is self-contained with explanations and runnable code cells.
- Sample data files in the `data/` folder are used across multiple notebooks.
- ChromaDB runs **fully locally** — data is stored in `./chroma_*` folders (gitignored).
- The backend skips re-indexing if ChromaDB already has documents — fast restarts!
