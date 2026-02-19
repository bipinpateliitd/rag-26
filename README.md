# RAG Pipeline Tutorial Series 🚀

A step-by-step tutorial series on building **Retrieval-Augmented Generation (RAG)** pipelines using LangChain — covering document loading, chunking, embeddings, and vector databases.

---

## 📚 Tutorial Steps (in Order)

| Step | Notebook | Description |
|------|----------|-------------|
| **1** | `1-document_loaders_chunking.ipynb` | Document Loaders & Text Chunking |
| **2** | `2-embedding_lecture.ipynb` | Embeddings — Concepts & Theory |
| **3** | `3-openai_embed_lecture.ipynb` | Embeddings with OpenAI |
| **4** | `4-ollama_embed_lecture.ipynb` | Embeddings with Ollama (Local LLM) |
| **5** | `5-vectordb_lecture.ipynb` | Vector DB with ChromaDB + Cosine Similarity |

---

## 🗺️ RAG Pipeline Overview

```
📄 Document Loaders  →  ✂️ Text Splitter  →  🔢 Embeddings  →  🗄️ ChromaDB  →  🔍 Retriever
     (Notebook 1)          (Notebook 1)        (Notebooks 2–4)    (Notebook 5)     (Notebook 5)
```

---

## 🗂️ Project Structure

```
rag-26/
├── 1-document_loaders_chunking.ipynb   # Step 1: Load & chunk documents
├── 2-embedding_lecture.ipynb           # Step 2: Embedding concepts
├── 3-openai_embed_lecture.ipynb        # Step 3: OpenAI embeddings
├── 4-ollama_embed_lecture.ipynb        # Step 4: Ollama local embeddings
├── 5-vectordb_lecture.ipynb            # Step 5: ChromaDB vector store & retrieval
├── data/
│   ├── ai_summit.pdf                   # Sample PDF document
│   ├── dc.txt                          # Sample text file
│   ├── gc1.txt                         # Sample text file
│   ├── gc2.txt                         # Sample text file
│   ├── sample.html                     # Sample HTML file
│   └── sample_products.csv             # Sample CSV file
├── pyproject.toml                      # Project dependencies (uv)
├── .gitignore                          # Git ignore rules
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

## 🧰 Tech Stack

| Library | Purpose |
|---------|---------|
| `langchain` | Core RAG framework |
| `langchain-openai` | OpenAI LLM & embeddings |
| `langchain-google-genai` | Google Gemini integration |
| `langchain-groq` | Groq LLM integration |
| `langchain-ollama` | Local Ollama LLM integration |
| `langchain-community` | Community loaders & tools |
| `langchain-chroma` | ChromaDB vector store integration |
| `chromadb` | Local vector database (no server needed) |
| `docling` | Advanced document parsing |
| `markitdown` | Markdown conversion |
| `pypdf` / `pymupdf` | PDF processing |
| `python-dotenv` | Environment variable management |

---

## 📋 Prerequisites

- Python **3.12+**
- `uv` package manager
- API keys for OpenAI / Google / Groq (as needed per notebook)
- [Ollama](https://ollama.com/) installed locally (for Step 4)

---

## 🗄️ Notebook 5 Highlights — ChromaDB Vector Store

**`5-vectordb_lecture.ipynb`** covers the complete indexing pipeline:

- ✅ What is a Vector Database? (vs SQL DB)
- 📐 Cosine Similarity — math, intuition, visualization
- 🗄️ ChromaDB setup with **local persistent storage** (no server needed!)
- ➕ Adding LangChain `Document` objects to ChromaDB
- 🔍 `similarity_search()` — basic semantic search
- 📊 `similarity_search_with_score()` — with cosine distance scores
- 🏷️ Metadata filtering (`filter={"topic": "AI"}`)
- 💾 Persistent storage — data survives restarts
- 🔁 `as_retriever()` — convert vector store to LangChain Runnable
- 🎯 MMR search — diversity-aware retrieval
- 🚀 Full end-to-end RAG indexing pipeline

---

## 📝 Notes

- Follow the notebooks **in order (1 → 5)** for the best learning experience.
- Each notebook is self-contained with explanations and runnable code cells.
- Sample data files in the `data/` folder are used across multiple notebooks.
- ChromaDB runs **fully locally** — data is stored in `./chroma_*` folders (gitignored).
