"""
FastAPI backend for the Indian Constitution RAG chatbot.
Mirrors the pipeline from s1_rag_pipeline_clean.ipynb exactly,
but adds conversation memory (last 3 Q&A pairs) for context.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import os

from dotenv import load_dotenv
load_dotenv(dotenv_path=".env")

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# ── Build pipeline once at startup ─────────────────────────────────────────────
PDF_PATH = os.path.join(os.path.dirname(__file__), "data", "indian_constitution.pdf")
CHROMA_DIR = os.path.join(os.path.dirname(__file__), "chroma_hybrid_rag")

print("📄 Loading PDF …")
loader = PyPDFLoader(PDF_PATH)
pages = loader.load()
print(f"   Loaded {len(pages)} pages")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    add_start_index=True,
)
chunks = splitter.split_documents(pages)
print(f"   {len(pages)} pages → {len(chunks)} chunks")

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Reuse existing ChromaDB if already populated (avoids re-indexing on every restart)
vector_store = Chroma(
    collection_name="hybrid_rag_constitution",
    embedding_function=embeddings,
    persist_directory=CHROMA_DIR,
)
if vector_store._collection.count() == 0:
    print("🗄  Indexing chunks into ChromaDB …")
    vector_store.add_documents(documents=chunks)
    print(f"   {len(chunks)} chunks indexed")
else:
    print(f"   ChromaDB already has {vector_store._collection.count()} chunks — skipping re-index")

bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 3

dense_retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3},
)

hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, dense_retriever],
    weights=[0.2, 0.8],
)

llm = ChatOpenAI(model="gpt-4.1-nano", temperature=0)

# System prompt — same as the notebook
SYSTEM_PROMPT = (
    "You are an expert on the Indian Constitution. "
    "Answer questions accurately based only on the provided context. "
    "If the answer is not in the context, say so. "
    "You have access to the last few messages for context continuity."
)

print("✅ RAG pipeline ready!\n")

# ── FastAPI app ─────────────────────────────────────────────────────────────────
app = FastAPI(title="Indian Constitution RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Message(BaseModel):
    role: str   # "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    question: str
    history: List[Message] = []  # last ≤3 turns from the frontend


class ChatResponse(BaseModel):
    answer: str
    sources: List[str]


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    # 1. Retrieve relevant chunks using the current question
    docs = hybrid_retriever.invoke(req.question)
    context = "\n\n".join(doc.page_content for doc in docs)
    sources = list({
        f"Page {doc.metadata.get('page', '?') + 1}" for doc in docs
    })

    # 2. Build the last-3-messages history snippet for the prompt
    history_text = ""
    for msg in req.history[-6:]:          # up to 3 Q&A pairs = 6 messages
        role_label = "User" if msg.role == "user" else "Assistant"
        history_text += f"{role_label}: {msg.content}\n"

    # 3. Build a prompt that includes history + context
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human",
         "Previous conversation (for context):\n{history}\n\n"
         "Context from the Constitution:\n{context}\n\n"
         "Current question: {question}"),
    ])

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({
        "history": history_text,
        "context": context,
        "question": req.question,
    })

    return ChatResponse(answer=answer, sources=sources)


@app.get("/health")
async def health():
    return {"status": "ok"}
