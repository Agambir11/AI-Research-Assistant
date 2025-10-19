# rag_pipeline.py
import os
import json
import pathlib
from dotenv import load_dotenv
from typing import List
from langchain_community.document_loaders import (
    TextLoader,
    DirectoryLoader,
    PyPDFLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

# ==========================================================
# ENV + SETTINGS
# ==========================================================
load_dotenv()

INDEX_DIR = "index"
FAISS_PATH = os.path.join(INDEX_DIR, "faiss")
CHROMA_PATH = os.path.join(INDEX_DIR, "chroma")
META_PATH = os.path.join(INDEX_DIR, "metadata.json")

# ==========================================================
# TRY IMPORT FAISS → fallback to Chroma
# ==========================================================
from langchain_community.vectorstores import Chroma
VECTOR_BACKEND = "Chroma"


print(f"🔧 Using vector backend: {VECTOR_BACKEND}")

# ==========================================================
# LOAD & SPLIT DOCUMENTS
# ==========================================================
def load_docs(data_dir: str = "data") -> List[Document]:
    docs = []
    # Load .txt and .md
    docs += DirectoryLoader(data_dir, glob="**/*.txt", loader_cls=TextLoader, show_progress=True).load()
    docs += DirectoryLoader(data_dir, glob="**/*.md", loader_cls=TextLoader, show_progress=True).load()
    # Load PDFs
    for p in pathlib.Path(data_dir).rglob("*.pdf"):
        docs += PyPDFLoader(str(p)).load()
    print(f"📄 Loaded {len(docs)} raw documents.")
    return docs


def chunk_docs(docs: List[Document], chunk_size: int = 1200, chunk_overlap: int = 150) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"🧩 Split into {len(chunks)} chunks.")
    return chunks


# ==========================================================
# BUILD / LOAD VECTOR STORE
# ==========================================================
def build_index(chunks: List[Document]):
    os.makedirs(INDEX_DIR, exist_ok=True)
    embeddings = OpenAIEmbeddings(model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-large"))

    if VECTOR_BACKEND == "FAISS":
        vs = FAISS.from_documents(chunks, embeddings)
        vs.save_local(FAISS_PATH)
    else:
        vs = Chroma.from_documents(chunks, embeddings, persist_directory=CHROMA_PATH)

    with open(META_PATH, "w") as f:
        json.dump([c.metadata for c in chunks[:1000]], f)

    print(f"✅ Index built using {VECTOR_BACKEND}.")
    return vs


def load_index():
    embeddings = OpenAIEmbeddings(model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-large"))
    if VECTOR_BACKEND == "FAISS":
        vs = FAISS.load_local(FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    else:
        vs = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
    print(f"📚 Loaded {VECTOR_BACKEND} index.")
    return vs


# ==========================================================
# RETRIEVAL + GENERATION PIPELINE
# ==========================================================
SYSTEM_PROMPT = """You are a precise research assistant.
Use only the retrieved context to answer the user query.
If unsure, say you don't know.
Cite sources with their filenames in [brackets].
"""

def answer_query(query: str, k: int = 6):
    vs = load_index()
    docs = vs.similarity_search(query, k=k)

    context = "\n\n".join(
        [f"[{i+1}] ({d.metadata.get('source','?')})\n{d.page_content}" for i, d in enumerate(docs)]
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "Question:\n{q}\n\nContext:\n{ctx}\n\nAnswer concisely with citations like [1], [2]."),
        ]
    ).format(q=query, ctx=context)

    llm = ChatOpenAI(model=os.getenv("CHAT_MODEL", "gpt-4o-mini"), temperature=0)
    response = llm.invoke(prompt)
    return response.content, docs


# ==========================================================
# MAIN ENTRYPOINT (for building index manually)
# ==========================================================
if __name__ == "__main__":
    data_dir = "data"
    if not os.path.exists(data_dir):
        print("⚠️ No 'data/' folder found. Please create it and add your documents.")
        exit(1)

    docs = load_docs(data_dir)
    chunks = chunk_docs(docs)
    build_index(chunks)
    print("🚀 Indexing complete!")
