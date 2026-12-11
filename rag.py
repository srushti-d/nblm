"""rag.py - read files, chunk, embed (Ollama), store and search (ChromaDB).
Everything runs locally. One Chroma collection per notebook.
"""
from pathlib import Path

import chromadb
import ollama
from chromadb.config import Settings

import config
import db

_clients = {}  # notebook_id -> Chroma client (reused)


# ---------- reading files ----------
def read_file(path):
    """Return a list of (page_number_or_None, text)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return [(i + 1, p.extract_text() or "")
                for i, p in enumerate(reader.pages)]
    if ext == ".docx":
        from docx import Document
        doc = Document(str(path))
        return [(None, "\n".join(p.text for p in doc.paragraphs))]
    if ext in (".txt", ".md"):
        return [(None, path.read_text(encoding="utf-8", errors="ignore"))]
    raise ValueError(f"Unsupported file type: {ext}")


# ---------- chunking ----------
def chunk_text(text, size=None, overlap=None):
    """Split text into overlapping chunks, breaking at whitespace."""
    size = size or config.CHUNK_SIZE
    overlap = overlap or config.CHUNK_OVERLAP
    text = " ".join(text.split())  # collapse whitespace
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start + size // 2, end)
            if cut != -1:
                end = cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


# ---------- embeddings ----------
def embed(texts, kind="document"):
    """Embed texts with Ollama. kind: 'document' or 'query'."""
    prefix = "search_document: " if kind == "document" else "search_query: "
    out = []
    for i in range(0, len(texts), config.EMBED_BATCH):
        batch = [prefix + t for t in texts[i:i + config.EMBED_BATCH]]
        resp = ollama.embed(model=config.EMBED_MODEL, input=batch)
        out.extend(resp["embeddings"])
    return out


# ---------- chroma ----------
def _collection(notebook_id):
    if notebook_id not in _clients:
        _clients[notebook_id] = chromadb.PersistentClient(
            path=str(db.chroma_dir(notebook_id)),
            settings=Settings(anonymized_telemetry=False),
        )
    return _clients[notebook_id].get_or_create_collection(
        "chunks", metadata={"hnsw:space": "cosine"})


def close_notebook(notebook_id):
    """Release the notebook's Chroma files. Call BEFORE db.delete_notebook(),
    otherwise Windows may refuse to delete the folder."""
    _clients.pop(notebook_id, None)
    try:
        from chromadb.api.shared_system_client import SharedSystemClient
        SharedSystemClient.clear_system_cache()
    except Exception:
        pass


# ---------- add / remove sources ----------
def index_source(notebook_id, source_id, path, filename):
    """Read, chunk, embed and store one source. Returns the chunk count."""
    docs, metas, ids = [], [], []
    n = 0
    for page, text in read_file(path):
        for piece in chunk_text(text):
            docs.append(piece)
            metas.append({"source_id": source_id, "filename": filename,
                          "page": page if page is not None else 0,
                          "idx": n})
            ids.append(f"{source_id}_{n}")
            n += 1
    if not docs:
        raise ValueError(
            "No readable text found (scanned PDFs need OCR, which is not "
            "included).")
    _collection(notebook_id).add(
        ids=ids, documents=docs, metadatas=metas, embeddings=embed(docs))
    db.set_chunk_count(source_id, n)
    return n


def remove_source(notebook_id, source_id):
    """Delete the source's chunks from Chroma, then its file and DB row."""
    _collection(notebook_id).delete(where={"source_id": source_id})
    db.delete_source(notebook_id, source_id)


# ---------- searching ----------
def search(notebook_id, query, k=None, source_id=None):
    """Return the best chunks for a question (this notebook only)."""
    col = _collection(notebook_id)
    if col.count() == 0:
        return []
    res = col.query(
        query_embeddings=embed([query], kind="query"),
        n_results=min(k or config.TOP_K, col.count()),
        where={"source_id": source_id} if source_id else None,
    )
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0],
                               res["distances"][0]):
        hits.append({"text": doc, "filename": meta["filename"],
                     "page": meta["page"], "distance": dist})
    return hits


def get_all_text(notebook_id, source_id=None, max_chars=12000):
    """Chunks in reading order, joined (for summaries, FAQs, slides)."""
    col = _collection(notebook_id)
    res = col.get(where={"source_id": source_id} if source_id else None,
                  include=["documents", "metadatas"])
    items = sorted(zip(res["documents"], res["metadatas"]),
                   key=lambda x: (x[1]["source_id"], x[1]["idx"]))
    text = "\n\n".join(d for d, _ in items)
    return text[:max_chars]
