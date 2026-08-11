"""Ingest Goa govt scheme PDFs into a local Chroma vector store.

Reads data/sources.json for the list of PDFs + their official URLs,
extracts text, chunks it, embeds with BAAI/bge-small-en-v1.5, and
stores everything in data/chroma/ with citation metadata.

Usage:  python ingest.py
"""

import json
from pathlib import Path

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DATA_DIR = Path(__file__).parent / "data"
CHROMA_DIR = DATA_DIR / "chroma"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE = 1200      # characters (~250-300 tokens)
CHUNK_OVERLAP = 200    # characters of overlap between consecutive chunks


def extract_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(path)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    # plain-text source (e.g. content saved from an official web page)
    return path.read_text(encoding="utf-8")


def chunk_text(text: str) -> list[str]:
    """Simple sliding-window chunking with overlap, split on whitespace boundaries."""
    text = " ".join(text.split())  # normalize whitespace
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        # avoid cutting a word in half: extend to next space
        if end < len(text):
            space = text.find(" ", end)
            if space != -1:
                end = space
        chunks.append(text[start:end].strip())
        start = end - CHUNK_OVERLAP
    return [c for c in chunks if len(c) > 50]  # drop tiny fragments


def main():
    sources = json.loads((DATA_DIR / "sources.json").read_text(encoding="utf-8"))

    print(f"Loading embedding model {EMBED_MODEL} ...")
    model = SentenceTransformer(EMBED_MODEL)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(
        "goa_schemes", metadata={"hnsw:space": "cosine"}
    )

    for field, docs in sources.items():
        for doc in docs:
            pdf_path = DATA_DIR / doc["file"]
            print(f"\n[{field}] {doc['scheme']}")
            print(f"  extracting {pdf_path.name} ...")
            text = extract_text(pdf_path)
            chunks = chunk_text(text)
            if not chunks:
                print("  WARNING: no extractable text (scanned/image PDF?) - skipping. Needs OCR.")
                continue
            print(f"  {len(chunks)} chunks -> embedding ...")

            embeddings = model.encode(chunks, show_progress_bar=False)
            ids = [f"{pdf_path.stem}_{i}" for i in range(len(chunks))]
            metadatas = [
                {
                    "scheme": doc["scheme"],
                    "issuer": doc["issuer"],
                    "url": doc["url"],
                    "field": field,
                    "chunk": i,
                }
                for i in range(len(chunks))
            ]
            collection.upsert(
                ids=ids,
                documents=chunks,
                embeddings=embeddings.tolist(),
                metadatas=metadatas,
            )

    print(f"\nDone. Collection now holds {collection.count()} chunks.")
    print(f"Vector store persisted at {CHROMA_DIR}")


if __name__ == "__main__":
    main()
