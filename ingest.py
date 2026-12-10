"""Build / update the Chroma vector store from the documents in data/sources.json.

Each file is hashed, so re-running only re-embeds documents that are new or
have changed. All new chunks are embedded in one batch at the end, which is
much faster than encoding document by document.

    python ingest.py             # incremental
    python ingest.py --rebuild   # drop the collection and index everything again
"""

import argparse
import hashlib
import json
from pathlib import Path

import chromadb
from pypdf import PdfReader

from ask import CHROMA_DIR, COLLECTION, DATA_DIR, EMBED_MODEL

CHUNK_SIZE = 1200      # chars, roughly 250-300 tokens
CHUNK_OVERLAP = 200
MIN_CHUNK = 50


def extract_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8")  # text saved from an official web page


def chunk_text(text: str) -> list[str]:
    """Sliding window over characters, extended to the next space so words aren't split."""
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        end = start + CHUNK_SIZE
        if end < len(text):
            space = text.find(" ", end)
            if space != -1:
                end = space
        chunks.append(text[start:end].strip())
        start = end - CHUNK_OVERLAP
    return [c for c in chunks if len(c) > MIN_CHUNK]


def file_hash(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def indexed_hash(collection, rel_path: str) -> str | None:
    got = collection.get(where={"file": rel_path}, limit=1, include=["metadatas"])
    return got["metadatas"][0].get("sha") if got["ids"] else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true", help="re-index everything from scratch")
    args = parser.parse_args()

    sources = json.loads((DATA_DIR / "sources.json").read_text(encoding="utf-8"))
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    if args.rebuild:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
    collection = client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    ids, docs, metas = [], [], []
    for field, entries in sources.items():
        for doc in entries:
            path = DATA_DIR / doc["file"]
            sha = file_hash(path)
            if indexed_hash(collection, doc["file"]) == sha:
                print(f"[{field}] {doc['scheme']}: unchanged, skipping")
                continue

            chunks = chunk_text(extract_text(path))
            if not chunks:
                print(f"[{field}] {doc['scheme']}: no text found (scanned PDF?), needs OCR")
                continue
            print(f"[{field}] {doc['scheme']}: {len(chunks)} chunks")

            collection.delete(where={"file": doc["file"]})  # old chunks of a changed file
            for i, chunk in enumerate(chunks):
                ids.append(f"{path.stem}_{i}")
                docs.append(chunk)
                metas.append({
                    "scheme": doc["scheme"],
                    "issuer": doc["issuer"],
                    "url": doc["url"],
                    "field": field,
                    "file": doc["file"],
                    "sha": sha,
                    "chunk": i,
                })

    if docs:
        from sentence_transformers import SentenceTransformer

        print(f"\nEmbedding {len(docs)} chunks with {EMBED_MODEL} ...")
        model = SentenceTransformer(EMBED_MODEL)
        embeddings = model.encode(docs, batch_size=64, show_progress_bar=True)
        collection.upsert(ids=ids, documents=docs, embeddings=embeddings.tolist(), metadatas=metas)

    print(f"\nCollection has {collection.count()} chunks ({CHROMA_DIR})")


if __name__ == "__main__":
    main()
