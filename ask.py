"""Ask a question about Goa govt schemes — retrieval + grounded generation.

Generation uses any OpenAI-compatible endpoint, so the same code works with:
  - Ollama (default):  base_url=http://localhost:11434/v1, model=qwen2.5:3b
  - Groq free tier:    base_url=https://api.groq.com/openai/v1, model=llama-3.3-70b-versatile
  - Anthropic (via LiteLLM/proxy) or anything else OpenAI-compatible

Configure with env vars: LLM_BASE_URL, LLM_MODEL, LLM_API_KEY

Usage:  python ask.py "I'm 24, unemployed, graduated last year - which schemes can I apply for?"
        python ask.py            (interactive loop)
"""

import os
import sys
from pathlib import Path

import chromadb
from openai import OpenAI
from sentence_transformers import SentenceTransformer

DATA_DIR = Path(__file__).parent / "data"
CHROMA_DIR = DATA_DIR / "chroma"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# bge models retrieve better when the *query* (not the documents) gets this prefix
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
TOP_K = 5

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen2.5:3b")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "ollama")  # Ollama ignores the key

SYSTEM_PROMPT = """You are AskGoaGov, a helpful assistant for Goa government schemes.
Answer the citizen's question using ONLY the provided context chunks.
Rules:
- If the context does not contain the answer, say you don't have that information \
and suggest which department they might contact. Never invent rules, amounts, or dates.
- When you state a fact, mention which scheme it comes from by using the exact \
scheme name shown in that context block's header.
- Be concise and practical: eligibility first, then benefit, then how to apply.
- Do NOT write your own "Sources" list at the end - sources are shown to the \
user separately."""


def retrieve(question: str, model: SentenceTransformer, collection) -> list[dict]:
    query_emb = model.encode([QUERY_PREFIX + question])
    res = collection.query(query_embeddings=query_emb.tolist(), n_results=TOP_K)
    hits = []
    for doc, meta in zip(res["documents"][0], res["metadatas"][0]):
        hits.append({"text": doc, **meta})
    return hits


def build_prompt(question: str, hits: list[dict]) -> str:
    context_blocks = []
    for i, h in enumerate(hits, 1):
        context_blocks.append(
            f"--- Context {i} | Scheme: {h['scheme']} | Source: {h['url']} ---\n{h['text']}"
        )
    return (
        "Context documents:\n\n"
        + "\n\n".join(context_blocks)
        + f"\n\nCitizen's question: {question}"
    )


def answer(question: str, embedder, collection, llm) -> str:
    hits = retrieve(question, embedder, collection)
    resp = llm.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(question, hits)},
        ],
        temperature=0.2,
    )
    # build the sources list from retrieval metadata - guaranteed accurate,
    # never trusted to the LLM
    seen = {}
    for h in hits:
        seen.setdefault(h["scheme"], h["url"])
    sources = "\n".join(f"- {s} — {u}" for s, u in seen.items())
    return resp.choices[0].message.content + "\n\nSources:\n" + sources


def main():
    print(f"Loading embedding model {EMBED_MODEL} ...")
    embedder = SentenceTransformer(EMBED_MODEL)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection("goa_schemes")
    llm = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
    print(f"Generation: {LLM_MODEL} @ {LLM_BASE_URL}\n")

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        print(answer(question, embedder, collection, llm))
        return

    print("AskGoaGov - ask about Goa government schemes (Ctrl+C to exit)")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break
        if not question:
            continue
        print("\n" + answer(question, embedder, collection, llm))


if __name__ == "__main__":
    main()
