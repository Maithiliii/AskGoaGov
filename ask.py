"""Retrieval + grounded answer generation for AskGoaGov.

Works with any OpenAI-compatible endpoint (Ollama locally, Groq when deployed,
or a LiteLLM proxy). Set LLM_BASE_URL / LLM_MODEL / LLM_API_KEY to switch.

    python ask.py "which schemes can a 24 year old unemployed graduate apply for?"
    python ask.py        # interactive
"""

import os
import re
import sys
from functools import lru_cache
from pathlib import Path

import chromadb
from openai import OpenAI

DATA_DIR = Path(__file__).parent / "data"
CHROMA_DIR = DATA_DIR / "chroma"
COLLECTION = "goa_schemes"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# bge wants this instruction on queries only, not on the indexed passages
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
TOP_K = 5

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen2.5:3b")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "ollama")
MAX_ANSWER_TOKENS = 700

HISTORY_TURNS = 4          # past messages sent along with a new question
HISTORY_CHARS = 1200       # per message, old answers don't need to be resent in full

SYSTEM_PROMPT = """You are AskGoaGov, an assistant for Goa government schemes.
Answer the citizen's question using ONLY the context chunks provided.
- If the context doesn't contain the answer, say so and suggest which department \
to contact. Never make up rules, amounts or dates.
- When stating a fact, name the scheme it comes from (use the scheme name from \
that context block's header).
- Keep it short and practical: eligibility, then benefit, then how to apply.
- Don't add a "Sources" section, sources are shown separately."""

CONDENSE_PROMPT = (
    "Rewrite the user's latest question as one short standalone question that "
    "can be used to search documents. Resolve words like 'it' or 'that scheme' "
    "using the conversation. If it is already standalone, return it unchanged. "
    "Return only the question."
)

# words that usually mean the question depends on earlier turns
_FOLLOW_UP = re.compile(
    r"\b(it|its|this|that|these|those|they|them|their|there|he|she|his|her|"
    r"above|same|previous|former|latter|else|more)\b|^(and|also|but|what about|how about)\b",
    re.IGNORECASE,
)


@lru_cache(maxsize=1)
def get_embedder():
    # imported here so the CLI/UI can start (and fail fast on config) before torch loads
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBED_MODEL)
    model.encode(QUERY_PREFIX + "warmup")  # first call is slow, do it upfront
    return model


@lru_cache(maxsize=1)
def get_collection():
    return chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(COLLECTION)


@lru_cache(maxsize=1)
def get_llm():
    return OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)


@lru_cache(maxsize=512)
def embed_query(question: str) -> tuple[float, ...]:
    vec = get_embedder().encode(QUERY_PREFIX + question.strip().lower())
    return tuple(vec.tolist())


def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    res = get_collection().query(
        query_embeddings=[list(embed_query(question))],
        n_results=k,
        include=["documents", "metadatas"],
    )
    return [{"text": doc, **meta} for doc, meta in zip(res["documents"][0], res["metadatas"][0])]


def build_prompt(question: str, hits: list[dict]) -> str:
    blocks = [
        f"--- Context {i} | Scheme: {h['scheme']} | Source: {h['url']} ---\n{h['text']}"
        for i, h in enumerate(hits, 1)
    ]
    return "Context documents:\n\n" + "\n\n".join(blocks) + f"\n\nCitizen's question: {question}"


def needs_condensing(question: str, history: list[dict]) -> bool:
    """Only spend an LLM call on rewriting when the question looks like a follow-up."""
    if not history:
        return False
    return len(question.split()) < 5 or bool(_FOLLOW_UP.search(question))


def condense_question(question: str, history: list[dict]) -> str:
    if not needs_condensing(question, history):
        return question
    convo = "\n".join(f"{m['role']}: {m['content'][:400]}" for m in history[-HISTORY_TURNS:])
    resp = get_llm().chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": CONDENSE_PROMPT},
            {"role": "user", "content": f"Conversation:\n{convo}\n\nLatest question: {question}"},
        ],
        temperature=0.0,
        max_tokens=60,
    )
    return resp.choices[0].message.content.strip() or question


def build_messages(question: str, hits: list[dict], history: list[dict] | None = None) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for m in (history or [])[-HISTORY_TURNS:]:
        messages.append({"role": m["role"], "content": m["content"][:HISTORY_CHARS]})
    messages.append({"role": "user", "content": build_prompt(question, hits)})
    return messages


def generate(messages: list[dict], stream: bool = False):
    return get_llm().chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=0.2,
        max_tokens=MAX_ANSWER_TOKENS,
        stream=stream,
    )


def unique_sources(hits: list[dict]) -> dict[str, str]:
    """scheme -> url, in retrieval order. Built from metadata so the LLM can't invent citations."""
    out = {}
    for h in hits:
        out.setdefault(h["scheme"], h["url"])
    return out


def answer(question: str) -> str:
    hits = retrieve(question)
    text = generate(build_messages(question, hits)).choices[0].message.content
    sources = "\n".join(f"- {s}: {u}" for s, u in unique_sources(hits).items())
    return f"{text}\n\nSources:\n{sources}"


def main():
    print(f"Loading {EMBED_MODEL} ...")
    get_embedder()
    get_collection()
    print(f"Using {LLM_MODEL} @ {LLM_BASE_URL}\n")

    if len(sys.argv) > 1:
        print(answer(" ".join(sys.argv[1:])))
        return

    print("AskGoaGov - ask about Goa government schemes (Ctrl+C to quit)")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break
        if question:
            print("\n" + answer(question))


if __name__ == "__main__":
    main()
