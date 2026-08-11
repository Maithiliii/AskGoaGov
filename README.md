# AskGoaGov 🪔

A **Retrieval-Augmented Generation (RAG) chatbot** that answers citizens' questions about
Goa government schemes in plain language — grounded **only** in official government PDFs,
with every answer showing the exact documents and passages it was based on. No hallucinated
rules, amounts, or dates.

---

## Why

Goa's scheme information is scattered across dozens of dense PDFs on many government
subdomains. Generic chatbots happily *invent* eligibility criteria and benefit amounts —
dangerous when someone is deciding whether they qualify. AskGoaGov only answers from
documents it has actually ingested, and shows its sources so anyone can verify.

## How it works

```
PDFs / text  ──►  ingest.py  ──►  chunk  ──►  embed (bge-small)  ──►  ChromaDB
                                                                        │
  user question ──►  embed query ──►  semantic search (top-5) ──────────┘
                                                    │
                                          grounded prompt + chat history
                                                    │
                                          LLM (Groq / Ollama) ──►  cited answer
```

- **Answers are grounded** only in retrieved context.
- **Citations are built from retrieval metadata**, never written by the LLM — so they can't be faked.
- **Session memory:** follow-up questions ("and the fees?") are rewritten into standalone
  questions before retrieval, so context is preserved within a session.

## Fields covered (8)

Employment & Youth · Social Welfare · Citizen Services · Agriculture · Health ·
Education · Fisheries · Tribal Welfare — ~22 official documents, 500+ indexed chunks.

## Tech stack

| Layer | Choice |
|---|---|
| Embeddings | `BAAI/bge-small-en-v1.5` (384-dim, runs on CPU) |
| Vector store | ChromaDB (persistent, cosine) |
| Generation | Any OpenAI-compatible endpoint — **Groq** (hosted, free tier) or **Ollama** (local) |
| UI | Streamlit chat |
| PDF parsing | pypdf |

The generation provider is swappable via env vars / secrets — the same code runs on a local
Ollama model or a hosted Groq model with no code changes.

---

## Run locally

Requires [Ollama](https://ollama.com/) for local generation.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt

ollama pull qwen2.5:3b            # local generation model

python ingest.py                 # build the vector store (already committed, optional)
streamlit run app.py             # open http://localhost:8501
```

Local generation defaults to Ollama `qwen2.5:3b`. To use a different provider locally, set
`LLM_BASE_URL`, `LLM_MODEL`, and `LLM_API_KEY` env vars (see `.streamlit/secrets.toml.example`).

## Deploy (Streamlit Community Cloud)

The cloud host has no GPU/Ollama, so it uses **Groq's** free hosted API for generation.

1. Push this repo to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), create an app from this repo,
   main file `app.py`.
3. In **App → Settings → Secrets**, paste the contents of
   `.streamlit/secrets.toml.example` with a real Groq key from
   [console.groq.com/keys](https://console.groq.com/keys).

The committed ChromaDB store means the app answers immediately without re-indexing on boot.

## Project layout

```
ingest.py            build the vector store from data/sources.json
ask.py               retrieval + grounded generation (CLI + shared logic)
app.py               Streamlit chat UI
data/sources.json    manifest: every document -> scheme name, issuer, official URL
data/raw_pdfs/       source government PDFs, by field
data/chroma/         persisted vector store
```

---

*Built as a portfolio project for the Goa Chief Minister's Fellowship Programme.
All scheme documents are publicly published by the Government of Goa; this tool is an
independent aid and not an official government service.*
