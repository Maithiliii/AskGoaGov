# AskGoaGov

A RAG chatbot that answers questions about Goa government schemes in plain language.
Answers are grounded only in official government PDFs, and every answer shows which
documents and passages it used, so nothing about eligibility, amounts or dates is made up.

## Why

Scheme information for Goa is spread across lots of long PDFs on different government
sites. General-purpose chatbots will confidently invent eligibility rules and benefit
amounts, which is a real problem when someone is deciding whether to apply. AskGoaGov
only answers from documents it has indexed and links back to them.

## How it works

```
PDFs / text  ->  ingest.py  ->  chunk  ->  embed (bge-small)  ->  ChromaDB
                                                                     |
user question  ->  (rewrite if follow-up)  ->  embed  ->  top-5 search
                                                                     |
                                     grounded prompt + recent chat history
                                                                     |
                                          LLM (Groq / Ollama)  ->  answer + sources
```

- The model only sees retrieved context and is told to say when it doesn't know.
- Source links come from the chunk metadata, not from the LLM, so they can't be hallucinated.
- Follow-ups like "and the fees?" get rewritten into a standalone question before retrieval.
  This costs an extra LLM call, so it only happens when the question actually looks like a
  follow-up (short, or uses words like "it" / "that").

### Design notes

- **Chunking:** 1200-char sliding window with 200 overlap, cut on word boundaries. Scheme
  PDFs are mostly short sections (eligibility, benefits, documents needed), and this size
  usually keeps one section together.
- **Embeddings:** `BAAI/bge-small-en-v1.5`, 384-dim, fast on CPU, which matters for the free
  cloud host. The bge query instruction is added to queries only.
- **Speed:** models and the Chroma client load once per process, query embeddings are
  cached, the condense call is skipped for standalone questions, history sent to the model
  is trimmed, and answers are streamed.
- **Ingest:** files are hashed, so re-running only re-embeds changed documents, and all new
  chunks are embedded in one batch.

## Coverage

8 fields: Employment & Youth, Social Welfare, Citizen Services, Agriculture, Health,
Education, Fisheries, Tribal Welfare. About 22 documents, 543 chunks.

## Stack

| | |
|---|---|
| Embeddings | `BAAI/bge-small-en-v1.5` |
| Vector store | ChromaDB (persistent, cosine) |
| Generation | any OpenAI-compatible API: Groq, Ollama, or a LiteLLM proxy |
| UI | Streamlit |
| PDF parsing | pypdf |

## Run locally

Needs [Ollama](https://ollama.com/) for local generation.

```bash
python -m venv .venv
.venv\Scripts\activate            # source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt

ollama pull qwen2.5:3b

python ingest.py                  # optional, the vector store is committed
streamlit run app.py              # http://localhost:8501
```

There's also a CLI: `python ask.py "your question"`.

To use another provider, set `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY`
(see `.streamlit/secrets.toml.example`).

## Deploy (Streamlit Community Cloud)

There's no GPU or Ollama on the free host, so generation goes through Groq's free API.

1. Create an app from this repo on [share.streamlit.io](https://share.streamlit.io) with `app.py` as the entry point.
2. Under **Settings -> Secrets**, paste `.streamlit/secrets.toml.example` with a real key
   from [console.groq.com/keys](https://console.groq.com/keys).

The Chroma store is committed, so the app doesn't need to re-index on startup.

## Layout

```
ingest.py            builds the vector store from data/sources.json
ask.py               retrieval + generation (shared logic + CLI)
app.py               Streamlit UI
data/sources.json    every document -> scheme name, issuer, official URL
data/raw_pdfs/       source PDFs by field
data/chroma/         persisted vector store
```

## Todo

- OCR for scanned PDFs (the MPGSS advertisement is currently skipped)
- Konkani / Marathi questions via a multilingual embedding model
- A small eval set of real questions to compare chunk sizes, top-k and models

---

All scheme documents are published by the Government of Goa. This is an independent
project, not an official government service.
