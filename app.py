"""AskGoaGov - Streamlit chat UI over the RAG pipeline in ask.py.

Usage:  streamlit run app.py    then open http://localhost:8501
"""

import os

import streamlit as st

# When deployed (e.g. Streamlit Cloud), the LLM provider is configured via
# st.secrets. Bridge those into env vars BEFORE importing ask.py, which reads
# them at import time. Locally there's no secrets file, so we fall back to the
# Ollama defaults baked into ask.py.
for _key in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"):
    try:
        if _key in st.secrets:
            os.environ[_key] = str(st.secrets[_key])
    except Exception:
        pass  # no secrets.toml present locally -> use env vars / defaults

import chromadb
from openai import OpenAI
from sentence_transformers import SentenceTransformer

from ask import (
    CHROMA_DIR,
    EMBED_MODEL,
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    SYSTEM_PROMPT,
    build_prompt,
    retrieve,
)

st.set_page_config(page_title="AskGoaGov")
# hide Streamlit's own chrome (menu, deploy button, footer) + mobile responsiveness
st.markdown(
    """<style>
    #MainMenu, footer, header, .stAppDeployButton {visibility: hidden;}

    /* keep long words/URLs from overflowing on narrow screens */
    .stMarkdown, .stMarkdown p, .stMarkdown blockquote {
        overflow-wrap: break-word;
        word-break: break-word;
    }

    /* mobile: tighten padding, scale down headings, comfortable tap targets */
    @media (max-width: 640px) {
        .block-container {
            padding: 2.5rem 1rem 5rem 1rem !important;
        }
        h1 { font-size: 1.6rem !important; }
        h4 { font-size: 1.05rem !important; }
        .stChatMessage { padding: 0.5rem !important; }
        .stChatInput textarea { font-size: 16px !important; } /* stops iOS auto-zoom */
        .stExpander p, .stExpander blockquote { font-size: 0.9rem !important; }
    }
    </style>""",
    unsafe_allow_html=True,
)
st.title("AskGoaGov")
st.caption(
    "Ask about Goa government schemes in plain language. "
    "Answers are grounded in official government documents, with sources cited."
)


@st.cache_resource(show_spinner=False)
def load_pipeline():
    embedder = SentenceTransformer(EMBED_MODEL)
    collection = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(
        "goa_schemes"
    )
    llm = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
    return embedder, collection, llm


with st.spinner("Starting up, one moment..."):
    embedder, collection, llm = load_pipeline()


def condense_question(question: str, history: list[dict]) -> str:
    """Rewrite a follow-up question as a standalone one using the chat history,
    so retrieval works even when the user says 'it' / 'that scheme' / 'and the fees?'."""
    if not history:
        return question
    hist_text = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in history[-6:])
    resp = llm.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Rewrite the user's latest question as ONE short standalone "
                    "question that contains all context needed to search documents. "
                    "Resolve pronouns like 'it'/'that scheme' using the conversation. "
                    "If the question is already standalone, return it unchanged. "
                    "Return ONLY the rewritten question, nothing else."
                ),
            },
            {
                "role": "user",
                "content": f"Conversation so far:\n{hist_text}\n\nLatest question: {question}",
            },
        ],
        temperature=0.0,
    )
    return resp.choices[0].message.content.strip()


if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if question := st.chat_input("Ask your question here..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching scheme documents..."):
            # everything before the question just added = this session's history
            history = st.session_state.messages[:-1]
            search_query = condense_question(question, history)
            hits = retrieve(search_query, embedder, collection)
            # give the model the conversation so far, then the new grounded question
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            for m in history[-6:]:
                messages.append({"role": m["role"], "content": m["content"]})
            messages.append({"role": "user", "content": build_prompt(question, hits)})
            stream = llm.chat.completions.create(
                model=LLM_MODEL,
                messages=messages,
                temperature=0.2,
                stream=True,
            )
        answer_text = st.write_stream(
            chunk.choices[0].delta.content or "" for chunk in stream
        )
        with st.expander("Which government documents is this answer based on?"):
            st.markdown(
                "This answer was prepared using only the official documents below. "
                "You can open each PDF to verify the information yourself."
            )
            # group the retrieved passages by document so each PDF appears once
            by_doc = {}
            for h in hits:
                by_doc.setdefault(h["scheme"], {"url": h["url"], "texts": []})
                by_doc[h["scheme"]]["texts"].append(h["text"])
            for scheme, info in by_doc.items():
                st.markdown(f"#### {scheme}")
                st.markdown(f"[Open the official PDF]({info['url']})")
                st.markdown("*What we read from this document:*")
                for t in info["texts"]:
                    st.markdown(f"> {t[:350]}...")

    st.session_state.messages.append({"role": "assistant", "content": answer_text})
