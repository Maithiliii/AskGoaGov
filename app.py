"""Streamlit chat UI for AskGoaGov.

    streamlit run app.py
"""

import os

import streamlit as st

# On Streamlit Cloud the LLM settings live in st.secrets. ask.py reads env vars
# at import time, so copy them over first. Locally there's usually no secrets
# file and the Ollama defaults are used.
for key in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"):
    try:
        if key in st.secrets:
            os.environ[key] = str(st.secrets[key])
    except Exception:
        pass

import ask  # noqa: E402

CSS = """<style>
#MainMenu, footer, header, .stAppDeployButton {visibility: hidden;}
.stMarkdown, .stMarkdown p, .stMarkdown blockquote {overflow-wrap: break-word; word-break: break-word;}
@media (max-width: 640px) {
    .block-container {padding: 2.5rem 1rem 5rem 1rem !important;}
    h1 {font-size: 1.6rem !important;}
    h4 {font-size: 1.05rem !important;}
    .stChatMessage {padding: 0.5rem !important;}
    .stChatInput textarea {font-size: 16px !important;}  /* avoids iOS zoom on focus */
    .stExpander p, .stExpander blockquote {font-size: 0.9rem !important;}
}
</style>"""

st.set_page_config(page_title="AskGoaGov")
st.markdown(CSS, unsafe_allow_html=True)
st.title("AskGoaGov")
st.caption(
    "Ask about Goa government schemes in plain language. "
    "Answers come from official government documents, with sources."
)


@st.cache_resource(show_spinner=False)
def warm_up():
    # loads the embedder, opens chroma and creates the client once per server process
    ask.get_embedder()
    ask.get_collection()
    ask.get_llm()


with st.spinner("Starting up..."):
    warm_up()


def show_sources(hits: list[dict]):
    with st.expander("Which government documents is this answer based on?"):
        st.markdown(
            "This answer only uses the official documents below. "
            "Open the PDF to check the details yourself."
        )
        by_doc: dict[str, dict] = {}
        for h in hits:
            by_doc.setdefault(h["scheme"], {"url": h["url"], "texts": []})["texts"].append(h["text"])
        for scheme, info in by_doc.items():
            st.markdown(f"#### {scheme}\n[Open the official PDF]({info['url']})")
            st.markdown("*What we read from this document:*")
            st.markdown("\n\n".join(f"> {t[:350]}..." for t in info["texts"]))


if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if question := st.chat_input("Ask your question here..."):
    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching scheme documents..."):
            search_query = ask.condense_question(question, history)
            hits = ask.retrieve(search_query)
            stream = ask.generate(ask.build_messages(question, hits, history), stream=True)
        answer = st.write_stream(
            chunk.choices[0].delta.content or "" for chunk in stream if chunk.choices
        )
        show_sources(hits)

    st.session_state.messages.append({"role": "assistant", "content": answer})
