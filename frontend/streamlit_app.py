"""Streamlit chat UI for the DocQA RAG API."""
import json
import os
import uuid

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="DocQA - Chat with your documents", page_icon="📄", layout="wide")

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex
if "messages" not in st.session_state:
    st.session_state.messages = []


def location_label(filename: str, page: int) -> str:
    return f"p. {page}" if filename.lower().endswith(".pdf") else f"section {page}"


def fetch_documents() -> list[dict]:
    response = requests.get(f"{API_URL}/documents", timeout=10)
    response.raise_for_status()
    return response.json()


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for i, src in enumerate(sources, start=1):
            st.markdown(
                f"**[{i}] {src['filename']}** · {location_label(src['filename'], src['page'])} "
                f"· relevance {src['score']:.2f}"
            )
            snippet = src["text"].strip().replace("\n", " ")
            st.caption(snippet[:450] + ("..." if len(snippet) > 450 else ""))


def stream_answer(question: str, doc_ids: list[str], holder: dict):
    """Generator that yields answer tokens and stores the sources in `holder`."""
    payload = {
        "question": question,
        "session_id": st.session_state.session_id,
        "doc_ids": doc_ids or None,
    }
    try:
        with requests.post(f"{API_URL}/ask", json=payload, stream=True, timeout=300) as response:
            response.raise_for_status()
            response.encoding = "utf-8"
            for line in response.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data: "):
                    continue
                event = json.loads(line[len("data: "):])
                if event["type"] == "sources":
                    holder["sources"] = event["data"]
                elif event["type"] == "token":
                    yield event["data"]
                elif event["type"] == "error":
                    yield f"\n\n⚠️ {event['data']}"
    except requests.RequestException as exc:
        yield f"⚠️ Could not reach the API: {exc}"


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("📁 Documents")
    uploaded = st.file_uploader("Upload a PDF, DOCX, TXT or MD file", type=["pdf", "docx", "txt", "md"])
    if uploaded is not None and st.button("Process document", type="primary"):
        with st.spinner("Parsing, chunking and embedding... (the first run downloads models)"):
            try:
                response = requests.post(
                    f"{API_URL}/upload",
                    files={"file": (uploaded.name, uploaded.getvalue())},
                    timeout=900,
                )
                if response.ok:
                    info = response.json()
                    st.success(f"Added {info['filename']} ({info['num_chunks']} chunks)")
                else:
                    st.error(response.json().get("detail", response.text))
            except requests.RequestException as exc:
                st.error(f"Could not reach the API: {exc}")

    try:
        documents = fetch_documents()
    except requests.RequestException:
        st.error(f"API not reachable at {API_URL}. Start it with:\n\n`uvicorn app.main:app --port 8000`")
        st.stop()

    names = {d["id"]: d["filename"] for d in documents}
    selected = st.multiselect(
        "Search in (leave empty = all documents)",
        options=list(names),
        format_func=lambda doc_id: names[doc_id],
    )

    for doc in documents:
        col_name, col_btn = st.columns([4, 1])
        col_name.caption(f"{doc['filename']}  \n{doc['num_chunks']} chunks")
        if col_btn.button("🗑", key=f"del_{doc['id']}", help="Delete this document"):
            requests.delete(f"{API_URL}/documents/{doc['id']}", timeout=30)
            st.rerun()

    st.divider()
    if st.button("Clear conversation"):
        requests.delete(f"{API_URL}/history/{st.session_state.session_id}", timeout=10)
        st.session_state.messages = []
        st.rerun()

# ----------------------------------------------------------------------------- main
st.title("📄 Chat with your documents")
st.caption("Hybrid retrieval (vector + BM25) · cross-encoder reranking · cited answers")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_sources(message.get("sources", []))

if question := st.chat_input("Ask a question about your documents..."):
    if not documents:
        st.warning("Upload a document first (sidebar).")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            holder = {"sources": []}
            answer = st.write_stream(stream_answer(question, selected, holder))
            render_sources(holder["sources"])
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": holder["sources"]}
        )
