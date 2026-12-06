"""Streamlit chat UI for the DocQA RAG API."""
import json
import os
import uuid

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="DocQA — Chat with your documents",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------- theme
st.markdown(
    """
    <style>
    :root {
        --docqa-bg: #f7f4ec;
        --docqa-panel: #fffdf8;
        --docqa-sidebar: #f0eee4;
        --docqa-teal: #147d70;
        --docqa-teal-dark: #0e6258;
        --docqa-teal-soft: #e2f0e9;
        --docqa-ink: #1f302d;
        --docqa-muted: #687873;
        --docqa-border: #dedfd3;
    }

    html, body, [data-testid="stAppViewContainer"], .stApp {
        background: var(--docqa-bg);
        color: var(--docqa-ink);
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }

    [data-testid="stHeader"] {
        background: rgba(247, 244, 236, 0.92);
    }

    [data-testid="stSidebar"] {
        background: var(--docqa-sidebar);
        border-right: 1px solid var(--docqa-border);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.35rem;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: var(--docqa-ink);
        letter-spacing: -0.03em;
    }

    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] small {
        font-size: 1.90rem !important;
        color: var(--docqa-muted);
    }

    .main .block-container {
        max-width: 1500px;
        padding-top: 2rem;
        padding-bottom: 6.5rem;
    }

    h1 {
        color: var(--docqa-ink);
        font-size: 2.15rem !important;
        font-weight: 750 !important;
        letter-spacing: -0.045em !important;
        line-height: 1.15 !important;
    }

    h2, h3 {
        color: var(--docqa-ink);
        letter-spacing: -0.025em;
    }

    p, li, [data-testid="stMarkdownContainer"] {
        font-size: 2rem;
        line-height: 1.92;
    }

    [data-testid="stCaptionContainer"] {
        color: var(--docqa-muted);
        font-size: 0.9rem;
    }

    [data-testid="stChatMessage"] {
        background: var(--docqa-panel);
        border: 1px solid var(--docqa-border);
        border-radius: 18px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 1rem;
        box-shadow: 0 3px 14px rgba(39, 58, 50, 0.035);
    }

    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background: var(--docqa-teal-soft);
        border-color: #d1e5da;
    }

    [data-testid="stChatInput"] {
        background: var(--docqa-panel);
        border: 1px solid #cbd8cf;
        border-radius: 16px;
        box-shadow: 0 8px 24px rgba(35, 65, 55, 0.08);
    }

    [data-testid="stChatInput"] textarea {
        font-size: 2rem !important;
        line-height: 1.7 !important;
        
    }

    [data-testid="stExpander"] {
        background: #f3f5ed;
        border: 1px solid var(--docqa-border);
        border-radius: 14px;
        overflow: hidden;
    }

    [data-testid="stExpander"] summary {
        color: var(--docqa-teal-dark);
        font-size: 1.85rem !important;
        font-weight: 700 !important;
    }

    [data-testid="stExpander"] [data-testid="stMarkdownContainer"] {
        font-size: 1.40rem;
    }

    /* Increase source document text size */
    [data-testid="stExpander"] [data-testid="stCaptionContainer"],
    [data-testid="stExpander"] [data-testid="stCaptionContainer"] p {
        font-size: 1.6rem !important;
        line-height: 1.9 !important;
        color: #46534f !important;
    }

    .stButton > button,
    .stDownloadButton > button {
        border-radius: 11px;
        border: 1px solid #c5d8ce;
        color: var(--docqa-teal-dark);
        background: #fffdf8;
        font-weight: 650;
        min-height: 2.65rem;
        transition: all 120ms ease-in-out;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        border-color: var(--docqa-teal);
        color: var(--docqa-teal-dark);
        background: #e8f2eb;
    }

    /* Process Document button */
    .stButton > button[kind="primary"] {
        background-color: #E76F51 !important;
        border-color: #E76F51 !important;
        color: #e8e6f0 !important;
        font-size: 1.25rem !important;
        font-weight: 750 !important;
    }

    .stButton > button[kind="primary"]:hover {
        background-color: #D65F43 !important;
        border-color: #D65F43 !important;
        color: #e8e6f0 !important;
    }

    [data-testid="stFileUploader"] section {
        background: #faf9f2;
        border: 1px dashed #a9c5b6;
        border-radius: 14px;
    }

    [data-testid="stMultiSelect"] > div,
    [data-testid="stSelectbox"] > div {
        border-radius: 12px;
    }

    hr {
        border-color: var(--docqa-border);
    }

    .docqa-kicker {
        color: var(--docqa-teal);
        text-transform: uppercase;
        letter-spacing: 0.13em;
        font-size: 1.35rem;
        font-weight: 800;
        margin-bottom: 0.35rem;
    }

    .docqa-subtitle {
        color: var(--docqa-muted);
        font-size: 1.45rem;
        margin-top: -0.35rem;
        margin-bottom: 1.25rem;
    }

    .docqa-doc-card {
        background: rgba(255, 253, 248, 0.8);
        border: 1px solid var(--docqa-border);
        border-radius: 12px;
        padding: 0.65rem 0.8rem;
        margin: 0.35rem 0 0.6rem 0;
        color: var(--docqa-ink);
        font-size: 1.94rem;
    }

    @media (max-width: 900px) {
        .main .block-container {
            padding-top: 1.2rem;
            padding-left: 1rem;
            padding-right: 1rem;
        }
        h1 { font-size: 1.75rem !important; }
        p, li, [data-testid="stMarkdownContainer"] {
            font-size: 1.40rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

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

    with st.expander(f"Sources · {len(sources)}", expanded=False):
        for i, src in enumerate(sources, start=1):
            st.markdown(
                f"**[{i}] {src['filename']}** · "
                f"{location_label(src['filename'], src['page'])} "
                f"· relevance {src['score']:.2f}"
            )
            snippet = src["text"].strip().replace("\n", " ")
            st.caption(snippet[:700] + ("…" if len(snippet) > 700 else ""))
            if i < len(sources):
                st.divider()


def stream_answer(question: str, doc_ids: list[str], holder: dict):
    """Yield answer tokens and store source passages in holder."""
    payload = {
        "question": question,
        "session_id": st.session_state.session_id,
        "doc_ids": doc_ids or None,
    }
    try:
        with requests.post(
            f"{API_URL}/ask",
            json=payload,
            stream=True,
            timeout=300,
        ) as response:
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
    st.markdown(
        """
        <div style="padding:0.2rem 0 1rem 0">
          <div style="font-size:1.75rem;font-weight:800;letter-spacing:-0.05em;color:#20332f">
            ◈ DocQA
          </div>
          <div style="font-size:1.40rem;color:#687873;margin-top:-0.15rem">
            Chat with your documents
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Upload documents")
    uploaded = st.file_uploader(
        "PDF, DOCX, TXT or MD",
        type=["pdf", "docx", "txt", "md"],
        label_visibility="collapsed",
    )

    if uploaded is not None and st.button(
        "＋  Process document",
        type="primary",
        use_container_width=True,
    ):
        with st.spinner("Reading, chunking and indexing your document…"):
            try:
                response = requests.post(
                    f"{API_URL}/upload",
                    files={"file": (uploaded.name, uploaded.getvalue())},
                    timeout=900,
                )
                if response.ok:
                    info = response.json()
                    st.success(
                        f"Added {info['filename']} · {info['num_chunks']} chunks"
                    )
                    st.rerun()
                else:
                    try:
                        detail = response.json().get("detail", response.text)
                    except ValueError:
                        detail = response.text
                    st.error(detail)
            except requests.RequestException as exc:
                st.error(f"Could not reach the API: {exc}")

    st.divider()
    st.markdown("### Your library")

    try:
        documents = fetch_documents()
    except requests.RequestException:
        st.error(
            f"API not reachable at {API_URL}. Start it with "
            "`uvicorn app.main:app --port 8000`."
        )
        st.stop()

    names = {d["id"]: d["filename"] for d in documents}

    if documents:
        for doc in documents:
            col_info, col_delete = st.columns([5, 1])
            with col_info:
                st.markdown(
                    f"""
                    <div class="docqa-doc-card">
                      <strong>▤ &nbsp;{doc['filename']}</strong><br>
                      <span style="color:#687873;font-size:0.82rem">
                        {doc['num_chunks']} text chunks
                      </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with col_delete:
                if st.button(
                    "×",
                    key=f"del_{doc['id']}",
                    help=f"Delete {doc['filename']}",
                ):
                    try:
                        delete_response = requests.delete(
                            f"{API_URL}/documents/{doc['id']}",
                            timeout=30,
                        )
                        delete_response.raise_for_status()
                        st.rerun()
                    except requests.RequestException as exc:
                        st.error(f"Could not delete document: {exc}")
    else:
        st.info("Your library is empty. Upload a document to get started.")

    st.markdown("### Search scope")
    selected = st.multiselect(
        "Choose documents (empty means all documents)",
        options=list(names),
        format_func=lambda doc_id: names[doc_id],
        placeholder="All uploaded documents",
    )

    st.divider()
    if st.button("↺  Clear conversation", use_container_width=True):
        try:
            requests.delete(
                f"{API_URL}/history/{st.session_state.session_id}",
                timeout=10,
            )
        except requests.RequestException:
            pass
        st.session_state.messages = []
        st.rerun()


# ----------------------------------------------------------------------------- main
st.markdown('<div class="docqa-kicker">Your personal knowledge workspace</div>', unsafe_allow_html=True)
st.title("Chat with your documents")
st.markdown(
    '<div class="docqa-subtitle">'
    'Ask questions and get grounded answers with references to your uploaded files.'
    '</div>',
    unsafe_allow_html=True,
)

if not documents:
    st.info("Upload a document from the left sidebar to start a conversation.")

# Keep the conversation in its own scrollable panel so the app stays within
# the browser viewport while long answers and older messages remain accessible.
with st.container(height=590, border=False):
    if not st.session_state.messages:
        st.markdown(
            """
            <div style="
                background:#fffdf8;
                border:1px solid #dedfd3;
                border-radius:18px;
                padding:1.4rem 1.5rem;
                margin:0.5rem 0 1rem 0;
            ">
              <div style="color:#147d70;font-size:1.34rem;font-weight:900;
                          letter-spacing:0.12em;text-transform:uppercase">
                Start a conversation
              </div>
              <div style="font-size:1.35rem;font-weight:700;color:#20332f;
                          margin:0.35rem 0">
                Your documents, ready to answer.
              </div>
              <div style="color:#687873;font-size:1.35rem">
                Try asking for a summary, a specific detail, or an explanation
                from one of your uploaded files.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_sources(message.get("sources", []))


if question := st.chat_input("Ask something about your documents…"):
    if not documents:
        st.warning("Upload a document first using the left sidebar.")
    else:
        st.session_state.messages.append(
            {"role": "user", "content": question}
        )

        # Show the current exchange immediately; previous turns remain in history.
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            holder = {"sources": []}
            answer = st.write_stream(
                stream_answer(question, selected, holder)
            )
            render_sources(holder["sources"])

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "sources": holder["sources"],
            }
        )
