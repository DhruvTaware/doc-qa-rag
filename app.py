import os
import tempfile
import streamlit as st
from ingest import extract_and_chunk_pdf
from vector_store import index_chunks, chroma_client
from rag_engine import ask_document, MAX_DISTANCE_THRESHOLD

st.set_page_config(
    page_title="DocuCite AI — Chat with Your PDFs",
    page_icon="✨",
    layout="wide"
)

# Subtle custom CSS for cleaner badges and spacing
st.markdown("""
<style>
    .source-pill {
        display: inline-block;
        background-color: rgba(100, 149, 237, 0.15);
        border: 1px solid rgba(100, 149, 237, 0.35);
        border-radius: 16px;
        padding: 3px 12px;
        margin: 4px 6px 4px 0;
        font-size: 0.82rem;
    }
</style>
""", unsafe_allow_html=True)

# --- Initialize Session State ---
if "messages" not in st.session_state:
    st.session_state.messages = []

if "processed_signatures" not in st.session_state:
    st.session_state.processed_signatures = set()

if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
    existing_collections = [c.name for c in chroma_client.list_collections()]
    if "pdf_docs" in existing_collections:
        col = chroma_client.get_collection("pdf_docs")
        if col.count() > 0:
            metas = col.get(include=["metadatas"])["metadatas"]
            st.session_state.indexed_files = sorted(list({m["source"] for m in metas}))

if "active_doc" not in st.session_state:
    st.session_state.active_doc = (
        st.session_state.indexed_files[-1] if st.session_state.indexed_files else "All Documents"
    )

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

# --- Sidebar: Clean & Simple ---
with st.sidebar:
    st.header("📂 Your Documents")
    uploaded_files = st.file_uploader(
        "Drop a PDF here to start chatting",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    # Zero-Click Auto-Indexing whenever a new PDF is uploaded
    if uploaded_files:
        for uploaded_file in uploaded_files:
            file_sig = f"{uploaded_file.name}_{uploaded_file.size}"
            if file_sig not in st.session_state.processed_signatures:
                with st.spinner(f"Reading '{uploaded_file.name}'..."):
                    existing_collections = [c.name for c in chroma_client.list_collections()]
                    if "pdf_docs" in existing_collections:
                        col = chroma_client.get_collection("pdf_docs")
                        if col.count() > 0:
                            col.delete(where={"source": uploaded_file.name})

                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                        tmp_file.write(uploaded_file.read())
                        tmp_path = tmp_file.name

                    try:
                        chunks = extract_and_chunk_pdf(tmp_path, chunk_size=1200, chunk_overlap=250)
                        if not chunks:
                            st.warning(f"⚠️ '{uploaded_file.name}' appears to be a scanned image PDF with no selectable text.")
                        else:
                            for c in chunks:
                                c["id"] = f"{uploaded_file.name}_p{c['metadata']['page']}_c{c['metadata']['chunk_index']}"
                                c["metadata"]["source"] = uploaded_file.name

                            index_chunks(chunks, collection_name="pdf_docs")
                            st.session_state.processed_signatures.add(file_sig)

                            if uploaded_file.name not in st.session_state.indexed_files:
                                st.session_state.indexed_files.append(uploaded_file.name)

                            st.session_state.active_doc = uploaded_file.name
                            st.toast(f"✅ '{uploaded_file.name}' is ready!", icon="📄")
                    finally:
                        if os.path.exists(tmp_path):
                            os.remove(tmp_path)

    if st.session_state.indexed_files:
        st.divider()
        file_options = ["All Documents"] + st.session_state.indexed_files
        default_idx = file_options.index(st.session_state.active_doc) if st.session_state.active_doc in file_options else 0
        selected_doc = st.selectbox("Active Document:", file_options, index=default_idx)
        st.session_state.active_doc = selected_doc
        active_filter = None if selected_doc == "All Documents" else selected_doc
    else:
        active_filter = None

    st.divider()
    if st.button("🗑️ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()

    with st.expander("⚙️ Advanced Settings"):
        show_dev_mode = st.toggle("Show Source Excerpts & Metrics", value=False)
        top_k = st.slider("Context Depth (Top-K)", min_value=4, max_value=16, value=12)
        distance_threshold = st.slider(
            "Strictness Cutoff",
            min_value=0.40,
            max_value=1.00,
            value=MAX_DISTANCE_THRESHOLD,
            step=0.05
        )


def render_assistant_extras(details: dict):
    if details["citations"]:
        # Show top 4 most relevant page citations cleanly as pills
        top_cites = details["citations"][:4]
        pills_html = "".join(
            [f"<span class='source-pill'>📄 {c['source']} · Page {c['page']}</span>" for c in top_cites]
        )
        st.markdown(f"**Referenced Pages:**<br>{pills_html}", unsafe_allow_html=True)

    if show_dev_mode:
        with st.expander("🔍 Developer Inspector (Raw Passages & Latency)"):
            m = details["metrics"]
            st.caption(
                f"Response Time: {m['latency_ms']} ms | Tokens: {m['prompt_tokens'] + m['completion_tokens']} | "
                f"Similarity Distance: {m['best_distance']}"
            )
            for i, chunk in enumerate(details["retrieved_chunks"], start=1):
                st.markdown(f"**Excerpt {i}** — `{chunk['metadata']['source']}` (Page {chunk['metadata']['page']})")
                st.text(chunk["text"])
                st.divider()


# --- Main Header & Empty-State Onboarding ---
st.title("✨ DocuCite AI")
if st.session_state.indexed_files:
    st.caption(f"Currently chatting with: **{st.session_state.active_doc}**")
else:
    st.info("👈 Upload a PDF in the left sidebar to begin asking questions.")

# Show clickable starter prompts when chat is empty and a document is ready
if not st.session_state.messages and st.session_state.indexed_files:
    st.markdown("#### Try asking:")
    col1, col2, col3 = st.columns(3)
    if col1.button("📝 Summarize the main purpose of this document", use_container_width=True):
        st.session_state.pending_prompt = "Summarize the main purpose and key takeaways of this document."
        st.rerun()
    if col2.button("🎯 What are the key objectives or problem statement?", use_container_width=True):
        st.session_state.pending_prompt = "What are the main objectives or problem statement described in this document?"
        st.rerun()
    if col3.button("📚 What references, tools, or methods are used?", use_container_width=True):
        st.session_state.pending_prompt = "What key methods, tools, or references are mentioned in this document?"
        st.rerun()

# --- Render Chat History ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "details" in msg:
            render_assistant_extras(msg["details"])

# --- Handle Input (Either Typed or Clicked Starter Button) ---
typed_query = st.chat_input("Ask anything about your PDF...")
user_query = st.session_state.pending_prompt or typed_query
st.session_state.pending_prompt = None

if user_query:
    if not st.session_state.indexed_files:
        st.warning("Please upload a PDF file in the sidebar first.")
    else:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Reading document and crafting answer..."):
                result = ask_document(
                    query=user_query,
                    collection_name="pdf_docs",
                    top_k=top_k,
                    distance_threshold=distance_threshold,
                    source_filter=active_filter,
                    chat_history=st.session_state.messages[:-1]
                )

            st.markdown(result["answer"])
            render_assistant_extras(result)

        st.session_state.messages.append({
            "role": "assistant",
            "content": result["answer"],
            "details": result
        })