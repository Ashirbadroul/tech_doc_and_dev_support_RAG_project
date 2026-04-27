"""Streamlit interface for Streamlit docs RAG support."""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List

import streamlit as st

from ingest import ingest_documents
from rag_engine import FALLBACK_MESSAGE, answer_question, build_qa_chain


def _format_sources(source_docs: List) -> List[Dict[str, str]]:
    """Create a unique, display-friendly sources list."""
    unique_sources: "OrderedDict[str, Dict[str, str]]" = OrderedDict()
    for doc in source_docs:
        metadata = doc.metadata or {}
        key = metadata.get("source_path") or metadata.get("source") or "Unknown source"
        if key not in unique_sources:
            unique_sources[key] = {
                "filename": metadata.get("filename", "Unknown file"),
                "source_path": metadata.get("source_path", metadata.get("source", "Unknown source")),
            }
    return list(unique_sources.values())


def _initialize_state() -> None:
    """Initialize Streamlit session state."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "qa_chain" not in st.session_state:
        st.session_state.qa_chain = None


def _load_chain() -> None:
    """Build QA chain once per session."""
    if st.session_state.qa_chain is None:
        st.session_state.qa_chain = build_qa_chain()


def _run_reindex() -> None:
    """Handle sidebar re-index action."""
    with st.spinner("Re-indexing documentation..."):
        chunk_count = ingest_documents()
    st.session_state.qa_chain = None
    _load_chain()
    st.success(f"Re-index complete. Indexed {chunk_count} chunks.")


def main() -> None:
    st.set_page_config(page_title="Streamlit Docs RAG Assistant", page_icon=":books:", layout="wide")
    _initialize_state()

    st.title("Streamlit Documentation Support Assistant")
    st.caption("Ask questions grounded only in your indexed local Streamlit docs (.md/.pdf).")

    with st.sidebar:
        st.header("Maintenance")
        if st.button("Re-index Documentation", use_container_width=True):
            try:
                _run_reindex()
            except Exception as exc:
                st.error(f"Re-index failed: {exc}")
        st.info("Place source docs in the `docs/` folder before indexing.")

    try:
        _load_chain()
    except Exception as exc:
        st.error(f"System initialization failed: {exc}")
        st.stop()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("Sources"):
                    for source in message["sources"]:
                        st.markdown(f"- `{source['filename']}`")
                        st.caption(source["source_path"])

    user_question = st.chat_input("Ask a question about Streamlit documentation...")
    if not user_question:
        return

    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        with st.spinner("Searching indexed documentation..."):
            try:
                result = answer_question(st.session_state.qa_chain, user_question)
                answer_text = result.get("result", FALLBACK_MESSAGE)
                sources = _format_sources(result.get("source_documents", []))
            except Exception as exc:
                answer_text = f"Request failed: {exc}"
                sources = []

        st.markdown(answer_text)
        if sources:
            with st.expander("Sources"):
                for source in sources:
                    st.markdown(f"- `{source['filename']}`")
                    st.caption(source["source_path"])

    st.session_state.messages.append(
        {"role": "assistant", "content": answer_text, "sources": sources}
    )


if __name__ == "__main__":
    main()
