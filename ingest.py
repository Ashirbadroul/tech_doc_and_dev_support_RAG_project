"""Document ingestion pipeline for local Streamlit documentation."""

from __future__ import annotations

import os
import re
import shutil
import time
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, UnstructuredMarkdownLoader
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

DOCS_DIR = Path("docs")
CHROMA_DIR = Path("chroma_db")
EMBEDDING_MODEL = "models/gemini-embedding-001"
COLLECTION_NAME = "streamlit_docs"
BATCH_SIZE = 5
MAX_RETRIES = 6
DEFAULT_RETRY_SECONDS = 15


def _collect_source_files(docs_dir: Path) -> List[Path]:
    """Collect supported documentation files recursively."""
    markdown_files = list(docs_dir.rglob("*.md"))
    pdf_files = list(docs_dir.rglob("*.pdf"))
    return sorted(markdown_files + pdf_files)


def _load_file(path: Path) -> List[Document]:
    """Load a document from disk with the appropriate loader."""
    if path.suffix.lower() == ".md":
        loader = UnstructuredMarkdownLoader(str(path))
    elif path.suffix.lower() == ".pdf":
        loader = PyPDFLoader(str(path))
    else:
        return []
    return loader.load()


def _attach_metadata(documents: List[Document], source_path: Path) -> List[Document]:
    """Attach source metadata needed for source citations in the UI."""
    for doc in documents:
        metadata = dict(doc.metadata or {})
        metadata["filename"] = source_path.name
        metadata["source_path"] = str(source_path.resolve())
        doc.metadata = metadata
    return documents


def _parse_retry_seconds(error_message: str) -> int:
    """Extract retry seconds from provider error text when available."""
    match = re.search(r"retry in ([0-9]+(?:\.[0-9]+)?)s", error_message, re.IGNORECASE)
    if match:
        return max(1, int(float(match.group(1))) + 1)
    return DEFAULT_RETRY_SECONDS


def _add_documents_with_retry(vector_store: Chroma, chunks: List[Document]) -> None:
    """Add chunks in small batches with retry/backoff on 429 quota errors."""
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        attempt = 0

        while True:
            try:
                vector_store.add_documents(batch)
                print(f"Indexed batch {start // BATCH_SIZE + 1} ({len(batch)} chunks).")
                break
            except Exception as exc:  # noqa: BLE001
                message = str(exc)
                is_quota_error = "RESOURCE_EXHAUSTED" in message or "429" in message
                if (not is_quota_error) or attempt >= MAX_RETRIES:
                    raise

                retry_seconds = _parse_retry_seconds(message)
                backoff_seconds = retry_seconds + (attempt * 2)
                attempt += 1
                print(
                    f"Quota limit hit while indexing batch {start // BATCH_SIZE + 1}. "
                    f"Retry {attempt}/{MAX_RETRIES} in {backoff_seconds}s..."
                )
                time.sleep(backoff_seconds)


def ingest_documents() -> int:
    """Ingest docs from `docs/` into persistent ChromaDB."""
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError("Missing GOOGLE_API_KEY. Add it to your .env file.")

    if not DOCS_DIR.exists():
        raise FileNotFoundError(
            "The docs directory does not exist. Create a 'docs/' folder and add .md/.pdf files."
        )

    source_files = _collect_source_files(DOCS_DIR)
    if not source_files:
        raise ValueError("No .md or .pdf files found in docs/. Add documentation files and retry.")

    all_documents: List[Document] = []
    for source_file in source_files:
        loaded_docs = _load_file(source_file)
        all_documents.extend(_attach_metadata(loaded_docs, source_file))

    if not all_documents:
        raise ValueError("No readable content found in docs/.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(all_documents)

    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL, google_api_key=api_key)

    # Rebuild the local index so it always reflects current docs.
    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    vector_store = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )
    _add_documents_with_retry(vector_store, chunks)

    return len(chunks)


if __name__ == "__main__":
    try:
        count = ingest_documents()
        print(f"Indexed {count} chunks into '{CHROMA_DIR}'.")
    except Exception as exc:
        print(f"Ingestion failed: {exc}")
