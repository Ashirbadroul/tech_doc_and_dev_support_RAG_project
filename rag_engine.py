"""RAG engine setup using Gemini + Chroma + modern LangChain primitives."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "streamlit_docs"
EMBEDDING_MODEL = "models/gemini-embedding-001"
LLM_MODEL = "models/gemini-flash-lite-latest"
FALLBACK_MESSAGE = "I'm sorry, I don't have that information in the indexed documentation."

STRICT_RAG_PROMPT = """You are a documentation support assistant for Streamlit.
Use only the context below to answer the user's question.

Rules you must follow:
1. Do not use outside knowledge.
2. If the answer is not present in the context, reply exactly with:
"I'm sorry, I don't have that information in the indexed documentation."
3. Keep answers concise, accurate, and grounded in the retrieved context.

Context:
{context}

Question:
{question}

Answer:"""


@dataclass
class QAEngine:
    """Small container for retriever, LLM, and prompt template."""

    retriever: Any
    llm: ChatGoogleGenerativeAI
    prompt: PromptTemplate


def _normalize_llm_content(content: Any) -> str:
    """Convert model content payloads (string/list/parts) into plain text."""
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text_value = item.get("text")
                if isinstance(text_value, str):
                    parts.append(text_value)
            else:
                item_text = getattr(item, "text", None)
                if isinstance(item_text, str):
                    parts.append(item_text)
                else:
                    parts.append(str(item))
        return "\n".join(part for part in parts if part).strip()

    return str(content).strip()


def build_qa_chain() -> QAEngine:
    """Initialize and return a QA engine."""
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError("Missing GOOGLE_API_KEY. Add it to your .env file.")

    if not CHROMA_DIR.exists():
        raise FileNotFoundError("No Chroma index found. Run ingestion first to build the vector store.")

    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL, google_api_key=api_key)
    vector_store = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )

    llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0, google_api_key=api_key)
    prompt = PromptTemplate(template=STRICT_RAG_PROMPT, input_variables=["context", "question"])

    return QAEngine(
        retriever=vector_store.as_retriever(search_kwargs={"k": 4}),
        llm=llm,
        prompt=prompt,
    )


def answer_question(chain: QAEngine, question: str) -> Dict[str, Any]:
    """Retrieve context docs, then ask the LLM with strict grounding prompt."""
    if not question.strip():
        return {"result": FALLBACK_MESSAGE, "source_documents": []}

    source_documents = chain.retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in source_documents)
    prompt_text = chain.prompt.format(context=context, question=question)
    llm_response = chain.llm.invoke(prompt_text)
    response_text = _normalize_llm_content(getattr(llm_response, "content", llm_response))

    return {"result": response_text, "source_documents": source_documents}
