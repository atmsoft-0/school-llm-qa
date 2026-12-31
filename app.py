"""System 2: Context-Aware Q&A System (Streamlit + Gemini + RAG).

Retrieves relevant passages from the knowledge base (project notes & README),
asks Gemini to answer using ONLY that context, and pipes the raw output
through System 3's `clean_ai_text()` before showing it to the user.

Runs on Hugging Face Spaces (Streamlit SDK) or locally:
    streamlit run src/qa_system/space/app.py

Environment / Space secret:
    GEMINI_API_KEY  — Google AI Studio API key (required to generate answers)
    GEMINI_MODEL    — optional model name (default: gemini-3.5-flash-lite)
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import streamlit as st
from dotenv import load_dotenv

from cleaner import clean_ai_text

load_dotenv()

APP_DIR = Path(__file__).resolve().parent
KNOWLEDGE_DIR = APP_DIR / "knowledge"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_LLM_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
CHUNK_CHARS = 800
CHUNK_OVERLAP = 120
TOP_K = 4

st.set_page_config(page_title="Context-Aware Q&A", page_icon="💬", layout="wide")


# ---------------------------------------------------------------------------
# Knowledge base loading & chunking
# ---------------------------------------------------------------------------
def load_documents(knowledge_dir: Path = KNOWLEDGE_DIR) -> list[dict[str, str]]:
    """Read every markdown file in the knowledge folder."""
    docs = []
    for path in sorted(knowledge_dir.glob("*.md")):
        docs.append({"source": path.name, "text": path.read_text(encoding="utf-8")})
    return docs


def split_into_chunks(
    text: str, chunk_chars: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP
) -> list[str]:
    """Split text on paragraph/sentence boundaries with a little overlap."""
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not text:
        return []

    pieces = re.split(r"(?<=[.!?])\s+|\n\n+", text)
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        if len(current) + len(piece) + 1 <= chunk_chars:
            current = f"{current} {piece}".strip()
        else:
            if current:
                chunks.append(current)
            # Start new chunk, carrying a little tail overlap for continuity
            tail = current[-overlap:].strip() if current else ""
            current = f"{tail} {piece}".strip() if tail else piece
            while len(current) > chunk_chars * 2:
                chunks.append(current[:chunk_chars])
                current = current[chunk_chars - overlap :].strip()
    if current:
        chunks.append(current)
    return chunks


def build_chunks(documents: list[dict[str, str]]) -> list[dict[str, object]]:
    """Create chunk records with source metadata."""
    chunks: list[dict[str, object]] = []
    for doc in documents:
        for idx, chunk in enumerate(split_into_chunks(doc["text"])):
            chunks.append({"source": doc["source"], "chunk_id": idx, "text": chunk})
    return chunks


# ---------------------------------------------------------------------------
# Embeddings & retrieval (sentence-transformers + cosine similarity)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Building the knowledge index...")
def load_index():
    """Load embedding model, chunk docs, and embed them (cached across reruns)."""
    from sentence_transformers import SentenceTransformer

    documents = load_documents()
    chunks = build_chunks(documents)
    embed_model = SentenceTransformer(EMBEDDING_MODEL)
    texts = [str(c["text"]) for c in chunks]
    embeddings = embed_model.encode(
        texts, normalize_embeddings=True, show_progress_bar=False
    )
    return chunks, np.asarray(embeddings), embed_model


def retrieve(
    question: str,
    chunks: list[dict[str, object]],
    embeddings: np.ndarray,
    embed_model,
    top_k: int = TOP_K,
) -> list[dict[str, object]]:
    """Return the top_k most similar chunks for the question."""
    if not chunks:
        return []
    query_vec = embed_model.encode(
        [question], normalize_embeddings=True, show_progress_bar=False
    )[0]
    scores = embeddings @ np.asarray(query_vec)
    order = np.argsort(-scores)[:top_k]
    return [{**chunks[i], "score": float(scores[i])} for i in order]


# ---------------------------------------------------------------------------
# LLM generation (Google Gemini) + System 3 cleaning
# ---------------------------------------------------------------------------
def build_prompt(question: str, context_chunks: list[dict[str, object]]) -> str:
    context = "\n\n---\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}" for c in context_chunks
    )
    return (
        "You are a helpful, context-aware question answering assistant for a "
        "school project. Answer the user's question using ONLY the context "
        "below. If the context does not contain the answer, say so clearly "
        "and do not make things up. Keep the answer clear, accurate, and "
        "concise. Do not use markdown formatting.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{question}\n\n"
        "ANSWER:"
    )


def generate_answer(question: str, context_chunks: list[dict[str, object]]) -> str:
    """Call Gemini with the retrieved context and return the raw response."""
    from google import genai

    api_key = get_api_key()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it in Space Settings → Variables "
            "and secrets (or in a local .env file)."
        )

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=DEFAULT_LLM_MODEL,
        contents=build_prompt(question, context_chunks),
    )
    return (response.text or "").strip()


def get_api_key() -> str:
    """Read GEMINI_API_KEY from Streamlit secrets or environment variables."""
    try:
        key = st.secrets.get("GEMINI_API_KEY")
        if key:
            return str(key)
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "")


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
def main() -> None:
    st.title("Context-Aware Q&A")
    st.caption(
        "System 2 of the School AI Project • RAG over project notes • "
        "answers cleaned by System 3"
    )

    chunks, embeddings, embed_model = load_index()

    with st.sidebar:
        st.header("Knowledge base")
        st.write(f"**{len(chunks)} chunks** indexed from project notes & README.")
        sources = sorted({str(c["source"]) for c in chunks})
        for src in sources:
            st.write(f"- {src}")
        st.divider()
        st.caption(f"LLM: {DEFAULT_LLM_MODEL}")
        st.caption(f"Embeddings: {EMBEDDING_MODEL}")
        show_raw = st.checkbox("Show raw LLM output (before System 3 cleaning)")
        if not get_api_key():
            st.warning(
                "GEMINI_API_KEY is not configured. Retrieval works, but the "
                "LLM cannot answer until the key is set."
            )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander("Sources used"):
                    for src in msg["sources"]:
                        st.markdown(
                            f"**{src['source']}** (similarity {src['score']:.2f})\n\n"
                            f"> {src['text'][:400]}..."
                        )
            if msg["role"] == "assistant" and msg.get("raw") and show_raw:
                with st.expander("Raw LLM output (before cleaning)"):
                    st.code(msg["raw"], language="text")

    question = st.chat_input("Ask a question about the project...")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving context and asking Gemini..."):
            try:
                top_chunks = retrieve(question, chunks, embeddings, embed_model)
                raw_answer = generate_answer(question, top_chunks)
                cleaned_answer = clean_ai_text(raw_answer)
            except Exception as exc:  # surface API/config errors in the UI
                st.error(f"Something went wrong: {exc}")
                return

        st.write(cleaned_answer)
        sources = [
            {
                "source": c["source"],
                "text": c["text"],
                "score": c["score"],
            }
            for c in top_chunks
        ]
        with st.expander("Sources used"):
            for src in sources:
                st.markdown(
                    f"**{src['source']}** (similarity {src['score']:.2f})\n\n"
                    f"> {src['text'][:400]}..."
                )
        if show_raw:
            with st.expander("Raw LLM output (before cleaning)"):
                st.code(raw_answer, language="text")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": cleaned_answer,
            "sources": sources,
            "raw": raw_answer,
        }
    )


if __name__ == "__main__":
    main()
