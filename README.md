---
title: Context Aware Q&A
emoji: 💬
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.40.0
app_file: app.py
pinned: false
---

# Context-Aware Q&A (System 2)

RAG-powered question answering over the School AI Project notes, with answers
cleaned by System 3 (`clean_ai_text`) before display.

## Required secret

Add this in **Settings → Variables and secrets** of the Space:

| Name | Value |
| :--- | :--- |
| `GEMINI_API_KEY` | API key from https://aistudio.google.com/apikey |

Optional: `GEMINI_MODEL` (default `gemini-2.5-flash`).

## How it works

1. Every markdown file in `knowledge/` is split into ~800-character chunks.
2. Chunks are embedded locally with `sentence-transformers` (`all-MiniLM-L6-v2`).
3. On each question, the top 4 most similar chunks are retrieved (cosine similarity).
4. Gemini answers using only those chunks as context.
5. The raw answer passes through `clean_ai_text()` from `cleaner.py` (a copy
   of `src/text_cleaner/cleaner.py`) before being shown to the user.
