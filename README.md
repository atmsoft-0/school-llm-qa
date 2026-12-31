---
title: Context Aware Q&A
emoji: 💬
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Context-Aware Q&A (System 2)

RAG-powered question answering over the School AI Project notes, with answers
cleaned by System 3 (`clean_ai_text`) before display.

This is a **Docker Space** running a Streamlit app on port 7860 (Hugging Face
no longer offers Streamlit as a built-in Space SDK; Docker supports secrets).

## Deploy the app on streamlit Community Cloud (free)

1. Go to https://share.streamlit.io and sign in with GitHub.
2. **Create app** → repo `atmsoft-0/school-llm-qa`, branch `main`,
   main file `app.py`.
3. In **Advanced settings → Secrets**, paste:
   ```toml
   GEMINI_API_KEY = "your_key_here"
   ```
4. Click **Deploy** → you get a public URL usable from any laptop.

Get a free key at https://aistudio.google.com/apikey.

## Required secret (any host)

| Name | Value |
| :--- | :--- | note: do not add a `GEMINI_MODEL` that makes the default ai 2.5 because google has removed the access to that AI for new Projects
| `GEMINI_API_KEY` | API key from https://aistudio.google.com/apikey |

Optional: `GEMINI_MODEL` (default `gemini-3.5-flash-lite`). On Hugging Face Spaces
(requires PRO for Docker), add it under **Settings → Variables and secrets**.

## This is how it works 

1. Every markdown file in `knowledge/` is split into ~800-character chunks.
2. Chunks are embedded locally with `sentence-transformers` (`all-MiniLM-L6-v2`).
3. On each question, the top 4 most similar chunks are retrieved (cosine similarity).
4. Gemini answers using only those chunks as context.
5. The raw answer passes through `clean_ai_text()` from `cleaner.py` (a copy
   of `src/text_cleaner/cleaner.py`) before being shown to the user.
