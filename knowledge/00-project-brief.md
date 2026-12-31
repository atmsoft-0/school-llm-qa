# 00 — Project Brief (Dr. Dami)

Core theme: **Every intelligent system we build must be context-aware.**

## System 1: Facial Expression / Emotion Detection *(Computer Vision)*
- Build an emotion detection system (classifying facial expressions such as happy, sad, angry, neutral, fear, surprise, disgust).
- **Dataset requirement:** Use an **indigenous / African dataset** and retrain/fine-tune the model on it (reduces bias and keeps the system context-aware).
- **Data augmentation / preprocessing:**
  - Note from class mentions *"run grace tailing to have a dataset that is closer to our dataset"* — likely a voice-to-text typo for **grayscaling** (or possibly rescaling/cropping). **Confirm with Dr. Dami or a classmate.**
  - Apply standard image augmentation (horizontal flips, slight rotations, zoom, brightness/contrast shifts) so the model generalizes well on a smaller dataset.

## System 2: Context-Aware Question & Answering (Q&A) System *(LLM / NLP)*
- Ask any question and get an accurate answer.
- Freedom to use **any LLM**.
- Ground answers with context (e.g., RAG over a curated dataset/knowledge base) so it fulfills the **context-aware** requirement.
- Pass outputs through **System 3** so backslashes and formatting artifacts are removed while preserving meaning (**semantic networks**).

## System 3: AI-Generated Text Cleaner *(NLP / Text Processing)*
- Clean "funny characters" from AI-generated text:
  - Backslashes and escape sequences (`\`, `\n`, `\t`, `\"`, `\\`)
  - Markdown & LaTeX clutter (`**`, `###`, `` ` ``, `\textbf{...}`, `\$`)
  - Weird Unicode artifacts (invisible zero-width characters, smart quotes, mojibake like `â€™`)
- **Must retain semantic meaning:** keep words, sentence boundaries, helpful punctuation, and relationships between concepts intact.

## Recommended Build Order
1. **System 3** — fastest win, pure Python, teaches NLP cleaning + semantic retention.
2. **System 2** — connects an LLM + context (RAG) and pipes answers through System 3.
3. **System 1** — computer vision with an African facial expression dataset (train on Google Colab GPU).
