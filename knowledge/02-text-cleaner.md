# 02 — System 3: AI Text Cleaner & Semantic Retention

## Why AI Text Gets "Funny Characters"
When LLMs generate answers (especially through APIs, JSON, or chat UIs), the raw text often contains:
- **Escape sequences & backslashes:** `\n`, `\t`, `\"`, `\\`, `\$`, or stray `\`
- **Markdown formatting:** `**bold**`, `### Heading`, `` `code` ``, `[text](url)`
- **LaTeX wrappers:** `\textbf{important}`, `\textit{word}`, `\emph{phrase}`
- **Unicode / encoding glitches:** invisible zero-width spaces (`\u200b`), smart quotes (`“ ”`), fancy dashes (`—`), or broken UTF-8 mojibake (`â€™`)

## The Golden Rule: Clean Without Breaking Meaning
Blindly deleting every symbol destroys meaning (*semantic networks*):
- **Bad:** `"New York\nCity"` → `"New YorkCity"` (merges two words)
- **Good:** `"New York\nCity"` → `"New York City"` (preserves both concepts)
- **Bad:** `"\textbf{Not} safe."` → `"safe."` (flips the meaning!)
- **Good:** `"\textbf{Not} safe."` → `"Not safe."` (strips wrapper, keeps word)

## Cleaning Pipeline (`src/text_cleaner/cleaner.py`)
1. **Fix common mojibake & invisible Unicode** (e.g., `â€™` → `'`, remove zero-width characters).
2. **Normalize Unicode & punctuation** (`NFKC`, curly quotes → ASCII quotes, fancy dashes → `-`).
3. **Strip LaTeX wrappers** while keeping inner text (`\textbf{AI}` → `AI`).
4. **Decode literal escape sequences** (`\n`, `\t`, `\"`, `\'`, `\\`) into clean text/spaces.
5. **Strip Markdown clutter** (`#` headings, `**`/`*`, backticks, links → link text).
6. **Remove remaining stray backslashes** carefully (escaping punctuation loses `\`; between words becomes a space).
7. **Remove non-printable control characters** and collapse extra spaces/blank lines.

## Checking Semantic Retention
The starter script measures:
- **Content-word retention:** fraction of meaningful words (ignoring stop words) preserved after cleaning.
- **Bigram retention:** fraction of side-by-side concept pairs (e.g., `context aware`, `african dataset`) preserved after cleaning.

### Later Upgrade Ideas
- Add **embedding cosine similarity** (`sentence-transformers`) to score semantic meaning mathematically.
- Extract **subject–relation–object triples** (a simple semantic network / knowledge graph) before and after cleaning to prove relationships stayed intact!
- Plug `clean_ai_text()` directly into the output of **System 2 (Q&A System)**.
