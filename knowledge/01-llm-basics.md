# 01 — LLM Basics & Tokenizers

## 1. What an LLM Actually Is

A **Large Language Model (LLM)** is a giant math model trained to predict the next piece of text:

- **Tokens:** Text chopped into small chunks (words or subwords).
- **Weights (parameters):** Billions of adjustable numbers inside the model (e.g., a "7B" model has ~7 billion weights).
- **Next-token prediction:** Given all the tokens so far, the model predicts probabilities for the next token—one token at a time.

## 2. Three Ways to Teach an LLM About Your Data

Think of an LLM as a student taking an exam:

| Approach | Analogy | What Happens |
| :--- | :--- | :--- |
| **Pre-training** | Reading millions of books growing up | Building an LLM from scratch. Very expensive (not for a typical school project). |
| **Fine-tuning** | Flashcards before a *closed-book* exam | Adjusting some weights (often via **LoRA**) on example Q&As. Best for **style, format, and domain language**. |
| **RAG** | An *open-book* exam with a fast search index | Keeping model weights fixed, storing your data in a searchable database, and passing the relevant passages to the LLM before it answers. |

**Embeddings** power RAG: a small model turns text into a list of numbers representing *meaning*, so similar ideas sit close together even when they use different words.

## 3. What a Tokenizer Does

A **tokenizer** converts human text into token ID numbers (and back again), because LLMs can only process numbers.

1. Chops text into chunks (tokens).
2. Maps each chunk to an integer ID from a fixed vocabulary (typically ~50,000–150,000 tokens).

### Why subword chunks?
- **Single letters:** Tiny vocabulary, but sequences get way too long.
- **Whole words:** Shorter sequences, but vocabulary explodes and new/rare words break it.
- **Subword chunks (sweet spot):** Common words stay whole (`" the"`), rare/long words split into reusable pieces (`"un"` + `"believ"` + `"able"`).

Rule of thumb in English: **1 token ≈ 4 characters ≈ ¾ of a word**.

### How vocabularies are built (BPE)
**Byte Pair Encoding (BPE)** scans a large text corpus and repeatedly merges the most frequent side-by-side pairs (e.g., `"t"` + `"h"` → `"th"`, `"th"` + `"e"` → `"the"`) until the vocabulary reaches its target size.

### Why it matters
- Context limits and API costs are measured in **tokens**, not words.
- Explains quirks like struggling to count individual letters inside a word—the model sees opaque token IDs, not raw characters.
