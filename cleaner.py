"""System 3: AI-Generated Text Cleaner & Semantic Retention Checker.

Removes backslashes, escape artifacts, Markdown/LaTeX clutter, and weird
Unicode characters from AI-generated text while keeping words, sentences,
and semantic meaning intact.

Runs using only Python's standard library.
"""

from __future__ import annotations

import re
import unicodedata

# Common broken UTF-8 sequences ("mojibake") seen in copied AI text
MOJIBAKE_MAP = {
    "â€™": "'",
    "â€˜": "'",
    "â€œ": '"',
    "â€\x9d": '"',
    "â€“": "-",
    "â€”": "-",
    "â€¦": "...",
    "Â ": " ",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2026": "...",
    "\u00a0": " ",
}

# Invisible characters that sneak into AI-generated text
INVISIBLE_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")

# Small stop-word list for the starter semantic-retention check
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "has", "have", "he", "in", "is", "it", "its", "of", "on", "or", "she",
    "that", "the", "their", "them", "they", "this", "to", "was", "were",
    "will", "with", "you", "your",
}


def clean_ai_text(text: str, keep_paragraphs: bool = True) -> str:
    """Clean stray backslashes and formatting clutter while retaining meaning."""
    # 1. Fix common mojibake and smart punctuation
    for bad, good in MOJIBAKE_MAP.items():
        text = text.replace(bad, good)

    # 2. Remove invisible zero-width characters and normalize Unicode
    text = INVISIBLE_RE.sub("", text)
    text = unicodedata.normalize("NFKC", text)

    # 3. Handle double-escaped slashes before decoding literal escapes
    #    e.g. \\n -> \n, \\" -> \"
    text = text.replace("\\\\", "\\")

    # 4. Unwrap simple LaTeX formatting commands while keeping inner text
    #    e.g. \textbf{African dataset} -> African dataset
    text = re.sub(
        r"\\(?:textbf|textit|emph|underline|text|mathrm|textrm)\{([^{}]*)\}",
        r"\1",
        text,
    )
    text = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"\1 / \2", text)

    # 5. Decode common literal escape sequences (e.g. "\n", "\t", '\"')
    text = text.replace("\\r\\n", "\n" if keep_paragraphs else " ")
    text = text.replace("\\n", "\n" if keep_paragraphs else " ")
    text = text.replace("\\r", " ")
    text = text.replace("\\t", " ")
    text = text.replace('\\"', '"')
    text = text.replace("\\'", "'")

    # 6. Strip remaining stray backslashes carefully (never glue words together)
    #    - Between word characters: replace with a space ("New\York" -> "New York")
    #    - Before punctuation/symbols: drop the backslash ("\$50" -> "$50")
    #    - Anything else leftover: drop it
    text = re.sub(r"(?<=\w)\\(?=\w)", " ", text)
    text = re.sub(r"\\([^\w\s])", r"\1", text)
    text = text.replace("\\", "")

    # 7. Strip Markdown formatting while keeping the actual words
    text = re.sub(r"```[a-zA-Z0-9_-]*\n?", "", text)  # fenced code markers
    text = text.replace("`", "")                       # inline code backticks
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)  # [label](url) -> label
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", text)  # ### Heading -> Heading
    text = re.sub(r"\*{1,3}([^*\n]+)\*{1,3}", r"\1", text)  # **bold** / *italic*
    text = re.sub(r"(?<!\w)_{1,2}([^_\n]+)_{1,2}(?!\w)", r"\1", text)  # _italic_

    # 8. Drop non-printable control characters (keep real newlines)
    text = "".join(
        ch for ch in text
        if ch == "\n" or (ch.isprintable() and ord(ch) < 0x10000)
    )

    # 9. Tidy whitespace and paragraph breaks
    if keep_paragraphs:
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
        text = "\n".join(lines)
        text = re.sub(r"\n{3,}", "\n\n", text)
    else:
        text = re.sub(r"\s+", " ", text)

    return text.strip()


def _extract_content_words(text: str) -> list[str]:
    """Return meaningful lowercase words (excluding stop words & markup)."""
    normalized = text
    for bad, good in MOJIBAKE_MAP.items():
        normalized = normalized.replace(bad, good)
    normalized = INVISIBLE_RE.sub("", normalized)
    normalized = re.sub(
        r"\\+(?:textbf|textit|emph|underline|text|mathrm|textrm|frac)",
        " ",
        normalized,
    )
    normalized = re.sub(r"\\+[ntr]", " ", normalized)
    normalized = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", normalized)
    tokens = re.findall(r"[a-zA-Z0-9]+(?:'[a-zA-Z0-9]+)?", normalized.lower())
    return [tok for tok in tokens if tok not in STOP_WORDS]


def semantic_retention_report(raw_text: str, cleaned_text: str) -> dict[str, object]:
    """Measure how well meaningful words and adjacent concept pairs survived."""
    raw_words = _extract_content_words(raw_text)
    clean_words = _extract_content_words(cleaned_text)

    raw_set = set(raw_words)
    clean_set = set(clean_words)

    raw_bigrams = set(zip(raw_words, raw_words[1:]))
    clean_bigrams = set(zip(clean_words, clean_words[1:]))

    word_retention = len(raw_set & clean_set) / len(raw_set) if raw_set else 1.0
    bigram_retention = (
        len(raw_bigrams & clean_bigrams) / len(raw_bigrams)
        if raw_bigrams
        else 1.0
    )

    return {
        "word_retention": round(word_retention * 100, 1),
        "bigram_retention": round(bigram_retention * 100, 1),
        "lost_words": sorted(raw_set - clean_set),
    }


def _demo() -> None:
    sample = (
        r"### \textbf{Context-Aware AI}\n"
        r"Dr. Damiâ€™s project uses an *African* dataset\n"
        r"to detect \"human emotions\" with \textit{high accuracy}.\u200b\n\n"
        r"It removes \\backslashes\\ and costs \$0 using [Python](https://python.org)!"
    )
    sample = sample.replace(r"\u200b", "\u200b")

    cleaned = clean_ai_text(sample)
    report = semantic_retention_report(sample, cleaned)

    print("=== RAW AI TEXT ===")
    print(sample)
    print("\n=== CLEANED TEXT ===")
    print(cleaned)
    print("\n=== SEMANTIC RETENTION ===")
    print(f"Content words retained: {report['word_retention']}%")
    print(f"Concept pairs retained: {report['bigram_retention']}%")
    print(f"Lost words: {report['lost_words']}")


if __name__ == "__main__":
    _demo()
