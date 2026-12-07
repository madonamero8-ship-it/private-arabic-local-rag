"""Arabic & English text normalization, tokenization, and sentence-aware chunking."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import List, Tuple

# Arabic diacritics (tashkeel), Quranic annotations, and tatweel
_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_ARABIC_SCRIPT_RE = re.compile(r"[\u0600-\u06FF]")
_TOKEN_RE = re.compile(r"[0-9a-zA-Z\u0621-\u064A]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!؟?؛\n])\s+")
_HEADER_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*$")

_ARABIC_INDIC_TRANS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

ARABIC_STOPWORDS = frozenset(
    {
        "في",
        "من",
        "علي",
        "الي",
        "عن",
        "مع",
        "او",
        "و",
        "ان",
        "انها",
        "انه",
        "التي",
        "الذي",
        "الذين",
        "هذا",
        "هذه",
        "ذلك",
        "تلك",
        "هو",
        "هي",
        "هم",
        "هن",
        "ما",
        "لا",
        "لم",
        "لن",
        "قد",
        "كل",
        "بين",
        "حتي",
        "بعد",
        "قبل",
        "عند",
        "خلال",
        "يمكن",
        "يتم",
        "حيث",
        "كما",
        "اي",
        "هل",
        "كم",
        "كيف",
    }
)

ENGLISH_STOPWORDS = frozenset(
    {
        "the",
        "is",
        "are",
        "was",
        "were",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "for",
        "with",
        "by",
        "at",
        "from",
        "as",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "be",
        "been",
        "being",
        "what",
        "which",
        "who",
        "how",
        "does",
        "do",
        "can",
    }
)

# Ordered longest-first for light Arabic proclitic stripping
_ARABIC_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")


@dataclass(frozen=True)
class TextChunk:
    """A single sentence-aware chunk extracted from a source document."""

    chunk_index: int
    section: str
    text: str
    normalized_text: str
    char_start: int
    char_end: int


def is_arabic(text: str) -> bool:
    """Returns True if the text contains Arabic script characters."""
    return bool(_ARABIC_SCRIPT_RE.search(text))


def normalize_arabic(text: str) -> str:
    """Normalizes Arabic and English text for consistent lexical & vector matching.

    Operations:
    - Unicode NFKC normalization
    - Converts Arabic-Indic / Persian numerals to ASCII digits
    - Removes Arabic diacritics (tashkeel) and tatweel (kashida)
    - Unifies Alef variants (أ إ آ ٱ -> ا)
    - Unifies Teh Marbuta (ة -> ه) and Alef Maksura (ى -> ي)
    - Normalizes Hamza carriers (ؤ -> و, ئ -> ي)
    - Collapses repeated whitespace and lowercases Latin text
    """
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = cleaned.translate(_ARABIC_INDIC_TRANS)
    cleaned = _DIACRITICS_RE.sub("", cleaned)
    cleaned = re.sub(r"[أإآٱ]", "ا", cleaned)
    cleaned = cleaned.replace("ة", "ه").replace("ى", "ي")
    cleaned = cleaned.replace("ؤ", "و").replace("ئ", "ي")
    cleaned = cleaned.lower()
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def light_stem_arabic_token(token: str) -> str:
    """Applies conservative Arabic prefix stripping to improve recall without over-stemming."""
    if not _ARABIC_SCRIPT_RE.search(token) or len(token) <= 4:
        return token
    for prefix in _ARABIC_PREFIXES:
        if token.startswith(prefix) and len(token) - len(prefix) >= 3:
            return token[len(prefix) :]
    return token


def tokenize(text: str, *, remove_stopwords: bool = True, light_stem: bool = True) -> List[str]:
    """Tokenizes Arabic and English text into normalized search terms."""
    normalized = normalize_arabic(text)
    raw_tokens = _TOKEN_RE.findall(normalized)
    tokens: List[str] = []
    for tok in raw_tokens:
        if len(tok) == 1 and not tok.isdigit():
            continue
        if remove_stopwords and (tok in ARABIC_STOPWORDS or tok in ENGLISH_STOPWORDS):
            continue
        stemmed = light_stem_arabic_token(tok) if light_stem else tok
        if remove_stopwords and stemmed in ARABIC_STOPWORDS:
            continue
        tokens.append(stemmed)
    return tokens


def char_ngrams(text: str, n: int = 3) -> List[str]:
    """Generates character n-grams over normalized text to handle Arabic morphological variants."""
    normalized = normalize_arabic(text)
    grams: List[str] = []
    for word in _TOKEN_RE.findall(normalized):
        if len(word) < n:
            grams.append(f"w:{word}")
            continue
        padded = f"^{word}$"
        for i in range(len(padded) - n + 1):
            grams.append(padded[i : i + n])
    return grams


def _split_into_sections(raw_text: str) -> List[Tuple[str, str]]:
    """Splits markdown/plain text into (section_title, section_body) tuples."""
    lines = raw_text.splitlines()
    sections: List[Tuple[str, List[str]]] = []
    current_title = "General"
    current_lines: List[str] = []

    for line in lines:
        match = _HEADER_RE.match(line)
        if match:
            if current_lines and "".join(current_lines).strip():
                sections.append((current_title, current_lines))
            current_title = match.group(1).strip()
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines and "".join(current_lines).strip():
        sections.append((current_title, current_lines))

    if not sections and raw_text.strip():
        return [("General", raw_text.strip())]

    return [(title, "\n".join(body_lines).strip()) for title, body_lines in sections if "\n".join(body_lines).strip()]


def _split_sentences(paragraph: str) -> List[str]:
    """Splits a paragraph into Arabic/English sentences."""
    parts = [part.strip() for part in _SENTENCE_SPLIT_RE.split(paragraph.strip()) if part.strip()]
    return parts if parts else ([paragraph.strip()] if paragraph.strip() else [])


def chunk_text(
    raw_text: str,
    *,
    max_chars: int = 550,
    overlap_chars: int = 100,
) -> List[TextChunk]:
    """Splits Arabic & English documents into overlapping sentence-aware chunks.

    Preserves markdown heading context per chunk and ensures consecutive chunks
    inside the same section carry trailing sentence overlap.
    """
    if max_chars < 100:
        raise ValueError("max_chars must be at least 100")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be >= 0 and < max_chars")

    sections = _split_into_sections(raw_text)
    chunks: List[TextChunk] = []
    cursor = 0

    for section_title, section_body in sections:
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", section_body) if p.strip()]
        sentences: List[str] = []
        for para in paragraphs:
            sentences.extend(_split_sentences(para))

        buffer: List[str] = []
        buffer_len = 0

        def flush_buffer() -> None:
            nonlocal cursor
            if not buffer:
                return
            body = " ".join(buffer).strip()
            if not body:
                return
            full_text = f"[{section_title}] {body}" if section_title != "General" else body
            start = cursor
            end = start + len(full_text)
            chunks.append(
                TextChunk(
                    chunk_index=len(chunks),
                    section=section_title,
                    text=full_text,
                    normalized_text=normalize_arabic(full_text),
                    char_start=start,
                    char_end=end,
                )
            )
            cursor = end + 1

        for sentence in sentences:
            # Hard-split unusually long single sentences cleanly at whitespace
            if len(sentence) > max_chars:
                if buffer:
                    flush_buffer()
                    buffer = []
                    buffer_len = 0
                words = sentence.split()
                piece: List[str] = []
                piece_len = 0
                for word in words:
                    if piece and piece_len + len(word) + 1 > max_chars:
                        buffer = piece
                        flush_buffer()
                        # Keep word overlap
                        overlap_words: List[str] = []
                        ov_len = 0
                        for w in reversed(piece):
                            if ov_len + len(w) + 1 > overlap_chars:
                                break
                            overlap_words.insert(0, w)
                            ov_len += len(w) + 1
                        piece = overlap_words + [word]
                        piece_len = sum(len(w) + 1 for w in piece)
                    else:
                        piece.append(word)
                        piece_len += len(word) + 1
                if piece:
                    buffer = piece
                    buffer_len = piece_len
                continue

            projected = buffer_len + (1 if buffer else 0) + len(sentence)
            if buffer and projected > max_chars:
                flush_buffer()
                # Carry trailing sentences up to overlap_chars into the next chunk
                overlap_buf: List[str] = []
                ov_len = 0
                for prev_sent in reversed(buffer):
                    if ov_len + len(prev_sent) + 1 > overlap_chars and overlap_buf:
                        break
                    overlap_buf.insert(0, prev_sent)
                    ov_len += len(prev_sent) + 1
                buffer = overlap_buf + [sentence]
                buffer_len = sum(len(s) + 1 for s in buffer)
            else:
                buffer.append(sentence)
                buffer_len = projected

        if buffer:
            flush_buffer()

    return chunks
