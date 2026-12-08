"""Phase 3 (Groq/local): pure-Python BM25 retrieval over data/approved_content/."""
from __future__ import annotations

import math
import re
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONTENT_DIR = ROOT / "data" / "approved_content"

DEFAULT_TOP_K = 4
DEFAULT_MIN_SCORE = 1.2

_STOPWORDS = {
    "a", "an", "and", "any", "are", "about", "at", "be", "by", "can", "do", "does",
    "for", "from", "get", "have", "how", "i", "in", "is", "it", "know", "me", "my",
    "of", "on", "or", "our", "please", "should", "tell", "the", "there", "this",
    "to", "us", "we", "what", "when", "where", "which", "who", "why", "will", "with",
    "would", "you", "your",
}


def pretty_title(filename: str) -> str:
    return re.sub(r"[_-]+", " ", filename.rsplit(".", 1)[0]).strip().title()


def stem(word: str) -> str:
    w = word.lower()
    for suffix in ("ations", "ation", "ments", "ment", "ness", "ings", "ing", "ies", "ate", "es", "s"):
        if len(w) > len(suffix) + 3 and w.endswith(suffix):
            if suffix == "ies":
                return w[:-3] + "y"
            return w[: -len(suffix)]
    if len(w) > 5 and w.endswith("e"):
        return w[:-1]
    return w


def tokenize_list(text: str) -> list[str]:
    tokens: list[str] = []
    for word in re.findall(r"[a-z0-9]+", (text or "").lower()):
        if word in _STOPWORDS or len(word) < 2:
            continue
        tokens.append(stem(word))
    return tokens


def tokenize_set(text: str) -> set[str]:
    return set(tokenize_list(text))


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    filename: str
    title: str
    heading: str
    text: str
    snippet: str


@dataclass(frozen=True)
class SearchResult:
    chunk_id: str
    filename: str
    title: str
    heading: str
    text: str
    snippet: str
    score: float

    def to_source_dict(self) -> dict[str, str]:
        return {"file": self.filename, "title": self.title, "snippet": self.snippet}


def _make_snippet(text: str, max_chars: int = 220) -> str:
    cleaned = re.sub(r"\s+", " ", re.sub(r"(?m)^\s*[-*•]\s+", "", text)).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    cut = cleaned[: max_chars - 1].rsplit(" ", 1)[0].rstrip(",;:")
    return f"{cut}…"


def _split_overlapping(text: str, max_chars: int = 420) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    if not paragraphs:
        return []
    # If there is a single long bullet block, split by lines with 1-line overlap
    if len(paragraphs) == 1 and len(paragraphs[0]) > max_chars:
        lines = [l.strip() for l in paragraphs[0].splitlines() if l.strip()]
        if len(lines) <= 1:
            return paragraphs
        chunks: list[str] = []
        i = 0
        while i < len(lines):
            buf: list[str] = []
            size = 0
            j = i
            while j < len(lines) and (not buf or size + len(lines[j]) + 1 <= max_chars):
                buf.append(lines[j])
                size += len(lines[j]) + 1
                j += 1
            chunks.append("\n".join(buf))
            if j >= len(lines):
                break
            i = max(i + 1, j - 1)  # 1-line overlap
        return chunks

    chunks = []
    i = 0
    while i < len(paragraphs):
        buf = []
        size = 0
        j = i
        while j < len(paragraphs) and (not buf or size + len(paragraphs[j]) + 2 <= max_chars):
            buf.append(paragraphs[j])
            size += len(paragraphs[j]) + 2
            j += 1
        chunks.append("\n\n".join(buf))
        if j >= len(paragraphs):
            break
        i = max(i + 1, j - 1)  # 1-paragraph overlap
    return chunks


def load_chunks(content_dir: Path = DEFAULT_CONTENT_DIR) -> tuple[list[Chunk], int]:
    """Load approved documents and split into overlapping heading/paragraph chunks."""
    if not content_dir.exists():
        return [], 0

    chunks: list[Chunk] = []
    doc_count = 0
    for path in sorted(content_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".md", ".txt"}:
            continue
        doc_count += 1
        raw = path.read_text(encoding="utf-8")
        doc_title = pretty_title(path.name)
        body_lines: list[str] = []
        for line in raw.splitlines():
            if line.startswith("# "):
                doc_title = re.sub(r"\s*\(sample[^)]*\)", "", line[2:].strip(), flags=re.I)
            elif line.lower().startswith("note: sample"):
                continue
            else:
                body_lines.append(line)

        sections: list[tuple[str, str]] = []
        current_heading = ""
        buf: list[str] = []
        for line in body_lines:
            if line.startswith("## "):
                sec_text = "\n".join(buf).strip()
                if sec_text:
                    sections.append((current_heading, sec_text))
                current_heading = line[3:].strip()
                buf = []
            else:
                buf.append(line)
        sec_text = "\n".join(buf).strip()
        if sec_text:
            sections.append((current_heading, sec_text))

        idx = 0
        for heading, sec_text in sections:
            for piece in _split_overlapping(sec_text):
                idx += 1
                full_text = f"{heading}: {piece}" if heading else piece
                chunks.append(
                    Chunk(
                        chunk_id=f"{path.stem}#{idx}",
                        filename=path.name,
                        title=doc_title,
                        heading=heading,
                        text=full_text,
                        snippet=_make_snippet(piece),
                    )
                )
    return chunks, doc_count


def _dir_signature(content_dir: Path) -> tuple[tuple[str, int, int], ...]:
    if not content_dir.exists():
        return ()
    items = []
    for p in sorted(content_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in {".md", ".txt"}:
            st = p.stat()
            items.append((p.name, st.st_mtime_ns, st.st_size))
    return tuple(items)


class ApprovedContentIndex:
    """Pure-Python Okapi BM25 index over approved content with change detection."""

    def __init__(
        self,
        content_dir: Path = DEFAULT_CONTENT_DIR,
        *,
        k1: float = 1.5,
        b: float = 0.35,
    ):
        self.content_dir = content_dir
        self.k1 = k1
        self.b = b
        self._lock = threading.Lock()
        self._signature: tuple[tuple[str, int, int], ...] | None = None
        self._chunks: list[Chunk] = []
        self._doc_count: int = 0
        self._doc_freqs: Counter[str] = Counter()
        self._term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._avgdl: float = 0.0
        self.rebuild()

    def _build_locked(self, sig: tuple[tuple[str, int, int], ...]) -> None:
        chunks, doc_count = load_chunks(self.content_dir)
        term_freqs: list[Counter[str]] = []
        doc_freqs: Counter[str] = Counter()
        doc_lengths: list[int] = []

        for ch in chunks:
            title_tokens = tokenize_list(ch.filename.replace("_", " ") + " " + ch.title)
            heading_tokens = tokenize_list(ch.heading)
            body_tokens = tokenize_list(ch.text)
            # Boost title & heading tokens gently so document/section titles rank cleanly
            combined = title_tokens * 2 + heading_tokens * 2 + body_tokens
            tf = Counter(combined)
            term_freqs.append(tf)
            doc_lengths.append(sum(tf.values()))
            for tok in tf:
                doc_freqs[tok] += 1

        self._chunks = chunks
        self._doc_count = doc_count
        self._term_freqs = term_freqs
        self._doc_freqs = doc_freqs
        self._doc_lengths = doc_lengths
        self._avgdl = (sum(doc_lengths) / len(doc_lengths)) if doc_lengths else 0.0
        self._signature = sig

    def rebuild(self) -> None:
        with self._lock:
            self._build_locked(_dir_signature(self.content_dir))

    def _ensure_fresh_locked(self) -> None:
        sig = _dir_signature(self.content_dir)
        if sig != self._signature:
            self._build_locked(sig)

    def status(self) -> dict:
        with self._lock:
            self._ensure_fresh_locked()
            return {
                "ready": bool(self._chunks),
                "documents": self._doc_count,
                "chunks": len(self._chunks),
            }

    def search(
        self,
        query: str,
        *,
        category: str = "",
        top_k: int = DEFAULT_TOP_K,
        min_score: float = DEFAULT_MIN_SCORE,
    ) -> list[SearchResult]:
        q_tokens = tokenize_list(query)
        if not q_tokens:
            return []

        low_query = query.lower()
        with self._lock:
            self._ensure_fresh_locked()
            n_docs = len(self._chunks)
            if n_docs == 0 or self._avgdl == 0:
                return []

            unique_q = list(dict.fromkeys(q_tokens))
            scored: list[SearchResult] = []
            for idx, ch in enumerate(self._chunks):
                tf_map = self._term_freqs[idx]
                dl = self._doc_lengths[idx]
                score = 0.0
                for tok in unique_q:
                    tf = tf_map.get(tok, 0)
                    if tf == 0:
                        continue
                    df = self._doc_freqs.get(tok, 0)
                    idf = max(0.8, math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0))
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                    score += idf * (tf * (self.k1 + 1.0)) / denom

                if score >= min_score:
                    if (
                        category == "service_directory"
                        and ch.filename == "service_directory.md"
                        and "chatbot" not in low_query
                        and "faq" not in low_query
                    ):
                        score += 1.5
                    scored.append(
                        SearchResult(
                            chunk_id=ch.chunk_id,
                            filename=ch.filename,
                            title=ch.title,
                            heading=ch.heading,
                            text=ch.text,
                            snippet=ch.snippet,
                            score=round(score, 4),
                        )
                    )

        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]


_default_index: ApprovedContentIndex | None = None
_index_lock = threading.Lock()


def get_index(content_dir: Path = DEFAULT_CONTENT_DIR) -> ApprovedContentIndex:
    global _default_index
    if content_dir != DEFAULT_CONTENT_DIR:
        return ApprovedContentIndex(content_dir)
    with _index_lock:
        if _default_index is None:
            _default_index = ApprovedContentIndex(content_dir)
        return _default_index
