"""
Knowledge Base with TF-IDF Retrieval for CBLM.

Indexes a corpus of text passages and retrieves the most relevant ones
for a given query using TF-IDF cosine similarity.  Optionally reranks
top candidates with Normalized Compression Distance (NCD), which is
the mathematically principled compression-based similarity measure.

Architecture
------------
    1.  Load text files -> chunk into ~512-char passages with overlap
    2.  Build inverted index: term -> list of passage indices
    3.  Compute IDF for each term: log(N / df(term))
    4.  For each passage, compute sparse TF-IDF vector
    5.  At query time: TF-IDF vector of query, cosine similarity vs all passages
    6.  Optional: NCD reranking of top-k candidates

Usage
-----
    kb = KnowledgeBase(chunk_size=512, chunk_overlap=128)
    kb.add_file("data/alice.txt")
    kb.add_file("data/sherlock.txt")
    kb.build_index()

    results = kb.retrieve("Who is Alice?", top_k=5)
    for passage, score in zip(results.passages, results.scores):
        print(f"  [{score:.3f}] {passage.text[:80]}...")
"""

from __future__ import annotations

import math
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from src.cblm.corpus import _strip_gutenberg


# ===================================================================
#  Stopwords (common English words to exclude from TF-IDF)
# ===================================================================

STOPWORDS = frozenset({
    "the", "and", "was", "for", "that", "with", "his", "her", "had",
    "not", "but", "have", "from", "this", "they", "she", "him", "are",
    "were", "been", "has", "its", "who", "all", "one", "out", "you",
    "which", "their", "said", "what", "each", "will", "other", "about",
    "than", "them", "then", "would", "could", "into", "more", "some",
    "very", "when", "come", "upon", "only", "just", "over", "such",
    "after", "also", "most", "made", "did", "being", "before", "where",
    "those", "own", "back", "how", "our", "may", "down", "too", "any",
    "now", "way", "these", "your", "like", "there", "here", "because",
    "every", "does", "got", "can", "much", "well", "through", "while",
    "still", "between", "never", "should", "many", "know", "might",
    "again", "think", "say", "even", "two", "first", "must", "under",
    "off", "something", "went", "little", "right", "look", "day",
    "see", "make", "long", "great", "old", "good", "man", "though",
    "away", "yet", "shall", "without", "nothing", "take", "let",
    "put", "another", "no", "so", "or", "if", "be", "it", "he",
    "as", "at", "by", "we", "an", "is", "my", "on", "do", "to",
    "in", "of", "up", "me",
})


# ===================================================================
#  Data Classes
# ===================================================================

@dataclass
class Passage:
    """A retrievable text passage."""
    text: str
    source: str           # which file it came from
    index: int            # passage index within source
    tfidf: dict[str, float] = field(default_factory=dict, repr=False)


@dataclass
class RetrievalResult:
    """Result from a retrieval query."""
    passages: list[Passage]
    scores: list[float]
    query_terms: list[str]
    retrieval_time: float


# ===================================================================
#  Knowledge Base
# ===================================================================

class KnowledgeBase:
    """
    Knowledge base with TF-IDF passage retrieval.

    Parameters
    ----------
    chunk_size : int
        Target size of each passage in characters.
    chunk_overlap : int
        Overlap between consecutive passages.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 128,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.passages: list[Passage] = []
        self.idf: dict[str, float] = {}
        self.doc_freq: dict[str, int] = {}
        self._indexed = False

    # ───────────────────────────────────────────────────────────
    #  Loading
    # ───────────────────────────────────────────────────────────

    def add_text(self, text: str, source: str = "unknown") -> int:
        """
        Chunk text into passages and add to the knowledge base.

        Returns number of passages added.
        """
        chunks = self._chunk_text(text)
        n_before = len(self.passages)
        for i, chunk in enumerate(chunks):
            self.passages.append(Passage(
                text=chunk,
                source=source,
                index=i,
            ))
        self._indexed = False
        return len(chunks)

    def add_file(
        self,
        path: str,
        strip_gutenberg: bool = True,
        max_chars: int | None = None,
    ) -> int:
        """
        Load a text file and add its passages.

        Returns number of passages added.
        """
        name = os.path.splitext(os.path.basename(path))[0]
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
        if strip_gutenberg:
            text = _strip_gutenberg(text)
        if max_chars is not None:
            text = text[:max_chars]
        return self.add_text(text, source=name)

    def _chunk_text(self, text: str) -> list[str]:
        """Split text into overlapping chunks, breaking at sentence boundaries."""
        chunks = []
        start = 0
        text_len = len(text)

        while start < text_len:
            end = min(start + self.chunk_size, text_len)

            # Try to break at a sentence boundary (. ! ?)
            if end < text_len:
                search_start = max(start + self.chunk_size // 2, start + 1)
                for i in range(end, search_start, -1):
                    if text[i - 1] in ".!?\n":
                        end = i
                        break

            chunk = text[start:end].strip()
            if len(chunk) >= 50:  # skip very short chunks
                chunks.append(chunk)

            # Advance: ensure we always move forward
            next_start = end - self.chunk_overlap
            if next_start <= start:
                next_start = end  # prevent infinite loop
            start = next_start

        return chunks

    # ───────────────────────────────────────────────────────────
    #  Indexing
    # ───────────────────────────────────────────────────────────

    def build_index(self, verbose: int = 0) -> None:
        """Compute IDF and TF-IDF vectors for all passages."""
        n = len(self.passages)
        if n == 0:
            self._indexed = True
            return

        if verbose >= 1:
            print(f"  KnowledgeBase: indexing {n} passages...")

        # Count document frequency
        self.doc_freq = {}
        for passage in self.passages:
            terms = set(self._tokenize(passage.text))
            for term in terms:
                self.doc_freq[term] = self.doc_freq.get(term, 0) + 1

        # Compute IDF
        self.idf = {}
        for term, df in self.doc_freq.items():
            self.idf[term] = math.log(n / df)

        # Compute TF-IDF for each passage
        for passage in self.passages:
            terms = self._tokenize(passage.text)
            passage.tfidf = self._compute_tfidf(terms)

        self._indexed = True

        if verbose >= 1:
            print(f"  Vocabulary: {len(self.idf)} terms")
            print(f"  Indexed {n} passages")

    def _compute_tfidf(self, terms: list[str]) -> dict[str, float]:
        """Compute sparse TF-IDF vector for a list of terms."""
        if not terms:
            return {}
        tf = Counter(terms)
        total = len(terms)
        vector = {}
        for term, count in tf.items():
            if term in self.idf:
                vector[term] = (count / total) * self.idf[term]
        return vector

    # ───────────────────────────────────────────────────────────
    #  Retrieval
    # ───────────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> RetrievalResult:
        """
        Retrieve the top-k most relevant passages for a query.

        Uses TF-IDF cosine similarity.
        """
        if not self._indexed:
            self.build_index()

        t0 = time.time()
        query_terms = self._tokenize(query)
        if not query_terms:
            return RetrievalResult(
                passages=[], scores=[], query_terms=[],
                retrieval_time=time.time() - t0,
            )

        query_vec = self._compute_tfidf(query_terms)
        if not query_vec:
            return RetrievalResult(
                passages=[], scores=[], query_terms=query_terms,
                retrieval_time=time.time() - t0,
            )

        # Compute cosine similarity with all passages
        scored = []
        query_norm = math.sqrt(sum(v * v for v in query_vec.values()))
        if query_norm == 0:
            return RetrievalResult(
                passages=[], scores=[], query_terms=query_terms,
                retrieval_time=time.time() - t0,
            )

        for passage in self.passages:
            score = self._cosine_similarity(query_vec, query_norm, passage.tfidf)
            if score > 0:
                scored.append((passage, score))

        # Sort by score descending
        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[:top_k]

        return RetrievalResult(
            passages=[p for p, s in top],
            scores=[s for p, s in top],
            query_terms=query_terms,
            retrieval_time=time.time() - t0,
        )

    def retrieve_ncd(
        self,
        query: str,
        top_k: int = 5,
        candidates: int = 20,
    ) -> RetrievalResult:
        """
        Two-stage retrieval: TF-IDF for candidates, NCD reranking.

        Uses Normalized Compression Distance — the mathematically
        principled similarity measure from Kolmogorov complexity:

            NCD(x, y) = (C(xy) - min(C(x), C(y))) / max(C(x), C(y))

        where C is the compressed size (approximated by LZ77).
        """
        from src.cblm.compression import lz77_compressed_size

        t0 = time.time()

        # Stage 1: TF-IDF candidates
        tfidf_result = self.retrieve(query, top_k=candidates)
        if not tfidf_result.passages:
            return tfidf_result

        # Stage 2: NCD reranking
        query_bytes = list(query.encode("utf-8"))
        cq = lz77_compressed_size(query_bytes, window_size=2048)

        scored = []
        for passage in tfidf_result.passages:
            passage_bytes = list(passage.text.encode("utf-8"))
            cp = lz77_compressed_size(passage_bytes, window_size=2048)
            cqp = lz77_compressed_size(query_bytes + passage_bytes, window_size=2048)
            ncd = (cqp - min(cq, cp)) / max(cq, cp) if max(cq, cp) > 0 else 1.0
            # Lower NCD = more similar, so we negate for sorting
            scored.append((passage, 1.0 - ncd))

        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[:top_k]

        return RetrievalResult(
            passages=[p for p, s in top],
            scores=[s for p, s in top],
            query_terms=tfidf_result.query_terms,
            retrieval_time=time.time() - t0,
        )

    # ───────────────────────────────────────────────────────────
    #  Helpers
    # ───────────────────────────────────────────────────────────

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Simple tokenization: lowercase words >= 3 chars, no stopwords."""
        words = re.findall(r"[a-zA-Z]{3,}", text.lower())
        return [w for w in words if w not in STOPWORDS]

    @staticmethod
    def _cosine_similarity(
        query_vec: dict[str, float],
        query_norm: float,
        doc_vec: dict[str, float],
    ) -> float:
        """Cosine similarity between query vector (with precomputed norm) and doc vector."""
        if not doc_vec:
            return 0.0

        # Dot product on shared keys
        dot = 0.0
        for term, qval in query_vec.items():
            if term in doc_vec:
                dot += qval * doc_vec[term]

        if dot == 0:
            return 0.0

        doc_norm = math.sqrt(sum(v * v for v in doc_vec.values()))
        if doc_norm == 0:
            return 0.0

        return dot / (query_norm * doc_norm)

    # ───────────────────────────────────────────────────────────
    #  Info
    # ───────────────────────────────────────────────────────────

    @property
    def n_passages(self) -> int:
        return len(self.passages)

    @property
    def n_terms(self) -> int:
        return len(self.idf)

    def total_chars(self) -> int:
        return sum(len(p.text) for p in self.passages)

    def sources(self) -> list[str]:
        """Return unique source names."""
        return sorted(set(p.source for p in self.passages))

    def summary(self) -> str:
        sources = self.sources()
        return (
            f"KnowledgeBase: {self.n_passages} passages, "
            f"{self.total_chars():,} chars, "
            f"{len(sources)} sources, "
            f"{self.n_terms} terms"
        )
