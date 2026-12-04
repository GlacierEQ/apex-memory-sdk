from __future__ import annotations

import math
import re
from collections import Counter


class BM25Indexer:
    """Inverted-postings Okapi BM25 and BM25+ ranker.

    Formulation adapted from dorianbrown/rank_bm25 (Apache-2.0 License) and
    Trotman et al., *Improvements to BM25 and Language Models Examined*.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75, delta: float = 0.0) -> None:
        if (
            not math.isfinite(k1)
            or not math.isfinite(b)
            or not math.isfinite(delta)
            or k1 < 0.0
            or not 0.0 <= b <= 1.0
            or delta < 0.0
        ):
            raise ValueError("finite k1 >= 0, 0 <= b <= 1, and delta >= 0 required")
        self.k1 = k1
        self.b = b
        self.delta = delta
        self.corpus_size = 0
        self.avg_doc_len = 0.0
        self.doc_lengths: dict[str, int] = {}
        self.doc_freqs: dict[str, int] = {}
        self.term_freqs: dict[str, Counter[str]] = {}
        self.postings: dict[str, dict[str, int]] = {}

    def _tokenize(self, text: str) -> list[str]:
        clean = re.sub(r"[^\w\s]", " ", text.lower())
        return [w for w in clean.split() if len(w) > 1]

    def _remove_postings(self, doc_id: str, old_counts: Counter[str]) -> None:
        for word in old_counts:
            remaining = self.doc_freqs.get(word, 0) - 1
            if remaining > 0:
                self.doc_freqs[word] = remaining
            else:
                self.doc_freqs.pop(word, None)
            posting = self.postings.get(word)
            if posting is not None:
                posting.pop(doc_id, None)
                if not posting:
                    del self.postings[word]

    def add_document(self, doc_id: str, text: str) -> None:
        tokens = self._tokenize(text)
        length = len(tokens)
        counts = Counter(tokens)

        old_counts = self.term_freqs.get(doc_id)
        if old_counts is not None:
            self._remove_postings(doc_id, old_counts)
        else:
            self.corpus_size += 1

        self.term_freqs[doc_id] = counts
        self.doc_lengths[doc_id] = length

        for word, tf in counts.items():
            self.doc_freqs[word] = self.doc_freqs.get(word, 0) + 1
            self.postings.setdefault(word, {})[doc_id] = tf

        total_len = sum(self.doc_lengths.values())
        self.avg_doc_len = total_len / self.corpus_size if self.corpus_size > 0 else 0.0

    def remove_document(self, doc_id: str) -> bool:
        """Remove a document and all of its lexical corpus statistics."""
        counts = self.term_freqs.pop(doc_id, None)
        if counts is None:
            return False

        self.doc_lengths.pop(doc_id)
        self._remove_postings(doc_id, counts)
        self.corpus_size -= 1
        self.avg_doc_len = (
            sum(self.doc_lengths.values()) / self.corpus_size
            if self.corpus_size
            else 0.0
        )
        return True

    def score(self, query: str) -> list[tuple[str, float]]:
        q_tokens = self._tokenize(query)
        scores: dict[str, float] = {}
        avg_dl = self.avg_doc_len if self.avg_doc_len > 0.0 else 1.0

        for q in q_tokens:
            posting = self.postings.get(q)
            if not posting:
                continue
            df = self.doc_freqs.get(q, 0)
            if df <= 0:
                continue
            idf = math.log((self.corpus_size - df + 0.5) / (df + 0.5) + 1.0)
            for doc_id, tf in posting.items():
                d_len = self.doc_lengths[doc_id]
                norm = 1.0 - self.b + self.b * (d_len / avg_dl)
                tf_component = (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm) + self.delta
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * tf_component

        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))
