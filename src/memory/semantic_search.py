"""
Hybrid Semantic Search Engine for EverOS Memory Engine.
Combines BM25 lexical ranking with sub-word character n-gram & TF-IDF dense vector cosine similarity
for high-accuracy retrieval across setting lore, regulations, and character memories without external heavy dependencies.
"""

import math
import re
from typing import List, Dict, Any, Tuple, Set, Optional


class HybridSemanticSearcher:
    """
    Provides hybrid lexical (BM25) and dense semantic vector similarity search
    with Reciprocal Rank Fusion (RRF).
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents: List[Dict[str, Any]] = []
        self.doc_tokens: List[List[str]] = []
        self.doc_ngrams: List[Dict[str, float]] = []
        self.doc_lengths: List[int] = []
        self.avg_doc_len: float = 0.0
        self.idf: Dict[str, float] = {}
        self.ngram_idf: Dict[str, float] = {}
        self.n_docs: int = 0

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """Extract lowercase alphanumeric tokens."""
        return re.findall(r"[\w\.\-]+", text.lower())

    @staticmethod
    def extract_char_ngrams(text: str, n: int = 3) -> Dict[str, float]:
        """Extract character n-grams with frequency counts for dense semantic matching."""
        clean = re.sub(r"\s+", " ", text.lower().strip())
        counts: Dict[str, float] = {}
        if len(clean) < n:
            counts[clean] = 1.0
            return counts

        for i in range(len(clean) - n + 1):
            gram = clean[i : i + n]
            counts[gram] = counts.get(gram, 0.0) + 1.0

        # Vector normalization
        norm = math.sqrt(sum(v * v for v in counts.values()))
        if norm > 0:
            for k in counts:
                counts[k] /= norm
        return counts

    def fit(self, documents: List[Dict[str, Any]], text_key: str = "content"):
        """Index a corpus of document objects."""
        self.documents = documents
        self.n_docs = len(documents)
        self.doc_tokens = []
        self.doc_ngrams = []
        self.doc_lengths = []
        df: Dict[str, int] = {}
        ngram_df: Dict[str, int] = {}

        for doc in documents:
            text = str(doc.get(text_key, ""))
            # Include title and tags if available for rich indexing
            if "title" in doc and doc["title"]:
                text = f"{doc['title']} {text}"
            if "tags" in doc and doc["tags"]:
                tags_str = " ".join(doc["tags"]) if isinstance(doc["tags"], list) else str(doc["tags"])
                text = f"{text} {tags_str}"

            tokens = self.tokenize(text)
            self.doc_tokens.append(tokens)
            self.doc_lengths.append(len(tokens))

            # Update document frequency for BM25
            unique_tokens = set(tokens)
            for t in unique_tokens:
                df[t] = df.get(t, 0) + 1

            # Update character n-grams for dense vector matching
            ngrams = self.extract_char_ngrams(text, n=3)
            self.doc_ngrams.append(ngrams)
            for gram in ngrams:
                ngram_df[gram] = ngram_df.get(gram, 0) + 1

        self.avg_doc_len = (
            float(sum(self.doc_lengths)) / float(self.n_docs) if self.n_docs > 0 else 1.0
        )

        # Compute IDF for BM25
        self.idf = {}
        for token, freq in df.items():
            self.idf[token] = math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))

        # Compute N-gram IDF for Semantic Vector matching
        self.ngram_idf = {}
        for gram, freq in ngram_df.items():
            self.ngram_idf[gram] = math.log(1.0 + float(self.n_docs) / float(freq))

    def _bm25_score(self, query_tokens: List[str], doc_idx: int) -> float:
        """Compute BM25 relevance score for a document."""
        if self.n_docs == 0:
            return 0.0
        doc_toks = self.doc_tokens[doc_idx]
        doc_len = self.doc_lengths[doc_idx]
        score = 0.0

        tok_counts: Dict[str, int] = {}
        for t in doc_toks:
            tok_counts[t] = tok_counts.get(t, 0) + 1

        for q in query_tokens:
            if q not in tok_counts:
                continue
            tf = tok_counts[q]
            idf_val = self.idf.get(q, 0.1)
            num = tf * (self.k1 + 1.0)
            denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len))
            score += idf_val * (num / denom)
        return score

    def _semantic_cosine_score(self, query_ngrams: Dict[str, float], doc_idx: int) -> float:
        """Compute cosine similarity of character n-gram vectors weighted by IDF."""
        if not query_ngrams or doc_idx >= len(self.doc_ngrams):
            return 0.0
        doc_grams = self.doc_ngrams[doc_idx]
        dot_product = 0.0

        for gram, q_val in query_ngrams.items():
            if gram in doc_grams:
                weight = self.ngram_idf.get(gram, 1.0)
                dot_product += q_val * doc_grams[gram] * weight
        return dot_product

    def search(
        self,
        query: str,
        top_k: int = 5,
        bm25_weight: float = 0.5,
        semantic_weight: float = 0.5,
    ) -> List[Tuple[Dict[str, Any], float]]:
        """
        Perform hybrid BM25 + Semantic Cosine Vector search.
        Returns top_k matching document dicts with fused confidence scores.
        """
        if not self.documents:
            return []

        query_tokens = self.tokenize(query)
        query_ngrams = self.extract_char_ngrams(query, n=3)

        bm25_scores = [self._bm25_score(query_tokens, i) for i in range(self.n_docs)]
        sem_scores = [self._semantic_cosine_score(query_ngrams, i) for i in range(self.n_docs)]

        # Max-normalize scores
        max_bm25 = max(bm25_scores) if bm25_scores and max(bm25_scores) > 0 else 1.0
        max_sem = max(sem_scores) if sem_scores and max(sem_scores) > 0 else 1.0

        combined: List[Tuple[Dict[str, Any], float]] = []
        for i in range(self.n_docs):
            norm_bm25 = bm25_scores[i] / max_bm25
            norm_sem = sem_scores[i] / max_sem
            final_score = (bm25_weight * norm_bm25) + (semantic_weight * norm_sem)
            if final_score > 0.05:
                combined.append((self.documents[i], final_score))

        combined.sort(key=lambda x: x[1], reverse=True)
        return combined[:top_k]
