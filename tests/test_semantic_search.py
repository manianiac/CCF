"""
Unit Tests for Hybrid Semantic Search Engine.
Tests BM25 lexical ranking, character n-gram cosine matching, and reciprocal rank fusion.
"""

import pytest
from src.memory.semantic_search import HybridSemanticSearcher


def test_bm25_and_semantic_matching():
    searcher = HybridSemanticSearcher()
    docs = [
        {"id": "doc1", "title": "Black Sky Leadership", "content": "Sir Garon Ironrock is Operations Chair and Chairman Toland leads Research in Confluence."},
        {"id": "doc2", "title": "The Grove Faction", "content": "Dane McKaelish lives in Haven and practices herbalism under High Priestess Oonagh."},
        {"id": "doc3", "title": "Magical Regulation § 2001", "content": "Wagering and divination enchantment laws for guild spellcasters."},
    ]
    searcher.fit(docs)

    # 1. Exact keyword search
    results_garon = searcher.search("Sir Garon", top_k=2)
    assert len(results_garon) > 0
    assert results_garon[0][0]["id"] == "doc1"

    # 2. Semantic fuzzy / synonym query
    results_grove = searcher.search("Who lives in Haven?", top_k=2)
    assert len(results_grove) > 0
    assert results_grove[0][0]["id"] == "doc2"

    # 3. Regulatory intent
    results_reg = searcher.search("divination betting rules § 2001", top_k=2)
    assert len(results_reg) > 0
    assert results_reg[0][0]["id"] == "doc3"
