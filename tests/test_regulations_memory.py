"""
Tests for Guild Magical Regulations memory indexing and legal statute retrieval.
"""

import pytest
from pathlib import Path
from src.memory.memory_engine import EverOSMemoryEngine


@pytest.fixture
def memory_engine():
    return EverOSMemoryEngine(store_dir="./memories")


def test_regulations_indexed(memory_engine):
    assert memory_engine.count_regulations() >= 250


def test_retrieve_necromancy_regulation(memory_engine):
    recalled = memory_engine.retrieve_relevant_memories("What are the rules under Section 1301.3 regarding custody of reanimated entities?", top_k=2)
    assert len(recalled) > 0
    assert any("1301.3" in r.content or "necromancy" in r.content.lower() for r in recalled)


def test_retrieve_dragon_or_zoning_regulation(memory_engine):
    recalled = memory_engine.retrieve_relevant_memories("What are the dragon regulations in the guild?", top_k=2)
    assert len(recalled) > 0
    assert any("dragon" in r.content.lower() for r in recalled)
