"""
Tests for EverOS Markdown-native memory engine with User-Centric Storage.
"""

import pytest
import shutil
from pathlib import Path
from src.memory.memory_engine import EverOSMemoryEngine


@pytest.fixture
def temp_memory_store(tmp_path):
    store_dir = tmp_path / "test_memories"
    engine = EverOSMemoryEngine(store_dir=str(store_dir), default_user="test_traveler")
    return engine


def test_memory_initialization(temp_memory_store):
    assert temp_memory_store.lore_dir.exists()
    assert temp_memory_store.users_dir.exists()
    assert (temp_memory_store.users_dir / "test_traveler").exists()


def test_add_and_retrieve_facts(temp_memory_store):
    temp_memory_store.add_fact("User is a software engineer")
    temp_memory_store.add_fact("User's favorite color is emerald green")

    facts = temp_memory_store.get_all_facts()
    assert "User is a software engineer" in facts
    assert "User's favorite color is emerald green" in facts

    # Test keyword search
    recalled = temp_memory_store.retrieve_relevant_memories("What is my favorite color?", top_k=2)
    assert len(recalled) > 0
    assert any("emerald green" in item.content for item in recalled)


def test_save_episode(temp_memory_store):
    ep_path = temp_memory_store.save_episode(
        user_message="I'm planning a trip to Kyoto next spring.",
        character_response="Kyoto in the spring is breathtaking with the cherry blossoms!",
        character_thought="User mentioned traveling to Japan.",
        emotion="intrigued",
        extracted_facts=["User plans to visit Kyoto in spring"],
    )

    assert ep_path.exists()
    content = ep_path.read_text(encoding="utf-8")
    assert "Kyoto" in content
    assert "cherry blossoms" in content

    # Test episodic retrieval
    recalled = temp_memory_store.retrieve_relevant_memories("Tell me about Kyoto", top_k=2)
    assert len(recalled) > 0
    assert any("Kyoto" in item.content for item in recalled)
