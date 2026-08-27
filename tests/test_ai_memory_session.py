"""
Tests for standalone AI Character + EverOS Memory session (No Audio).
"""

import pytest
from pathlib import Path
from src.core.text_session import AIMemorySession
from src.memory.memory_engine import EverOSMemoryEngine
from src.core.character import Character


def test_text_session_init(tmp_path):
    mem_dir = tmp_path / "memories"
    engine = EverOSMemoryEngine(store_dir=str(mem_dir), default_user="test_user")
    assert engine.lore_dir.exists()
    assert (engine.users_dir / "test_user").exists()


def test_ai_memory_commands(tmp_path):
    mem_dir = tmp_path / "memories"
    engine = EverOSMemoryEngine(store_dir=str(mem_dir), default_user="astronomer")
    char = Character("character.yaml")

    # Add fact
    engine.add_fact("User is conducting experiments in astrophysics")
    assert "User is conducting experiments in astrophysics" in engine.get_all_facts()

    # Save episode
    ep = engine.save_episode(
        user_message="I observed a pulsar today.",
        character_response="That is incredible! Which telescope did you use?",
        character_thought="User mentioned pulsar observation.",
        emotion="amazed",
    )
    assert ep.exists()

    # Query recall
    recalled = engine.retrieve_relevant_memories("Tell me about the pulsar", top_k=2)
    assert len(recalled) > 0
    assert any("pulsar" in r.content.lower() for r in recalled)
