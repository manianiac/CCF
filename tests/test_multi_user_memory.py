"""
Tests for EverOS Multi-User Memory Isolation, Identity Detection, and Consolidation.
"""

import json
import pytest
from unittest.mock import MagicMock
from pathlib import Path
from src.memory.memory_engine import EverOSMemoryEngine


@pytest.fixture
def multi_user_memory(tmp_path):
    store_dir = tmp_path / "test_memories"
    return EverOSMemoryEngine(store_dir=str(store_dir))


def test_starts_unidentified(multi_user_memory):
    assert multi_user_memory.current_user is None
    profile = multi_user_memory.get_user_profile()
    assert "Unidentified Mortal Vessel" in profile


def test_detect_user_in_speech(multi_user_memory):
    detected = multi_user_memory.detect_and_set_user("Greetings Timmy, I am Elspeth.")
    assert detected.lower() == "elspeth"
    assert multi_user_memory.current_user == "elspeth"

    # Profile should now reflect Elspeth
    profile = multi_user_memory.get_user_profile()
    assert "Elspeth" in profile

    # Test initial detection with title when unidentified
    multi_user_memory.set_active_user(None)
    detected_title = multi_user_memory.detect_and_set_user("Hey Timmy, this is Chairman Toland checking in.")
    assert detected_title.lower() == "toland"
    assert multi_user_memory.current_user == "toland"

    # Test explicit switch command when already identified
    switched = multi_user_memory.detect_and_set_user("/user garon")
    assert switched.lower() == "garon"
    assert multi_user_memory.current_user == "garon"


def test_multi_user_memory_isolation(multi_user_memory):
    # User 1: Elspeth
    multi_user_memory.set_active_user("elspeth")
    multi_user_memory.add_user_fact("Prefers sangria-fueled Pecunian magic")
    multi_user_memory.save_episode(
        user_message="I'm working on my battle-mage loadout.",
        character_response="A terrifying combination for the frontlines, Elspeth!",
        character_thought="Elspeth is optimizing her hybrid spec.",
        emotion="impressed",
    )

    # User 2: Garon
    multi_user_memory.set_active_user("garon")
    multi_user_memory.add_user_fact("Carries an AP3 tower shield and spear")
    multi_user_memory.save_episode(
        user_message="Holding the center line as always.",
        character_response="The solid anchor of our formation, Sir Garon!",
        character_thought="Garon is checking in.",
        emotion="dutiful",
    )

    # Verify isolation
    elspeth_facts = multi_user_memory.get_user_facts("elspeth")
    garon_facts = multi_user_memory.get_user_facts("garon")

    assert any("sangria" in f for f in elspeth_facts)
    assert not any("sangria" in f for f in garon_facts)
    assert any("tower shield" in f for f in garon_facts)
    assert not any("tower shield" in f for f in elspeth_facts)


def test_consolidation(multi_user_memory):
    multi_user_memory.set_active_user("elspeth")
    multi_user_memory.save_episode(
        user_message="Check the gacha inventory.",
        character_response="Glowstone ghost capsules are loaded!",
        character_thought="Festival preparations underway.",
        emotion="cheerful",
    )
    result = multi_user_memory.consolidate_user("elspeth")
    assert "Successfully consolidated" in result

    summary_file = multi_user_memory.users_dir / "elspeth" / "summary.md"
    assert summary_file.exists()
    assert "Glowstone ghost capsules" in summary_file.read_text(encoding="utf-8")


def test_reorganize_all(multi_user_memory):
    multi_user_memory.set_active_user("toland")
    multi_user_memory.add_user_fact("Chairman of Corpus Corpus Collegium")
    multi_user_memory.add_user_fact("Chairman of Corpus Corpus Collegium")  # Duplicate
    multi_user_memory.save_episode(
        user_message="Status on the reanimation permits?",
        character_response="All filed in duplicate, Chairman!",
        character_thought="Checking permits.",
        emotion="dutiful",
    )

    report = multi_user_memory.reorganize_all()
    assert report["users_processed"] >= 1
    assert "toland" in report["user_details"]

    facts = multi_user_memory.get_user_facts("toland")
    assert facts.count("Chairman of Corpus Corpus Collegium") == 1


def test_alias_and_negative_assertions(multi_user_memory):
    # Dane alias check
    dane_detected = multi_user_memory.detect_and_set_user("This is Dane McKaelish")
    assert dane_detected == "dane"
    assert multi_user_memory.current_user == "dane"

    # Negative assertion check (should NOT create user 'not')
    multi_user_memory.set_active_user(None)
    not_detected = multi_user_memory.detect_and_set_user("You're wrong. I'm not in Black Sky. I'm in the Grove.")
    assert not_detected != "not"


def test_auto_faction_extraction_and_lore_sync(multi_user_memory):
    multi_user_memory.set_active_user("dane")
    multi_user_memory.save_episode(
        user_message="I'm in The Grove. I live in Haven.",
        character_response="Ah, Dane McKaelish of the Grove!",
        character_thought="Registering Grove affiliation.",
        emotion="cheerful",
    )

    facts = multi_user_memory.get_user_facts("dane")
    assert any("The Grove" in f for f in facts)
    assert any("Haven" in f for f in facts)

    # Check that baseline overview has been updated
    overview_file = multi_user_memory.lore_dir / "mem_factions_all_overview.md"
    if overview_file.exists():
        text = overview_file.read_text(encoding="utf-8")
        assert "Dane" in text or "The Grove" in text


def test_locked_user_identity_and_explicit_switch(multi_user_memory):
    # 1. Unidentified state: Asking about Dane is a question, NOT an introduction
    multi_user_memory.set_active_user(None)
    assert multi_user_memory.current_user is None
    detected_anon = multi_user_memory.detect_and_set_user("Who is Dane?")
    assert detected_anon is None
    assert multi_user_memory.current_user is None

    # 2. Proper introduction as Toland
    detected_toland = multi_user_memory.detect_and_set_user("Hello Timmy, I am Chairman Toland.")
    assert detected_toland == "toland"
    assert multi_user_memory.current_user == "toland"

    # 3. Asking about Dane while identified as Toland must NOT switch identity to Dane
    detected_dane_q = multi_user_memory.detect_and_set_user("Tell me about Dane.")
    assert detected_dane_q == "toland"
    assert multi_user_memory.current_user == "toland"

    detected_garon_q = multi_user_memory.detect_and_set_user("Can you tell me what Garon is up to today?")
    assert detected_garon_q == "toland"
    assert multi_user_memory.current_user == "toland"

    # 4. Explicit command /user dane MUST switch user
    cmd_detected = multi_user_memory.detect_and_set_user("/user dane")
    assert cmd_detected == "dane"
    assert multi_user_memory.current_user == "dane"


def test_llm_distill_and_reorganize(multi_user_memory):
    multi_user_memory.set_active_user("dane")
    multi_user_memory.save_episode(
        user_message="I live in Haven and represent The Grove. Confluence is the capital of Black Sky.",
        character_response="Indexed and noted, Dane!",
        character_thought="Recording Grove and Haven.",
        emotion="enthusiastic",
    )

    # Mock LLM engine
    mock_llm = MagicMock()
    mock_llm.generate_chat_response.return_value = json.dumps({
        "user_summary": "Dane discussed his home in Haven and his Grove faction membership.",
        "user_facts": ["Dane lives in Haven", "Dane represents The Grove"],
        "world_lore_updates": [
            {
                "topic": "Haven",
                "target_file": "mem_faction_grove_001.md",
                "fact": "Haven is the primary base and capital of The Grove."
            }
        ]
    })

    result = multi_user_memory.llm_distill_and_reorganize_user("dane", mock_llm)
    assert "Successfully distilled" in result["status"]
    assert result["user_facts_added"] >= 2
    assert len(result["world_lore_transferred"]) >= 1

    # Verify world lore was appended to memories/lore/mem_faction_grove_001.md
    grove_file = multi_user_memory.lore_dir / "mem_faction_grove_001.md"
    assert grove_file.exists()
    content = grove_file.read_text(encoding="utf-8")
    assert "Haven is the primary base" in content


def test_cross_user_reciprocal_fact_sync(multi_user_memory):
    # Establish users Toland and Elspeth
    multi_user_memory._ensure_user_storage("elspeth")
    multi_user_memory.set_active_user("toland")

    # Toland mentions a fact about Elspeth in dialogue
    multi_user_memory.save_episode(
        user_message="Elspeth completed her enchanted battle-staff with Pecunian runes.",
        character_response="How marvelous, Toland! I shall index Elspeth's new ordnance!",
        character_thought="Adding note to Elspeth's dossier.",
        emotion="excited",
    )

    # Verify that Elspeth's profile received the reciprocal fact
    elspeth_facts = multi_user_memory.get_user_facts("elspeth")
    assert any("battle-staff" in f for f in elspeth_facts)

    # Verify knowledge graph connection was created
    graph_text = multi_user_memory.knowledge_graph.format_relations_as_text("Toland")
    assert "MENTIONED_FACT_ABOUT" in graph_text
    assert "Elspeth" in graph_text


def test_merge_users(multi_user_memory):
    # Setup source and target users
    multi_user_memory._ensure_user_storage("owain")
    multi_user_memory.add_user_fact("Aeronaut of Black Sky", "owain")
    
    # Create fake second user folder
    src_dir = multi_user_memory._ensure_user_storage("owain_alt")
    multi_user_memory.add_user_fact("Owner of Toast and Melt", "owain_alt")
    multi_user_memory.save_episode(
        user_message="I love grilled cheese.",
        character_response="A fine culinary choice!",
        character_thought="Logging grilled cheese.",
        emotion="pleased",
    )
    
    # Perform merge
    res = multi_user_memory.merge_users("owain_alt", "owain", use_llm=False)
    assert res["status"] == "success"
    assert not src_dir.exists()
    
    merged_facts = multi_user_memory.get_user_facts("owain")
    assert any("Aeronaut" in f for f in merged_facts)
    assert any("Toast and Melt" in f for f in merged_facts)
