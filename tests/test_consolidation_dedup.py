"""
Unit tests for Master Memory Consolidation & Semantic Deduplication Engine.
"""

import pytest
from pathlib import Path
from src.memory.memory_engine import EverOSMemoryEngine


@pytest.fixture
def dedup_memory_engine(tmp_path):
    store_dir = tmp_path / "memories"
    store_dir.mkdir()
    engine = EverOSMemoryEngine(store_dir=store_dir)
    return engine


def test_user_facts_deduplication(dedup_memory_engine, tmp_path):
    user = "elspeth"
    user_dir = dedup_memory_engine.users_dir / user
    user_dir.mkdir(parents=True, exist_ok=True)
    facts_file = user_dir / "facts.md"

    # Simulate duplicated and noisy facts
    raw_facts = """# Atomic Facts Learned About Elspeth
- This mortal vessel interacts with Lil' Timmy at the Sacred Desk.
- User Identifier is elspeth.
- User's identifier is elspeth.
- User is interacting with the AI assistant, Lil' Timmy.
- Officer of the Guild of the Black Sky.
- Officer of the Guild of the Black Sky
- Elspeth believes that 'Transaction' is in the eyes of Pecune, but values Efficiency as the true virtue.
- Elspeth believes in the concept of 'Transaction' but values 'Efficiency' as the true virtue.
- Expert in Leyline metaphysics.
"""
    facts_file.write_text(raw_facts, encoding="utf-8")

    cleaned = dedup_memory_engine.deduplicate_user_facts(user)

    # Verify noisy boilerplate is removed
    for fact in cleaned:
        assert "interacts with lil" not in fact.lower()
        assert "user identifier is" not in fact.lower()

    # Verify near-duplicates are deduplicated
    officer_facts = [f for f in cleaned if "Officer of the Guild of the Black Sky" in f]
    assert len(officer_facts) == 1

    pecune_facts = [f for f in cleaned if "Pecune" in f]
    assert len(pecune_facts) == 1

    assert "Expert in Leyline metaphysics." in cleaned


def test_lore_archives_consolidation_and_pruning(dedup_memory_engine):
    # 1. Create fragmented file to test auto-merging
    frag_file = dedup_memory_engine.lore_dir / "mem_faction_blacksky_001.md"
    frag_file.write_text("# Old Fragment\nDuplicate black sky text", encoding="utf-8")

    # 2. Create blacksky file with redundant bullets and regulation lines
    bs_file = dedup_memory_engine.lore_dir / "mem_blacksky_001.md"
    bs_file.write_text("""# Guild of the Black Sky Overview
## Content
The Guild of the Black Sky is the oldest faction in Osterra.

## Discovered Lore & Field Intelligence
- Lil' Timmy acts as the undead logistics coordinator for the Guild of the Black Sky.
- Lil' Timmy acts as the undead logistics coordinator for the Guild of the Black Sky.
- Guild Regulation § 301.3 details insignia calibration forms.
- Owain Fairwind is First Aeronaut of the Guild of the Black Sky.
- The Guild of the Black Sky is a magnificent structure of order.
""", encoding="utf-8")

    stats = dedup_memory_engine.consolidate_lore_archives()

    # Fragment file should be pruned
    assert not frag_file.exists()
    assert any("mem_faction_blacksky_001.md" in m for m in stats["merged_files"])

    # Cleaned blacksky file should not contain duplicated bullets
    cleaned_bs = bs_file.read_text(encoding="utf-8")
    assert cleaned_bs.count("Lil' Timmy acts as the undead logistics coordinator") == 1
    assert "Guild Regulation § 301.3" not in cleaned_bs  # Filtered from lore


def test_master_consolidation_and_deduplicate_all(dedup_memory_engine):
    results = dedup_memory_engine.consolidate_and_deduplicate_all(use_llm=False)
    assert "cleaned_lore_files" in results
    assert "knowledge_graph_triples" in results
    assert results["knowledge_graph_triples"] > 0


def test_episode_counting_and_audit_logging(dedup_memory_engine):
    # Setup user with an episode
    dedup_memory_engine._ensure_user_storage("test_hero")
    dedup_memory_engine.set_active_user("test_hero")
    dedup_memory_engine.save_episode(
        user_message="Hello Timmy, where is Toast and Melt?",
        character_response="Toast and Melt is located in the market square!",
        character_thought="Directing visitor to the grilled cheese haven.",
        emotion="helpful",
    )

    # Verify count_total_episodes finds 1 episode
    assert dedup_memory_engine.count_total_episodes() >= 1

    # Run consolidation and check log generation
    results = dedup_memory_engine.consolidate_and_deduplicate_all(use_llm=False)
    dedup_memory_engine.log_consolidation_event(results, trigger="test_runner")

    # Check logs_dir created and contains audit files
    assert dedup_memory_engine.logs_dir.exists()
    log_files = list(dedup_memory_engine.logs_dir.glob("consolidation_*.md"))
    assert len(log_files) >= 1
    history_file = dedup_memory_engine.logs_dir / "consolidation_history.log"
    assert history_file.exists()
    assert "TEST_RUNNER" in history_file.read_text(encoding="utf-8")
