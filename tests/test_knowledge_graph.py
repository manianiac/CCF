"""
Unit Tests for EverOS Knowledge Graph.
Verifies directional triple insertion, adjacency indexing, multi-hop path traversal, and JSON/Markdown persistence.
"""

import pytest
from pathlib import Path
from src.memory.knowledge_graph import KnowledgeGraph


@pytest.fixture
def temp_graph(tmp_path):
    graph_file = tmp_path / "test_graph.json"
    return KnowledgeGraph(graph_file, seed_baseline=False)


def test_add_entity_and_triples(temp_graph):
    # Add triples
    added_1 = temp_graph.add_triple("Dane McKaelish", "MEMBER_OF", "The Grove", "test_dialogue")
    assert added_1 is True

    # Duplicate should return False
    added_dup = temp_graph.add_triple("Dane McKaelish", "MEMBER_OF", "The Grove", "test_dialogue")
    assert added_dup is False

    # Add second hop
    temp_graph.add_triple("The Grove", "HEADQUARTERED_IN", "Haven", "test_dialogue")

    # Verify entities
    assert "Dane McKaelish" in temp_graph.entities
    assert "The Grove" in temp_graph.entities
    assert "Haven" in temp_graph.entities


def test_multi_hop_traversal(temp_graph):
    temp_graph.add_triple("Dane McKaelish", "MEMBER_OF", "The Grove")
    temp_graph.add_triple("The Grove", "LOCATED_IN", "Haven")
    temp_graph.add_triple("High Priestess Oonagh", "LEADS", "The Grove")

    # 1-hop from Dane
    one_hop = temp_graph.query_relationships("Dane McKaelish", max_depth=1)
    targets_1 = [r["object"] for r in one_hop]
    assert "The Grove" in targets_1
    assert "Haven" not in targets_1

    # 2-hop from Dane (should reach Haven and High Priestess Oonagh via Grove)
    two_hop = temp_graph.query_relationships("Dane McKaelish", max_depth=2)
    connected_nodes = [r["subject"] for r in two_hop] + [r["object"] for r in two_hop]
    assert "Haven" in connected_nodes
    assert "High Priestess Oonagh" in connected_nodes


def test_formatted_text_output(temp_graph):
    temp_graph.add_triple("Sir Garon Ironrock", "OPERATIONS_CHAIR_OF", "Guild of the Black Sky")
    formatted = temp_graph.format_relations_as_text("Garon")
    assert "OPERATIONS_CHAIR_OF" in formatted
    assert "Guild of the Black Sky" in formatted


def test_persistence_and_reload(tmp_path):
    graph_file = tmp_path / "persisted_graph.json"
    g1 = KnowledgeGraph(graph_file, seed_baseline=False)
    g1.add_triple("Chairman Toland", "DIRECTS", "Corpus Corpus Collegium")
    g1.save()

    assert graph_file.exists()
    assert (tmp_path / "graph_overview.md").exists()

    # Reload in new instance
    g2 = KnowledgeGraph(graph_file, seed_baseline=False)
    assert len(g2.triples) == 1
    assert g2.triples[0]["subject"] == "Chairman Toland"
    assert g2.triples[0]["relation"] == "DIRECTS"
