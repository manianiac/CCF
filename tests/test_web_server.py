"""
Unit tests for Lil' Timmy Multi-Session Web API request handler logic.
"""

import io
import json
import pytest
from unittest.mock import MagicMock
from pathlib import Path

from src.web.server import TimmyHTTPRequestHandler, SessionManager


@pytest.fixture
def mock_session_manager(tmp_path, monkeypatch):
    (tmp_path / "lore").mkdir(parents=True)
    (tmp_path / "regulations").mkdir(parents=True)
    (tmp_path / "users").mkdir(parents=True)

    (tmp_path / "lore" / "mem_test.md").write_text("# Factions of Osterra\nOsterra has 13 major factions and guilds.", encoding="utf-8")

    char_file = tmp_path / "character.yaml"
    char_file.write_text("""
name: "Lil' Timmy"
tagline: "Logistical Skull"
traits: ["witty", "macabre"]
aspects:
  initial_mood: "cheerful"
  rapport_level: 5
output_format: |
  <thought>test thought</thought>
  <emotion>cheerful</emotion>
  <spoken>test spoken text</spoken>
""", encoding="utf-8")

    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(f"""
llm:
  model_path: "./models/llm/google_gemma-4-E2B-it-Q4_K_M.gguf"
  n_ctx: 1024
  n_gpu_layers: -1
  max_tokens: 128
memory:
  store_dir: "{tmp_path}"
  top_k_recall: 2
""", encoding="utf-8")

    # Mock LocalLLMEngine to avoid allocating Apple Silicon Metal GPU memory in unit tests
    mock_llm_inst = MagicMock()
    mock_llm_inst.generate_chat_response.return_value = "<thought>Calculating logistics</thought><emotion>cheerful</emotion><spoken>Welcome to the Sacred Desk!</spoken>"
    monkeypatch.setattr("src.web.server.LocalLLMEngine", lambda **kwargs: mock_llm_inst)

    manager = SessionManager(
        character_config_path=str(char_file),
        system_config_path=str(cfg_file),
    )
    yield manager
    if hasattr(manager, "shared_memory") and manager.shared_memory:
        manager.shared_memory.close()


def test_handler_api_status(mock_session_manager):
    handler = TimmyHTTPRequestHandler.__new__(TimmyHTTPRequestHandler)
    handler.session_manager = mock_session_manager
    handler.path = "/api/status"
    handler.headers = {"X-Session-ID": "session_alpha"}
    
    sent_data = {}
    def mock_send_json(data, status=200):
        nonlocal sent_data
        sent_data = data

    handler._send_json = mock_send_json
    handler.do_GET()

    assert sent_data["character"]["name"] == "Lil' Timmy"
    assert sent_data["session_id"] == "session_alpha"
    assert "registered_users" in sent_data


def test_handler_api_search(mock_session_manager):
    handler = TimmyHTTPRequestHandler.__new__(TimmyHTTPRequestHandler)
    handler.session_manager = mock_session_manager
    handler.path = "/api/search?q=factions"
    handler.headers = {}

    sent_data = {}
    def mock_send_json(data, status=200):
        nonlocal sent_data
        sent_data = data

    handler._send_json = mock_send_json
    handler.do_GET()

    assert "results" in sent_data
    assert len(sent_data["results"]) >= 1


def test_concurrent_session_isolation(mock_session_manager):
    # Session 1: User A
    sess_a = mock_session_manager.get_or_create_session("client_a")
    sess_a.memory.set_active_user("toland")
    sess_a.character.add_turn_to_history("Hello", "Greetings Toland")

    # Session 2: User B
    sess_b = mock_session_manager.get_or_create_session("client_b")
    sess_b.memory.set_active_user("elspeth")
    sess_b.character.add_turn_to_history("Hi Timmy", "Ah Elspeth")

    # Verify session isolation
    assert sess_a.memory.current_user == "toland"
    assert sess_b.memory.current_user == "elspeth"
    assert len(sess_a.character.history) == 2
    assert "Toland" in sess_a.character.history[1]["content"]
    assert "Elspeth" in sess_b.character.history[1]["content"]
    assert "Toland" not in sess_b.character.history[1]["content"]


def test_unidentified_user_protocol_rejection(mock_session_manager):
    sess = mock_session_manager.get_or_create_session("client_anon")
    sess.memory.set_active_user(None)
    
    # Asking a question without identifying returns Protocol 0.1 rejection
    resp = sess.process_turn("What are the factions in Osterra?")
    assert "Protocol 0.1" in resp["spoken"]
    assert resp["user"] == "unidentified"


def test_explicit_user_switch_command(mock_session_manager):
    sess = mock_session_manager.get_or_create_session("client_switch")
    sess.memory.set_active_user(None)

    # Use /user command
    resp = sess.process_turn("/user toland")
    assert resp["user"] == "toland"
    assert "Welcome, esteemed Toland" in resp["spoken"]
    assert sess.memory.current_user == "toland"
