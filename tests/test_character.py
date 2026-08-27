"""
Tests for Character state management, prompt generation, and response parsing.
"""

import pytest
from pathlib import Path
from src.core.character import Character, CharacterResponse


def test_character_load():
    char = Character("character.yaml")
    assert "Timmy" in char.name
    assert "hey_jarvis" in char.wake_words or "timmy" in char.wake_words
    assert len(char.traits) > 0


def test_build_system_prompt():
    char = Character("character.yaml")
    prompt = char.build_system_prompt(
        recalled_memories=["The Guild created the original Anti-Corruption Potion", "City of Confluence in Nova Regnus"],
        user_profile="Name: Traveler",
    )
    assert "Timmy" in prompt
    assert "Anti-Corruption" in prompt
    assert "<thought>" in prompt
    assert "<spoken>" in prompt


def test_parse_response():
    char = Character("character.yaml")
    raw_output = """
<thought>
The traveler is asking for directions to the market in Confluence. I'll guide them with proper Black Sky courtesy.
</thought>
<emotion>cheerful</emotion>
<spoken>
Righto, traveler! Head straight past the Glowstone terraces and you'll find the market square.
</spoken>
"""
    response = char.parse_response(raw_output)
    assert "Confluence" in response.thought
    assert response.emotion == "cheerful"
    assert "Righto" in response.spoken
    assert char.current_mood == "cheerful"
