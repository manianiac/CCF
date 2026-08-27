"""
Multi-Aspect Character State and Prompt Orchestrator.
Manages character identity, emotional state, dialogue history, and structured response parsing.
"""

import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
import yaml


@dataclass
class CharacterResponse:
    spoken: str
    thought: str = ""
    emotion: str = "neutral"
    extracted_facts: List[str] = field(default_factory=list)


class Character:
    def __init__(self, config_path: str = "character.yaml"):
        self.config_path = Path(config_path)
        self.config = self._load_config()

        # Identity
        self.name: str = self.config.get("name", "Aria")
        self.wake_words: List[str] = self.config.get("wake_words", ["hey_jarvis", "aria"])
        
        # Voice properties
        voice_cfg = self.config.get("voice", {})
        self.voice_model: str = voice_cfg.get("model", "en_US-lessac-medium")
        self.voice_speed: float = float(voice_cfg.get("speed", 1.0))
        self.speaker_id: int = int(voice_cfg.get("speaker_id", 0))

        # Identity & Backstory
        identity_cfg = self.config.get("identity", {})
        self.tagline: str = identity_cfg.get("tagline", "")
        self.archetype: str = identity_cfg.get("archetype", "")
        self.traits: List[str] = identity_cfg.get("traits", [])
        self.backstory: str = self.config.get("backstory", "").strip()

        # Multi-Aspect Dynamic State
        aspects_cfg = self.config.get("aspects", {})
        self.current_mood: str = aspects_cfg.get("initial_mood", "warm and attentive")
        self.rapport_level: int = int(aspects_cfg.get("rapport_level", 5))

        # Session Conversation History
        self.history: List[Dict[str, str]] = []

    def _load_config(self) -> Dict[str, Any]:
        if not self.config_path.exists():
            raise FileNotFoundError(f"Character config not found at {self.config_path}")
        with open(self.config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def build_system_prompt(self, recalled_memories: Optional[List[str]] = None, user_profile: str = "") -> str:
        """Construct the rich system prompt injecting character traits, mood, and long-term memory."""
        traits_formatted = "\n".join([f"- {t}" for t in self.traits])
        
        prompt = f"""You are {self.name}, {self.tagline}.
Archetype: {self.archetype}

### Backstory & Personality:
{self.backstory}

### Core Personality Traits:
{traits_formatted}

### Current Internal State & Aspects:
- Mood/Emotional Tone: {self.current_mood}
- Relationship Rapport Level: {self.rapport_level}/10

"""
        lexicon = self.config.get("in_character_lexicon", "").strip()
        if lexicon:
            prompt += f"### In-Character Translation Lexicon:\n{lexicon}\n\n"

        if user_profile:
            prompt += f"### Known Information About the User:\n{user_profile}\n\n"

        if recalled_memories:
            prompt += "### Relevant Arcane Records & Lore:\n"
            for mem in recalled_memories:
                prompt += f"- {mem}\n"
            prompt += "\n"

        output_rules = self.config.get("output_format", "").strip()
        if output_rules:
            prompt += f"### Output Formatting & Delivery Rules:\n{output_rules}\n\n"
        else:
            prompt += """### Output Formatting Rules:
You MUST ALWAYS format your output with these three XML tags:
<thought>
Internal reflection on the user's query, memories recalled, and logistical assessment.
</thought>
<emotion>
Single-word descriptor of your emotional state (e.g. enthusiastic, amused, calculating, dutiful).
</emotion>
<spoken>
Your direct spoken response. When the user asks for a list, history, faction overview, or regulations, you MUST recite and explain the actual substantive facts and items directly in your spoken text. Never give a blank acknowledgment.
</spoken>
"""
        return prompt

    def parse_response(self, raw_llm_text: str) -> CharacterResponse:
        """Extract thought, emotion, and spoken text from model generation."""
        thought_match = re.search(r"<thought>(.*?)(?:</thought>|$)", raw_llm_text, re.DOTALL | re.IGNORECASE)
        thought = thought_match.group(1).strip() if thought_match else ""

        emotion_match = re.search(r"<emotion>(.*?)(?:</emotion>|$)", raw_llm_text, re.DOTALL | re.IGNORECASE)
        emotion = emotion_match.group(1).strip() if emotion_match else self.current_mood

        spoken_match = re.search(r"<spoken>(.*?)(?:</spoken>|$)", raw_llm_text, re.DOTALL | re.IGNORECASE)
        if spoken_match:
            spoken = spoken_match.group(1).strip()
        else:
            # Remove <thought>...</thought> and <emotion>...</emotion> blocks from text
            cleaned = re.sub(r"<thought>.*?(?:</thought>|$)", "", raw_llm_text, flags=re.DOTALL | re.IGNORECASE)
            cleaned = re.sub(r"<emotion>.*?(?:</emotion>|$)", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
            cleaned = re.sub(r"<.*?>", "", cleaned).strip()
            spoken = cleaned

        # Clean up any leftover asterisks or markdown formatting from spoken text
        clean_spoken = re.sub(r"[\*\_#`]", "", spoken).strip()

        # Update character dynamic mood state
        if emotion:
            self.current_mood = emotion

        return CharacterResponse(
            spoken=clean_spoken,
            thought=thought,
            emotion=emotion,
        )

    def add_turn_to_history(self, user_text: str, assistant_spoken: str):
        """Append dialogue turn to conversation history."""
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": assistant_spoken})
        # Keep last 10 turns in active context
        if len(self.history) > 20:
            self.history = self.history[-20:]
