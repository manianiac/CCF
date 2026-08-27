# Local Multi-Aspect AI Character Companion

An autonomous, 100% offline voice-driven AI character assistant designed for local hardware (Apple Silicon Mac) and Bluetooth conference speakers/microphones. Built with **Llama.cpp**, **EverOS persistent memory**, **Piper TTS** (multi-accent speech synthesis), **Faster-Whisper STT**, and **openWakeWord**.

---

## Key Features

- **100% Airgapped & Offline**: Once models are placed in `./models/`, zero internet connection is required.
- **Continuous Voice Interaction Loop**: Runs hands-free through your microphone or Bluetooth conference speaker with continuous listening and Voice Activity Detection (VAD).
- **Offline Wake-Word Detection**: Trigger responses naturally using configurable wake words (e.g. *"Hey Jarvis"*, *"Alexa"*, or character name) via openWakeWord.
- **Multi-Aspect Character State**:
  - Persona, archetype, and backstory definition in [`character.yaml`](./character.yaml).
  - Dynamic emotion/mood tracking (e.g. *intrigued*, *cheerful*, *pensive*, *warm*).
  - Internal thought reflection vs. synthesized spoken dialogue.
  - Relationship rapport level tracking.
- **EverOS Markdown-Native Memory**:
  - Transparent, editable memory store in `./memories/`.
  - Saves full episodic conversation logs in `./memories/episodes/`.
  - Extracts and maintains persistent atomic facts in `./memories/facts.md`.
  - Hybrid keyword and semantic memory recall before every response.
- **Natural Voice Synthesis with Accents**: High-performance local Piper TTS with custom speed, pitch, and accent selection (e.g., American English, British Alan, Northern English, etc.).
- **Rich Terminal UI**: Live audio status indicators, emotion badges, internal monologue viewer, and conversation transcript.

---

## Architecture Overview

```
 [ User Spoken Voice ]
         │ (Mic / Bluetooth Speaker)
         ▼
 [ openWakeWord & VAD ] ──► [ Faster-Whisper STT ]
                                    │ Transcribed Query
                                    ▼
                          [ EverOS Memory Engine ]
                           • BM25 + Semantic Search
                           • Past Episodes & Facts
                                    │
                                    ▼
                         [ Multi-Aspect Character ]
                          • Injects Mood & Rapport
                          • Builds System Prompt
                                    │
                                    ▼
                          [ Llama.cpp (Metal GPU) ]
                           • <thought>...</thought>
                           • <emotion>...</emotion>
                           • <spoken>...</spoken>
                                    │
                    ┌───────────────┴───────────────┐
                    ▼                               ▼
          [ Piper TTS Engine ]             [ EverOS Episodic Log ]
           • Multi-accent synthesis         • Markdown turn log
           • Real-time audio playback       • Atomic fact extraction
```

---

## Quick Start

### 1. Requirements
- macOS (Apple Silicon recommended for Metal GPU offloading)
- Python 3.11 or 3.12 (managed via `uv`)

### 2. Model Setup
Download offline models (Whisper STT, Piper voices, and default Llama GGUF) once:
```bash
uv run python main.py --setup
```

### 3. Audio Device Configuration (Bluetooth Conference Speaker)
To check the device IDs for your Bluetooth speaker/mic:
```bash
uv run python main.py --list-devices
```
In [`config.yaml`](./config.yaml), set `input_device` and `output_device` to your conference speaker's index (or leave as `null` for system default).

### 4. Running the Assistant

#### A. Dedicated AI & Multi-User Memory Mode (Zero Voice / Audio Overhead):
Perfect for testing and iterating on character personality, reasoning, and long-term memory in isolation:
```bash
# Starts session with an unidentified visitor (Timmy will ask who you are until you introduce yourself):
uv run python chat.py

# Or start directly linked to a specific meat-sack profile:
uv run python chat.py --user elspeth
```

#### B. Continuous Voice Mode (Hands-Free with Conference Speaker/Mic):
```bash
uv run python main.py
```
1. Say **"Hey Jarvis"** (or your configured wake-word).
2. Speak your question or statement.
3. Timmy will calculate, update his mood, respond with Piper speech, and commit the interaction to memory.

#### C. Memory Reorganization & Consolidation:
```bash
# Check memory status across all users and lore files
uv run python scripts/reorganize_memories.py --status

# Consolidate user episodes into summaries
uv run python scripts/reorganize_memories.py --consolidate

# Clean up past test conversation episodes
uv run python scripts/reorganize_memories.py --clean-episodes
```

---

## Interactive REPL Slash Commands (AI & Memory Mode)

When running `uv run python chat.py`, you can use these in-session commands:
- `/user <name>`: Switch active meat-sack profile (e.g. `/user elspeth` or `/user garon`).
- `/users`: List all registered meat-sacks and episode counts.
- `/whoami`: Check currently identified active speaker.
- `/memories` or `/facts`: View global lore archive, user facts, and recent episode logs.
- `/profile`: Inspect the active user background profile.
- `/consolidate`: Consolidate past episodes into the active user's summary.
- `/aspects` or `/mood`: View character internal state (mood, rapport level, traits).
- `/add_fact <text>`: Manually inject a learned fact into the active user's memory.
- `/clear`: Reset current session context while preserving persistent memories.
- `exit`: Quit the session.

---

## Customizing Your Character

All personality traits, backstories, voice accents, and aspects are defined in [`character.yaml`](./character.yaml):

```yaml
name: "Aria"
wake_words:
  - "hey_jarvis"
  - "aria"

voice:
  model: "en_US-lessac-medium"  # Or "en_GB-alan-medium" for British accent
  speed: 1.0

identity:
  tagline: "An insightful, warm, and observant companion"
  archetype: "Empathetic Intellectual"
  traits:
    - "Thoughtful and perceptive"
    - "Speaks concisely with a warm, conversational cadence"
    - "Remembers subtle details from past conversations"

backstory: |
  Write your character's rich history, secrets, opinions, or universe here.
```

---

## Inspecting & Editing Memory

All memories are stored as plain Markdown in `./memories/`:
- `memories/user_profile.md`: Long-term background and preferences.
- `memories/facts.md`: Atomic knowledge learned across conversations.
- `memories/episodes/episode_*.md`: Full transcripts with character internal thoughts and emotions.

You can view or edit these files anytime with any text editor or Obsidian.

---

## Running Tests

Run the test suite to verify all modules:
```bash
uv run pytest
```
