"""
Dialogue Orchestrator.
Coordinates Audio Listener -> STT -> EverOS Memory -> Llama.cpp LLM -> Character State -> Piper TTS -> Memory Commit.
"""

import time
from pathlib import Path
from typing import Optional, List, Dict, Any
import numpy as np
import yaml
from rich.console import Console

from src.memory.memory_engine import EverOSMemoryEngine
from src.core.character import Character, CharacterResponse
from src.core.llm_engine import LocalLLMEngine
from src.ui.terminal_view import TerminalView

console = Console()


class DialogueManager:
    def __init__(
        self,
        character_config_path: str = "character.yaml",
        system_config_path: str = "config.yaml",
        text_only: bool = False,
    ):
        self.character = Character(character_config_path)
        self.system_config = self._load_system_config(system_config_path)
        self.text_only = text_only

        self.view = TerminalView(self.character.name)

        # 1. Initialize Memory Engine
        mem_cfg = self.system_config.get("memory", {})
        self.memory = EverOSMemoryEngine(store_dir=mem_cfg.get("store_dir", "./memories"))

        # 2. Initialize LLM Engine
        llm_cfg = self.system_config.get("llm", {})
        self.llm = LocalLLMEngine(
            model_path=llm_cfg.get("model_path", "./models/llm/Llama-3.2-3B-Instruct.Q4_K_M.gguf"),
            n_ctx=int(llm_cfg.get("n_ctx", 4096)),
            n_gpu_layers=int(llm_cfg.get("n_gpu_layers", -1)),
            temperature=float(llm_cfg.get("temperature", 0.7)),
        )

        # 3. Initialize STT & TTS (if not running in text-only mode)
        self.stt = None
        self.tts = None
        self.wakeword = None
        self.listener = None

        if not text_only:
            from src.audio.stt import SpeechToText
            from src.audio.tts import TextToSpeech
            from src.audio.wakeword import WakeWordDetector
            from src.audio.listener import ContinuousAudioListener

            stt_cfg = self.system_config.get("stt", {})
            self.stt = SpeechToText(
                model_size=stt_cfg.get("model_size", "base.en"),
                model_dir=stt_cfg.get("model_dir", "./models/stt"),
                device=stt_cfg.get("device", "cpu"),
                compute_type=stt_cfg.get("compute_type", "int8"),
            )

            tts_cfg = self.system_config.get("tts", {})
            self.tts = TextToSpeech(
                voice_name_or_path=self.character.voice_model,
                model_dir=tts_cfg.get("model_dir", "./models/tts"),
            )

            # Wakeword Detector
            wake_cfg = self.system_config.get("wakeword", {})
            wake_enabled = wake_cfg.get("enabled", True)
            if wake_enabled:
                self.wakeword = WakeWordDetector(
                    wake_words=self.character.wake_words,
                    threshold=float(wake_cfg.get("threshold", 0.5)),
                )

            # Continuous Listener
            audio_cfg = self.system_config.get("audio", {})
            self.listener = ContinuousAudioListener(
                wakeword_detector=self.wakeword,
                sample_rate=int(audio_cfg.get("sample_rate", 16000)),
                input_device=audio_cfg.get("input_device"),
                require_wakeword=wake_enabled,
                silence_timeout_sec=float(audio_cfg.get("silence_timeout_sec", 1.2)),
                on_wakeword_detected=self._handle_wakeword,
                on_utterance_complete=self._handle_audio_utterance,
            )

    def _load_system_config(self, path_str: str) -> Dict[str, Any]:
        p = Path(path_str)
        if not p.exists():
            return {}
        with open(p, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def _handle_wakeword(self, detected_name: str):
        self.view.print_status(f"Wake word detected ('{detected_name}')! Listening to you...", style="bold green")

    def _handle_audio_utterance(self, audio_data: np.ndarray):
        """Callback when user finishes an utterance."""
        if self.stt is None:
            return

        self.view.print_status("Transcribing voice...", style="cyan")
        user_text = self.stt.transcribe(audio_data)

        if not user_text or len(user_text.strip()) < 2:
            self.view.print_status("No clear speech detected. Resuming listening...", style="dim")
            if self.listener:
                self.listener.resume_listening()
            return

        self.process_dialogue_turn(user_text)

        if self.listener:
            self.listener.resume_listening()

    def process_dialogue_turn(self, user_text: str):
        """Core conversation processing turn."""
        self.view.print_user_utterance(user_text)

        # 1. Retrieve EverOS memories
        recalled = self.memory.retrieve_relevant_memories(user_text, top_k=3)
        recalled_texts = [m.content for m in recalled]
        user_profile = self.memory.get_user_profile()

        # 2. Build system prompt
        system_prompt = self.character.build_system_prompt(
            recalled_memories=recalled_texts,
            user_profile=user_profile,
        )

        # 3. Add to history
        current_messages = self.character.history + [{"role": "user", "content": user_text}]

        self.view.print_status("Thinking...", style="magenta")

        # 4. Generate LLM response
        raw_output = self.llm.generate_chat_response(
            system_prompt=system_prompt,
            messages=current_messages,
        )

        # 5. Parse response aspects
        parsed: CharacterResponse = self.character.parse_response(raw_output)

        # 6. Display in terminal UI
        self.view.print_character_turn(
            spoken=parsed.spoken,
            thought=parsed.thought,
            emotion=parsed.emotion,
            recalled_memories=recalled_texts if recalled_texts else None,
        )

        # 7. Commit turn to character history
        self.character.add_turn_to_history(user_text, parsed.spoken)

        # 8. Consolidate to EverOS episodic memory
        self.memory.save_episode(
            user_message=user_text,
            character_response=parsed.spoken,
            character_thought=parsed.thought,
            emotion=parsed.emotion,
        )

        # 9. Voice synthesis with Piper TTS
        if self.tts and not self.text_only:
            self.view.print_status("Speaking...", style="green")
            self.tts.speak(
                parsed.spoken,
                speed=self.character.voice_speed,
                speaker_id=self.character.speaker_id,
                blocking=True,
            )

    def start_voice_loop(self):
        """Start the continuous voice assistant loop."""
        wakeword_name = self.character.wake_words[0] if self.character.wake_words else "Disabled"
        self.view.display_banner(
            character_name=self.character.name,
            tagline=self.character.tagline,
            voice_model=self.character.voice_model,
            wakeword=wakeword_name,
        )

        if self.listener:
            self.listener.start()
            self.view.print_status(f"Continuous microphone active. Say '{wakeword_name}' to speak (Ctrl+C to quit)...", style="bold yellow")
            try:
                while True:
                    time.sleep(0.5)
            except KeyboardInterrupt:
                self.view.print_status("\nStopping voice assistant...", style="red")
                self.listener.stop()

    def start_interactive_text_loop(self):
        """Start interactive terminal text loop for testing or silent operation."""
        self.view.display_banner(
            character_name=self.character.name,
            tagline=self.character.tagline,
            voice_model=self.character.voice_model,
            wakeword="[Interactive Text Mode]",
        )
        self.view.print_status("Type your message and press Enter (or 'exit' to quit):", style="bold cyan")

        while True:
            try:
                user_input = input("\nYou > ").strip()
                if not user_input:
                    continue
                if user_input.lower() in ("exit", "quit", "q"):
                    break
                self.process_dialogue_turn(user_input)
            except (KeyboardInterrupt, EOFError):
                break
