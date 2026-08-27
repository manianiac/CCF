"""
Offline Text-to-Speech (TTS) Module using Piper.
Supports fast local synthesis, multiple voices/accents, and real-time audio playback.
"""

from pathlib import Path
from typing import Optional, Union, List, Tuple
import numpy as np
import sounddevice as sd
from piper.voice import PiperVoice
from piper.config import SynthesisConfig


class TextToSpeech:
    def __init__(
        self,
        voice_name_or_path: str = "en_US-lessac-medium",
        model_dir: Optional[Union[str, Path]] = "./models/tts",
        use_cuda: bool = False,
        output_device: Optional[Union[int, str]] = None,
    ):
        self.model_dir = Path(model_dir) if model_dir else Path("./models/tts")
        self.output_device = output_device
        self.voice_name = voice_name_or_path
        self.voice: Optional[PiperVoice] = None
        self.sample_rate = 22050

        self._load_voice(voice_name_or_path)

    def _resolve_model_path(self, voice_name_or_path: str) -> Tuple[Path, Path]:
        """Resolve .onnx model and .onnx.json config file paths."""
        path = Path(voice_name_or_path)
        if path.exists() and path.suffix == ".onnx":
            model_path = path
            config_path = path.with_suffix(".onnx.json")
        else:
            model_path = self.model_dir / f"{voice_name_or_path}.onnx"
            config_path = self.model_dir / f"{voice_name_or_path}.onnx.json"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Piper model not found at {model_path}. "
                f"Please run 'python scripts/download_models.py --tts' to download offline voice models."
            )
        return model_path, config_path

    def _load_voice(self, voice_name_or_path: str):
        model_path, config_path = self._resolve_model_path(voice_name_or_path)
        self.voice = PiperVoice.load(str(model_path), str(config_path), use_cuda=False)
        self.sample_rate = self.voice.config.sample_rate

    def change_voice(self, voice_name: str):
        """Switch active character voice model."""
        self._load_voice(voice_name)
        self.voice_name = voice_name

    def synthesize_to_numpy(
        self,
        text: str,
        speed: float = 1.0,
        speaker_id: int = 0,
    ) -> Tuple[np.ndarray, int]:
        """
        Synthesize text into int16 numpy audio array and sample rate.
        """
        if not self.voice:
            raise RuntimeError("Piper voice model is not loaded.")

        syn_config = SynthesisConfig(
            speaker_id=speaker_id,
            length_scale=1.0 / max(0.2, speed),  # Piper length_scale < 1 is faster
        )

        audio_chunks = []
        for chunk in self.voice.synthesize(text, syn_config=syn_config):
            audio_chunks.append(chunk.audio_int16_array)

        if not audio_chunks:
            return np.zeros(0, dtype=np.int16), self.sample_rate

        audio_array = np.concatenate(audio_chunks)
        return audio_array, self.sample_rate

    def speak(
        self,
        text: str,
        speed: float = 1.0,
        speaker_id: int = 0,
        blocking: bool = True,
    ):
        """
        Synthesize text and play audio directly through the speaker output device.
        """
        if not text or not text.strip():
            return

        audio_array, sr = self.synthesize_to_numpy(text, speed=speed, speaker_id=speaker_id)
        if len(audio_array) == 0:
            return

        sd.play(audio_array, samplerate=sr, device=self.output_device)
        if blocking:
            sd.wait()

    def stop_playback(self):
        """Immediately stop currently playing audio."""
        sd.stop()
