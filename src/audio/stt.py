"""
Offline Speech-to-Text (STT) Module using Faster-Whisper.
"""

from pathlib import Path
from typing import Optional, Union, List
import numpy as np
from faster_whisper import WhisperModel


class SpeechToText:
    def __init__(
        self,
        model_size: str = "base.en",
        model_dir: Optional[Union[str, Path]] = "./models/stt",
        device: str = "cpu",
        compute_type: str = "int8",
    ):
        self.model_dir = Path(model_dir) if model_dir else None
        if self.model_dir:
            self.model_dir.mkdir(parents=True, exist_ok=True)

        self.model = WhisperModel(
            model_size_or_path=model_size,
            device=device,
            compute_type=compute_type,
            download_root=str(self.model_dir) if self.model_dir else None,
            local_files_only=False,
        )

    def transcribe(self, audio_data: np.ndarray, sample_rate: int = 16000) -> str:
        """
        Transcribe floating-point audio data (normalized [-1.0, 1.0]) or int16 numpy array.
        Returns the recognized text string.
        """
        if len(audio_data) == 0:
            return ""

        # Normalize to float32 [-1.0, 1.0] if integer format
        if audio_data.dtype == np.int16:
            audio_data = audio_data.astype(np.float32) / 32768.0
        elif audio_data.dtype != np.float32:
            audio_data = audio_data.astype(np.float32)

        # Transcribe with faster-whisper
        segments, _ = self.model.transcribe(
            audio_data,
            beam_size=5,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
            language="en",
        )

        text_segments: List[str] = [segment.text.strip() for segment in segments]
        transcription = " ".join(text_segments).strip()
        return transcription
