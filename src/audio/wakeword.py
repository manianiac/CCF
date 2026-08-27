"""
Offline Wake-word Detector using openWakeWord.
Provides fast, low-latency keyword spotting for local voice triggers.
"""

import time
from pathlib import Path
from typing import List, Optional, Dict, Any
import numpy as np
from openwakeword.model import Model


class WakeWordDetector:
    def __init__(
        self,
        wake_words: Optional[List[str]] = None,
        threshold: float = 0.5,
        cooldown_sec: float = 1.5,
        custom_model_paths: Optional[List[str]] = None,
    ):
        self.threshold = threshold
        self.cooldown_sec = cooldown_sec
        self.last_trigger_time = 0.0

        # openwakeword built-ins: 'hey_jarvis', 'alexa', 'hey_mycroft', 'timer', 'weather'
        self.target_words = wake_words or ["hey_jarvis"]

        # Load openWakeWord model
        model_paths = custom_model_paths or []
        self.model = Model(
            wakeword_model_paths=model_paths,
        )
        self.active_models = list(self.model.models.keys())

    def process_frame(self, audio_frame_16k: np.ndarray) -> Optional[str]:
        """
        Process a 16-bit 16kHz audio chunk (typically 1280 samples / 80ms).
        Returns the detected wakeword name if triggered above threshold, else None.
        """
        now = time.time()
        if (now - self.last_trigger_time) < self.cooldown_sec:
            return None

        # Convert to int16 if float
        if audio_frame_16k.dtype == np.float32 or audio_frame_16k.dtype == np.float64:
            audio_int16 = (audio_frame_16k * 32767).astype(np.int16)
        else:
            audio_int16 = audio_frame_16k.astype(np.int16)

        # Feed frame to openWakeWord
        prediction = self.model.predict(audio_int16)

        # Check prediction against targets
        for model_name, score in prediction.items():
            # Check if this model is one of our target wake words (or substring match)
            is_target = any(
                target.lower() in model_name.lower() or model_name.lower() in target.lower()
                for target in self.target_words
            )
            if is_target and score >= self.threshold:
                self.last_trigger_time = now
                return model_name

        return None

    def reset(self):
        """Reset internal frame buffers."""
        self.model.reset()
