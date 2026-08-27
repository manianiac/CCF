"""
Tests for Audio modules (openWakeWord detector, Piper voice loading, and audio buffers).
"""

import pytest
import numpy as np
from src.audio.wakeword import WakeWordDetector


def test_wakeword_detector_init():
    detector = WakeWordDetector(wake_words=["hey_jarvis", "alexa"])
    assert "hey_jarvis" in detector.active_models or "alexa" in detector.active_models

    # Feed dummy silent audio chunk (1280 samples of 16-bit PCM zeroes)
    dummy_frame = np.zeros(1280, dtype=np.float32)
    trigger = detector.process_frame(dummy_frame)
    # Silent frame should not trigger
    assert trigger is None
