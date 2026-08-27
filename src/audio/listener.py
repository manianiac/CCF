"""
Continuous Audio Streaming Listener.
Handles continuous mic recording, wake-word detection, voice activity detection (VAD),
and utterance segmentation for bluetooth conference speaker/mics.
"""

import time
import queue
import threading
from typing import Optional, Callable, Dict, Any
import numpy as np
import sounddevice as sd
from rich.console import Console

from src.audio.wakeword import WakeWordDetector

console = Console()


class ContinuousAudioListener:
    STATE_WAITING_WAKEWORD = "WAITING_FOR_WAKEWORD"
    STATE_ALWAYS_LISTENING = "ALWAYS_LISTENING"
    STATE_RECORDING_UTTERANCE = "RECORDING_UTTERANCE"
    STATE_MUTED_FOR_PLAYBACK = "MUTED_FOR_PLAYBACK"

    def __init__(
        self,
        wakeword_detector: Optional[WakeWordDetector] = None,
        sample_rate: int = 16000,
        input_device: Optional[int] = None,
        require_wakeword: bool = True,
        silence_timeout_sec: float = 1.2,
        energy_threshold: float = 0.015,
        max_utterance_sec: float = 30.0,
        on_wakeword_detected: Optional[Callable[[str], None]] = None,
        on_utterance_complete: Optional[Callable[[np.ndarray], None]] = None,
        on_audio_level: Optional[Callable[[float, str], None]] = None,
    ):
        self.sample_rate = sample_rate
        self.input_device = input_device
        self.require_wakeword = require_wakeword
        self.silence_timeout_sec = silence_timeout_sec
        self.energy_threshold = energy_threshold
        self.max_utterance_sec = max_utterance_sec

        self.wakeword_detector = wakeword_detector
        self.on_wakeword_detected = on_wakeword_detected
        self.on_utterance_complete = on_utterance_complete
        self.on_audio_level = on_audio_level

        # State management
        self.state = (
            self.STATE_WAITING_WAKEWORD
            if (self.require_wakeword and self.wakeword_detector)
            else self.STATE_ALWAYS_LISTENING
        )
        self.running = False
        self.stream: Optional[sd.InputStream] = None
        self.audio_queue: queue.Queue = queue.Queue()
        self.worker_thread: Optional[threading.Thread] = None

        # Buffers
        self.utterance_frames = []
        self.speech_started = False
        self.last_speech_time = 0.0
        self.recording_start_time = 0.0

        # Frame chunk size: 1280 samples = 80ms at 16kHz (ideal for openWakeWord and VAD)
        self.block_size = 1280

    def _audio_callback(self, indata, frames, time_info, status):
        """Called by sounddevice for each new audio buffer."""
        if status:
            pass
        if self.running:
            # Copy float32 single channel data
            self.audio_queue.put(indata.copy())

    def start(self):
        """Start the continuous audio stream and processing worker thread."""
        if self.running:
            return

        self.running = True
        self.audio_queue = queue.Queue()

        self.stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self.block_size,
            device=self.input_device,
            callback=self._audio_callback,
        )
        self.stream.start()

        self.worker_thread = threading.Thread(target=self._processing_loop, daemon=True)
        self.worker_thread.start()

    def stop(self):
        """Stop listening and close stream."""
        self.running = False
        if self.stream:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None

    def pause_for_playback(self):
        """Temporarily mute mic input while character is speaking."""
        self.state = self.STATE_MUTED_FOR_PLAYBACK
        # Clear any buffered frames to prevent self-triggering
        with self.audio_queue.mutex:
            self.audio_queue.queue.clear()
        if self.wakeword_detector:
            self.wakeword_detector.reset()

    def resume_listening(self):
        """Resume listening after character finishes speaking."""
        with self.audio_queue.mutex:
            self.audio_queue.queue.clear()
        if self.wakeword_detector:
            self.wakeword_detector.reset()

        self.state = (
            self.STATE_WAITING_WAKEWORD
            if (self.require_wakeword and self.wakeword_detector)
            else self.STATE_ALWAYS_LISTENING
        )
        self.utterance_frames = []
        self.speech_started = False

    def _processing_loop(self):
        while self.running:
            try:
                chunk = self.audio_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            flat_chunk = chunk.flatten()
            rms = float(np.sqrt(np.mean(flat_chunk ** 2)))

            if self.on_audio_level:
                self.on_audio_level(rms, self.state)

            if self.state == self.STATE_MUTED_FOR_PLAYBACK:
                continue

            # State 1: Waiting for wake-word
            if self.state == self.STATE_WAITING_WAKEWORD:
                if self.wakeword_detector:
                    detected = self.wakeword_detector.process_frame(flat_chunk)
                    if detected:
                        if self.on_wakeword_detected:
                            self.on_wakeword_detected(detected)
                        self._begin_recording_utterance()

            # State 2: Always listening (VAD activation without explicit wake-word)
            elif self.state == self.STATE_ALWAYS_LISTENING:
                if rms >= self.energy_threshold:
                    self._begin_recording_utterance()
                    self.utterance_frames.append(flat_chunk)
                    self.speech_started = True
                    self.last_speech_time = time.time()

            # State 3: Recording active user utterance
            elif self.state == self.STATE_RECORDING_UTTERANCE:
                self.utterance_frames.append(flat_chunk)
                now = time.time()

                if rms >= self.energy_threshold:
                    self.speech_started = True
                    self.last_speech_time = now

                # Check if speech finished (silence detected after speech started)
                if self.speech_started:
                    silence_duration = now - self.last_speech_time
                    utterance_duration = now - self.recording_start_time

                    if silence_duration >= self.silence_timeout_sec or utterance_duration >= self.max_utterance_sec:
                        self._finish_recording_utterance()
                else:
                    # Timeout if user triggered wake word but never started speaking within 5 seconds
                    if (now - self.recording_start_time) >= 5.0:
                        self.resume_listening()

    def _begin_recording_utterance(self):
        self.state = self.STATE_RECORDING_UTTERANCE
        self.utterance_frames = []
        self.speech_started = False
        self.recording_start_time = time.time()
        self.last_speech_time = time.time()

    def _finish_recording_utterance(self):
        self.state = self.STATE_MUTED_FOR_PLAYBACK
        if not self.utterance_frames:
            self.resume_listening()
            return

        combined_audio = np.concatenate(self.utterance_frames)
        self.utterance_frames = []
        self.speech_started = False

        if self.on_utterance_complete:
            self.on_utterance_complete(combined_audio)
