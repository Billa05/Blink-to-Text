"""
Full Pipeline Module

Chains all components:
  Raw EEG → Normalize → Classifier → Blink Detector → Morse Decoder → TTS

Supports both batch processing and real-time simulation mode.
"""

import time
import numpy as np
from typing import List, Dict, Optional, Generator
from dataclasses import dataclass, field

import torch

from src.preprocessing import SAMPLING_RATE, CHANNEL_NAMES, bandpass_filter, notch_filter
from src.classifier import (
    load_sklearn_model, load_cnn_model, load_scaler,
    create_context_samples, EEGNet1D
)
from src.blink_detector import BlinkDetector, BlinkEvent, BlinkThresholds
from src.morse_decoder import MorseDecoder
from src.text_to_speech import TTSEngine


@dataclass
class PipelineConfig:
    """Configuration for the full pipeline."""
    model_type: str = 'rf'               # 'svm', 'rf', or 'cnn'
    sampling_rate: float = SAMPLING_RATE
    realtime: bool = False                # simulate real-time pacing
    speed_factor: float = 1.0             # playback speed multiplier
    tts_enabled: bool = False
    tts_rate: int = 150
    blink_thresholds: BlinkThresholds = field(default_factory=BlinkThresholds)
    cnn_context: int = 7                  # context radius for CNN


@dataclass
class PipelineState:
    """Live state of the pipeline for UI consumption."""
    sample_index: int = 0
    timestamp_ms: float = 0.0
    eye_state: int = 0                    # 0=open, 1=closed
    current_event: Optional[str] = None
    morse_buffer: str = ''
    decoded_text: str = ''
    last_word: str = ''
    events_log: List[dict] = field(default_factory=list)


class BCIPipeline:
    """
    Complete Brain-Computer Interface pipeline.

    Usage:
        pipeline = BCIPipeline(config)
        pipeline.load_models()
        for state in pipeline.run(eeg_data, labels):
            # state contains current eye_state, decoded text, etc.
            print(state.decoded_text)
    """

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.blink_detector = BlinkDetector(
            thresholds=self.config.blink_thresholds,
            sampling_rate=self.config.sampling_rate
        )
        self.morse_decoder = MorseDecoder()
        self.tts = TTSEngine(rate=self.config.tts_rate)
        self.tts.enabled = self.config.tts_enabled
        self.scaler = None
        self.model = None
        self._model_type = self.config.model_type

    def load_models(self):
        """Load the classifier and scaler from disk."""
        self.scaler = load_scaler()
        if self._model_type == 'cnn':
            self.model = load_cnn_model('cnn_model.pt')
        elif self._model_type == 'svm':
            self.model = load_sklearn_model('svm_model.pkl')
        elif self._model_type == 'rf':
            self.model = load_sklearn_model('rf_model.pkl')
        else:
            raise ValueError(f"Unknown model type: {self._model_type}")

    def predict_sample(self, sample: np.ndarray) -> int:
        """Predict eye state for a single normalized sample (1, 14)."""
        if self._model_type == 'cnn':
            # CNN needs context — handled externally
            raise RuntimeError("Use predict_with_context for CNN")
        return int(self.model.predict(sample.reshape(1, -1))[0])

    def predict_with_context(self, context_window: np.ndarray) -> int:
        """Predict using CNN with a context window (n_channels, context_size)."""
        with torch.no_grad():
            x = torch.FloatTensor(context_window).unsqueeze(0)  # (1, ch, ctx)
            logit = self.model(x).item()
            return 1 if logit > 0.0 else 0

    def run(
        self,
        eeg_data: np.ndarray,
        true_labels: Optional[np.ndarray] = None
    ) -> Generator[PipelineState, None, None]:
        """
        Run the pipeline on EEG data, yielding state at each sample.

        Args:
            eeg_data: (n_samples, 14) raw EEG data
            true_labels: optional ground truth for evaluation

        Yields:
            PipelineState at each time step
        """
        # Normalize
        normalized = self.scaler.transform(eeg_data.astype(np.float64))
        n_samples = len(normalized)
        sample_interval_ms = 1000.0 / self.config.sampling_rate
        ctx = self.config.cnn_context

        state = PipelineState()
        self.blink_detector.reset()
        self.morse_decoder.reset()

        for i in range(n_samples):
            state.sample_index = i
            state.timestamp_ms = i * sample_interval_ms

            # ── Classify ──
            if self._model_type == 'cnn':
                if i < ctx or i >= n_samples - ctx:
                    # Not enough context at edges, use previous state
                    prediction = state.eye_state
                else:
                    window = normalized[i - ctx:i + ctx + 1].T  # (14, 2*ctx+1)
                    prediction = self.predict_with_context(window)
            else:
                prediction = self.predict_sample(normalized[i])

            state.eye_state = prediction

            # ── Blink Detection ──
            events = self.blink_detector.feed(prediction, state.timestamp_ms)
            state.current_event = None

            for event in events:
                state.current_event = event.value
                state.events_log.append({
                    'time_ms': state.timestamp_ms,
                    'event': event.value
                })

                # ── Morse Decoding ──
                result = self.morse_decoder.feed(event)
                state.decoded_text = self.morse_decoder.text
                state.morse_buffer = self.morse_decoder.buffer

                # ── TTS ──
                if event == BlinkEvent.WORD_SEP and self.tts.enabled:
                    words = state.decoded_text.strip().split()
                    if words:
                        state.last_word = words[-1]
                        self.tts.speak_word(state.last_word)

            # ── Real-time pacing ──
            if self.config.realtime:
                time.sleep(sample_interval_ms / 1000.0 / self.config.speed_factor)

            yield state

    def run_batch(self, eeg_data: np.ndarray) -> PipelineState:
        """Run the full pipeline and return the final state."""
        state = None
        for state in self.run(eeg_data):
            pass
        return state

    def run_demo(self, text: str = "HELLO") -> PipelineState:
        """
        Run a demo using synthetic blink events to spell out text.

        This bypasses the classifier and directly tests
        blink detection → morse decoding → TTS.
        """
        events = self.morse_decoder.get_morse_for_text(text)
        self.morse_decoder.reset()

        state = PipelineState()
        for event in events:
            result = self.morse_decoder.feed(event)
            state.decoded_text = self.morse_decoder.text
            state.morse_buffer = self.morse_decoder.buffer
            state.current_event = event.value
            state.events_log.append({'event': event.value})

        # Flush remaining buffer
        if self.morse_decoder.buffer:
            self.morse_decoder._decode_buffer()
            state.decoded_text = self.morse_decoder.text

        return state
