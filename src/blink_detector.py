"""
Blink Event Detector Module

Converts continuous binary eye state predictions (0=open, 1=closed)
into discrete blink events based on closure duration:
  - SHORT blink (150-400ms)  → DOT  (Morse '.')
  - LONG blink (400-1000ms)  → DASH (Morse '-')
  - VERY LONG (>1500ms)      → WORD_SEP (space)
  - Gap >800ms open          → LETTER_SEP
  - Closure >3000ms          → CLEAR command
  - <150ms closure           → ignored (noise/micro-blink)
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import List, Optional


class BlinkEvent(Enum):
    DOT = "DOT"
    DASH = "DASH"
    LETTER_SEP = "LETTER_SEP"
    WORD_SEP = "WORD_SEP"
    CLEAR = "CLEAR"


@dataclass
class BlinkThresholds:
    """All duration thresholds in milliseconds. Fully configurable."""
    min_blink_ms: float = 150.0       # below this = noise, ignored
    short_max_ms: float = 400.0       # 150-400ms = DOT
    long_max_ms: float = 1000.0       # 400-1000ms = DASH
    word_sep_ms: float = 1500.0       # >1500ms closure = WORD_SEP
    clear_ms: float = 3000.0          # >3000ms closure = CLEAR
    letter_gap_ms: float = 800.0      # >800ms open gap = LETTER_SEP
    debounce_ms: float = 50.0         # ignore state changes shorter than this


@dataclass
class BlinkDetector:
    """
    Stateful blink event detector.

    Feed it one prediction at a time via `feed(prediction, timestamp_ms)`.
    It tracks eye state transitions and emits events when blinks complete.
    """
    thresholds: BlinkThresholds = field(default_factory=BlinkThresholds)
    sampling_rate: float = 128.0

    # Internal state
    _current_state: int = 0                  # 0=open, 1=closed
    _state_start_ms: float = 0.0             # when current state began
    _last_event_ms: float = 0.0              # when last event was emitted
    _debounce_buffer: List = field(default_factory=list)
    _pending_events: List[BlinkEvent] = field(default_factory=list)
    _open_since_ms: float = 0.0              # start of current open period
    _letter_sep_emitted: bool = False         # avoid duplicate letter seps
    _initialized: bool = False

    def reset(self):
        """Reset detector state."""
        self._current_state = 0
        self._state_start_ms = 0.0
        self._last_event_ms = 0.0
        self._debounce_buffer = []
        self._pending_events = []
        self._open_since_ms = 0.0
        self._letter_sep_emitted = False
        self._initialized = False

    def feed(self, prediction: int, timestamp_ms: float) -> List[BlinkEvent]:
        """
        Feed a single prediction to the detector.

        Args:
            prediction: 0 (eyes open) or 1 (eyes closed)
            timestamp_ms: timestamp in milliseconds

        Returns:
            List of BlinkEvent(s) emitted at this step (usually 0 or 1)
        """
        events = []

        if not self._initialized:
            self._current_state = prediction
            self._state_start_ms = timestamp_ms
            self._open_since_ms = timestamp_ms if prediction == 0 else timestamp_ms
            self._initialized = True
            return events

        # Detect state transition
        if prediction != self._current_state:
            duration_ms = timestamp_ms - self._state_start_ms

            # Debounce: ignore very short state changes
            if duration_ms < self.thresholds.debounce_ms:
                return events

            if self._current_state == 1 and prediction == 0:
                # Transition: CLOSED → OPEN (blink ended)
                event = self._classify_closure(duration_ms)
                if event is not None:
                    events.append(event)
                    self._last_event_ms = timestamp_ms
                    self._letter_sep_emitted = False
                self._open_since_ms = timestamp_ms

            elif self._current_state == 0 and prediction == 1:
                # Transition: OPEN → CLOSED (blink starting)
                # Check if the open gap warrants a letter separator
                open_duration_ms = timestamp_ms - self._open_since_ms
                if (open_duration_ms >= self.thresholds.letter_gap_ms
                        and not self._letter_sep_emitted
                        and self._last_event_ms > 0):
                    events.append(BlinkEvent.LETTER_SEP)
                    self._letter_sep_emitted = True

            self._current_state = prediction
            self._state_start_ms = timestamp_ms

        return events

    def _classify_closure(self, duration_ms: float) -> Optional[BlinkEvent]:
        """Classify a completed eye closure by its duration."""
        t = self.thresholds

        if duration_ms < t.min_blink_ms:
            return None  # noise / micro-blink

        if duration_ms >= t.clear_ms:
            return BlinkEvent.CLEAR

        if duration_ms >= t.word_sep_ms:
            return BlinkEvent.WORD_SEP

        if duration_ms >= t.short_max_ms:
            return BlinkEvent.DASH

        return BlinkEvent.DOT

    def feed_sequence(self, predictions: List[int], start_ms: float = 0.0) -> List[BlinkEvent]:
        """
        Feed a sequence of predictions and collect all events.

        Args:
            predictions: list of 0/1 predictions
            start_ms: starting timestamp

        Returns:
            All events in order
        """
        sample_interval_ms = 1000.0 / self.sampling_rate
        all_events = []
        for i, pred in enumerate(predictions):
            ts = start_ms + i * sample_interval_ms
            events = self.feed(pred, ts)
            all_events.extend(events)
        return all_events

    def get_events_with_timestamps(
        self, predictions: List[int], start_ms: float = 0.0
    ) -> List[dict]:
        """Feed predictions and return events with their timestamps."""
        sample_interval_ms = 1000.0 / self.sampling_rate
        results = []
        for i, pred in enumerate(predictions):
            ts = start_ms + i * sample_interval_ms
            events = self.feed(pred, ts)
            for ev in events:
                results.append({'event': ev, 'timestamp_ms': ts})
        return results
