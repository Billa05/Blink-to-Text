"""Unit tests for the Blink Event Detector."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from src.blink_detector import BlinkDetector, BlinkEvent, BlinkThresholds


def make_sequence(pattern: list[tuple[int, int]]) -> list[int]:
    """Create a prediction sequence from (value, n_samples) pairs."""
    seq = []
    for val, count in pattern:
        seq.extend([val] * count)
    return seq


class TestBlinkDetector:

    def test_dot_detection(self):
        """A 200ms closure (26 samples at 128Hz) should produce a DOT."""
        det = BlinkDetector()
        seq = make_sequence([(0, 64), (1, 26), (0, 64)])
        events = det.feed_sequence(seq)
        assert events == [BlinkEvent.DOT]

    def test_dash_detection(self):
        """A 600ms closure (77 samples) should produce a DASH."""
        det = BlinkDetector()
        seq = make_sequence([(0, 64), (1, 77), (0, 64)])
        events = det.feed_sequence(seq)
        assert events == [BlinkEvent.DASH]

    def test_word_separator(self):
        """A 2000ms closure (256 samples) should produce WORD_SEP."""
        det = BlinkDetector()
        seq = make_sequence([(0, 64), (1, 256), (0, 64)])
        events = det.feed_sequence(seq)
        assert events == [BlinkEvent.WORD_SEP]

    def test_clear_command(self):
        """A 3500ms closure (448 samples) should produce CLEAR."""
        det = BlinkDetector()
        seq = make_sequence([(0, 64), (1, 448), (0, 64)])
        events = det.feed_sequence(seq)
        assert events == [BlinkEvent.CLEAR]

    def test_noise_rejection(self):
        """A <150ms closure (10 samples = 78ms) should be ignored."""
        det = BlinkDetector()
        seq = make_sequence([(0, 64), (1, 10), (0, 64)])
        events = det.feed_sequence(seq)
        assert events == []

    def test_letter_separator(self):
        """An open gap >800ms between blinks should produce LETTER_SEP."""
        det = BlinkDetector()
        seq = make_sequence([
            (0, 64),
            (1, 26),   # DOT
            (0, 128),  # 1000ms open gap → LETTER_SEP on next blink
            (1, 26),   # DOT (triggers LETTER_SEP before it)
            (0, 64),
        ])
        events = det.feed_sequence(seq)
        assert BlinkEvent.LETTER_SEP in events
        assert events.count(BlinkEvent.DOT) == 2

    def test_dot_dash_sequence(self):
        """DOT followed by DASH with short gap (no letter sep)."""
        det = BlinkDetector()
        seq = make_sequence([
            (0, 64),
            (1, 26),   # DOT (200ms)
            (0, 26),   # short gap (200ms)
            (1, 77),   # DASH (600ms)
            (0, 64),
        ])
        events = det.feed_sequence(seq)
        assert events == [BlinkEvent.DOT, BlinkEvent.DASH]

    def test_custom_thresholds(self):
        """Custom thresholds should change classification boundaries."""
        thresh = BlinkThresholds(min_blink_ms=100, short_max_ms=300)
        det = BlinkDetector(thresholds=thresh)
        # 15 samples = 117ms, above custom min (100) but below default (150)
        seq = make_sequence([(0, 64), (1, 15), (0, 64)])
        events = det.feed_sequence(seq)
        assert events == [BlinkEvent.DOT]

    def test_reset(self):
        """Reset should clear all state."""
        det = BlinkDetector()
        det.feed_sequence(make_sequence([(0, 64), (1, 26), (0, 64)]))
        det.reset()
        assert det._initialized is False

    def test_events_with_timestamps(self):
        """get_events_with_timestamps should include timing info."""
        det = BlinkDetector()
        seq = make_sequence([(0, 64), (1, 26), (0, 64)])
        results = det.get_events_with_timestamps(seq)
        assert len(results) == 1
        assert results[0]['event'] == BlinkEvent.DOT
        assert 'timestamp_ms' in results[0]
