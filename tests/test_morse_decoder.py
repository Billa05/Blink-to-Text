"""Unit tests for the Morse Code Decoder."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from src.morse_decoder import MorseDecoder, MORSE_TABLE, CHAR_TO_MORSE
from src.blink_detector import BlinkEvent


class TestMorseDecoder:

    def test_single_letter_e(self):
        """E = single dot."""
        dec = MorseDecoder()
        dec.feed(BlinkEvent.DOT)
        dec.feed(BlinkEvent.LETTER_SEP)
        assert dec.text == 'E'

    def test_single_letter_t(self):
        """T = single dash."""
        dec = MorseDecoder()
        dec.feed(BlinkEvent.DASH)
        dec.feed(BlinkEvent.LETTER_SEP)
        assert dec.text == 'T'

    def test_hello(self):
        """Decode 'HELLO' from events."""
        dec = MorseDecoder()
        events = dec.get_morse_for_text('HELLO')
        result = dec.feed_events(events)
        assert result == 'HELLO'

    def test_sos(self):
        """Decode 'SOS'."""
        dec = MorseDecoder()
        events = dec.get_morse_for_text('SOS')
        result = dec.feed_events(events)
        assert result == 'SOS'

    def test_word_separator(self):
        """WORD_SEP should add a space."""
        dec = MorseDecoder()
        events = dec.get_morse_for_text('HI THERE')
        result = dec.feed_events(events)
        assert result == 'HI THERE'

    def test_numbers(self):
        """Numbers should decode correctly."""
        dec = MorseDecoder()
        events = dec.get_morse_for_text('123')
        result = dec.feed_events(events)
        assert result == '123'

    def test_backspace(self):
        """8 dots followed by LETTER_SEP = backspace."""
        dec = MorseDecoder()
        # Type 'AB'
        dec.feed(BlinkEvent.DOT); dec.feed(BlinkEvent.DASH)  # A
        dec.feed(BlinkEvent.LETTER_SEP)
        dec.feed(BlinkEvent.DASH); dec.feed(BlinkEvent.DOT)  # B
        dec.feed(BlinkEvent.DOT); dec.feed(BlinkEvent.DOT)
        dec.feed(BlinkEvent.LETTER_SEP)
        assert dec.text == 'AB'
        # Backspace
        for _ in range(8):
            dec.feed(BlinkEvent.DOT)
        dec.feed(BlinkEvent.LETTER_SEP)
        assert dec.text == 'A'

    def test_clear(self):
        """CLEAR event should reset all text."""
        dec = MorseDecoder()
        dec.feed_events(dec.get_morse_for_text('HI'))
        assert dec.text == 'HI'
        dec.feed(BlinkEvent.CLEAR)
        assert dec.text == ''

    def test_unknown_sequence(self):
        """Unknown Morse sequence should produce '?'."""
        dec = MorseDecoder()
        for _ in range(6):
            dec.feed(BlinkEvent.DOT)
        dec.feed(BlinkEvent.LETTER_SEP)
        assert dec.text == '?'

    def test_all_letters(self):
        """Every letter A-Z should round-trip correctly."""
        for char in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ':
            dec = MorseDecoder()
            events = dec.get_morse_for_text(char)
            result = dec.feed_events(events)
            assert result == char, f"Failed for {char}"

    def test_all_digits(self):
        """Every digit 0-9 should round-trip correctly."""
        for char in '0123456789':
            dec = MorseDecoder()
            events = dec.get_morse_for_text(char)
            result = dec.feed_events(events)
            assert result == char, f"Failed for {char}"

    def test_buffer_property(self):
        """Buffer should show accumulated dots/dashes."""
        dec = MorseDecoder()
        dec.feed(BlinkEvent.DOT)
        assert dec.buffer == '.'
        dec.feed(BlinkEvent.DASH)
        assert dec.buffer == '.-'
        dec.feed(BlinkEvent.LETTER_SEP)
        assert dec.buffer == ''

    def test_history(self):
        """History should log all decode events."""
        dec = MorseDecoder()
        dec.feed(BlinkEvent.DOT)
        dec.feed(BlinkEvent.LETTER_SEP)
        assert len(dec.history) == 1
        assert dec.history[0]['char'] == 'E'

    def test_reset(self):
        """Reset should clear text, buffer, and history."""
        dec = MorseDecoder()
        dec.feed_events(dec.get_morse_for_text('HI'))
        dec.reset()
        assert dec.text == ''
        assert dec.buffer == ''
        assert dec.history == []

    def test_morse_table_completeness(self):
        """Morse table should have all 26 letters and 10 digits."""
        chars_in_table = set(MORSE_TABLE.values())
        for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ':
            assert c in chars_in_table, f"Missing letter: {c}"
        for d in '0123456789':
            assert d in chars_in_table, f"Missing digit: {d}"

    def test_get_morse_for_text(self):
        """get_morse_for_text should produce valid event sequences."""
        dec = MorseDecoder()
        events = dec.get_morse_for_text('A')
        assert BlinkEvent.DOT in events
        assert BlinkEvent.DASH in events
