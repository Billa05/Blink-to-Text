"""
Morse Code Decoder Module

Decodes streams of DOT/DASH/SEPARATOR events into text
using International Morse Code.

Special commands:
  - BACKSPACE: 8 rapid dots (........) deletes last character
  - CLEAR: very long closure (>3s) clears all text
"""

from typing import List, Optional
from src.blink_detector import BlinkEvent


# International Morse Code: dots/dashes → character
MORSE_TABLE = {
    '.-':     'A',  '-...':   'B',  '-.-.':   'C',  '-..':    'D',
    '.':      'E',  '..-.':   'F',  '--.':    'G',  '....':   'H',
    '..':     'I',  '.---':   'J',  '-.-':    'K',  '.-..':   'L',
    '--':     'M',  '-.':     'N',  '---':    'O',  '.--.':   'P',
    '--.-':   'Q',  '.-.':    'R',  '...':    'S',  '-':      'T',
    '..-':    'U',  '...-':   'V',  '.--':    'W',  '-..-':   'X',
    '-.--':   'Y',  '--..':   'Z',
    # Numbers
    '-----':  '0',  '.----':  '1',  '..---':  '2',  '...--':  '3',
    '....-':  '4',  '.....':  '5',  '-....':  '6',  '--...':  '7',
    '---..':  '8',  '----.':  '9',
    # Punctuation
    '.-.-.-': '.',  '--..--': ',',  '..--..': '?',  '.----.': "'",
    '-.-.--': '!',  '-..-.':  '/',  '-.--.':  '(',  '-.--.-': ')',
    '.-...':  '&',  '---...': ':',  '-.-.-.': ';',  '-...-':  '=',
    '.-.-.':  '+',  '-....-': '-',  '..--.-': '_',  '.-..-.': '"',
    '...-..-':'$',  '.--.-.': '@',
}

# Reverse lookup for reference
CHAR_TO_MORSE = {v: k for k, v in MORSE_TABLE.items()}

BACKSPACE_SEQUENCE = '........'  # 8 dots


class MorseDecoder:
    """
    Stateful Morse code decoder.

    Accumulates DOT/DASH events into a buffer. On LETTER_SEP,
    decodes the buffer into a character. On WORD_SEP, adds a space.
    """

    def __init__(self):
        self._buffer: str = ''          # current dot/dash accumulator
        self._decoded_text: str = ''    # full decoded output
        self._history: List[dict] = []  # log of all decoded events

    @property
    def text(self) -> str:
        return self._decoded_text

    @property
    def buffer(self) -> str:
        return self._buffer

    @property
    def history(self) -> List[dict]:
        return self._history

    def reset(self):
        """Clear all state."""
        self._buffer = ''
        self._decoded_text = ''
        self._history = []

    def feed(self, event: BlinkEvent) -> Optional[str]:
        """
        Feed a single blink event.

        Returns:
            The character/action produced, or None if just accumulating.
        """
        if event == BlinkEvent.DOT:
            self._buffer += '.'
            return None

        elif event == BlinkEvent.DASH:
            self._buffer += '-'
            return None

        elif event == BlinkEvent.LETTER_SEP:
            return self._decode_buffer()

        elif event == BlinkEvent.WORD_SEP:
            # Decode any pending buffer first, then add space
            result = ''
            if self._buffer:
                char = self._decode_buffer()
                if char:
                    result += char
            self._decoded_text += ' '
            result += ' '
            self._history.append({'action': 'WORD_SEP', 'text': self._decoded_text})
            return result

        elif event == BlinkEvent.CLEAR:
            self._buffer = ''
            self._decoded_text = ''
            self._history.append({'action': 'CLEAR', 'text': ''})
            return '[CLEAR]'

        return None

    def _decode_buffer(self) -> Optional[str]:
        """Decode the current buffer into a character."""
        if not self._buffer:
            return None

        code = self._buffer
        self._buffer = ''

        # Check for backspace command
        if code == BACKSPACE_SEQUENCE:
            if self._decoded_text:
                removed = self._decoded_text[-1]
                self._decoded_text = self._decoded_text[:-1]
                self._history.append({'action': 'BACKSPACE', 'removed': removed, 'text': self._decoded_text})
                return '[BACKSPACE]'
            return None

        # Normal Morse decode
        char = MORSE_TABLE.get(code, '?')
        self._decoded_text += char
        self._history.append({'action': 'DECODE', 'morse': code, 'char': char, 'text': self._decoded_text})
        return char

    def feed_events(self, events: List[BlinkEvent]) -> str:
        """Feed a list of events and return the final decoded text."""
        for event in events:
            self.feed(event)
        # Flush any remaining buffer
        if self._buffer:
            self._decode_buffer()
        return self._decoded_text

    def get_morse_for_text(self, text: str) -> List[BlinkEvent]:
        """Convert text to a sequence of BlinkEvents (for testing/demo)."""
        events = []
        for i, char in enumerate(text.upper()):
            if char == ' ':
                events.append(BlinkEvent.WORD_SEP)
                continue
            morse = CHAR_TO_MORSE.get(char)
            if morse is None:
                continue
            for symbol in morse:
                if symbol == '.':
                    events.append(BlinkEvent.DOT)
                elif symbol == '-':
                    events.append(BlinkEvent.DASH)
            if i < len(text) - 1 and text[i + 1] != ' ':
                events.append(BlinkEvent.LETTER_SEP)
        return events
