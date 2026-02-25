"""
Text-to-Speech Module

Converts decoded text to speech using pyttsx3 (offline).
Provides word-level and sentence-level speech triggers.
"""

import threading
from typing import Optional


class TTSEngine:
    """Thread-safe text-to-speech engine using pyttsx3."""

    def __init__(self, rate: int = 150):
        self._rate = rate
        self._enabled = True
        self._lock = threading.Lock()

    @property
    def rate(self) -> int:
        return self._rate

    @rate.setter
    def rate(self, value: int):
        self._rate = max(50, min(300, value))

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool):
        self._enabled = value

    def speak(self, text: str):
        """Speak the given text. Runs in a separate thread to avoid blocking."""
        if not self._enabled or not text.strip():
            return
        thread = threading.Thread(target=self._speak_blocking, args=(text,), daemon=True)
        thread.start()

    def _speak_blocking(self, text: str):
        """Blocking speech call (run in thread)."""
        with self._lock:
            try:
                import pyttsx3
                engine = pyttsx3.init()
                engine.setProperty('rate', self._rate)
                engine.say(text)
                engine.runAndWait()
                engine.stop()
            except Exception as e:
                print(f"TTS error: {e}")

    def speak_word(self, word: str):
        """Speak a single word (called on WORD_SEP)."""
        self.speak(word)

    def speak_sentence(self, sentence: str):
        """Speak a full sentence."""
        self.speak(sentence)
