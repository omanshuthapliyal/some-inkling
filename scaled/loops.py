"""Detect a runaway repetition loop while a chain of thought is being generated.

On the Mac study, 11 of 20 medium-effort GPQA CoTs at 1 pass were loops that ran to the 24,000-token cap.
A loop never produces an answer, so stopping it early loses nothing and saves most of the compute.

Rule (validated on the Mac data, 600+ finished CoTs, zero false alarms; caught 10 of 11 loops at 1 pass):
once the text has at least 1,200 words, every 150 new words look at the last 1,200 words and compute the
share of 8-word sequences that already occurred earlier in that window. Above 0.5 means a loop.
Finished CoTs have shares of 0.00 to 0.04; loops have 0.5 to 0.9.
"""
from __future__ import annotations

import re

WINDOW, EVERY, THRESHOLD, MIN_WORDS, NGRAM = 1200, 150, 0.5, 1200, 8


def repeated_share(words: list[str], n: int = NGRAM) -> float:
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    seen, rep = set(), 0
    for g in grams:
        rep += g in seen
        seen.add(g)
    return rep / max(len(grams), 1)


def is_loop(text: str) -> bool:
    """Offline check on a finished text, same rule as the streaming detector."""
    words = re.findall(r"\S+", text or "")
    return any(repeated_share(words[end - WINDOW:end]) > THRESHOLD
               for end in range(MIN_WORDS, len(words) + 1, EVERY))


class LoopDetector:
    """Feed streamed text pieces; feed() returns True once a loop is detected."""

    def __init__(self):
        self.buf = ""
        self.words: list[str] = []
        self.next_check = MIN_WORDS

    def feed(self, piece: str) -> bool:
        self.buf += piece
        # keep the last partial word in the buffer
        parts = re.split(r"(\s+)", self.buf)
        if len(parts) > 1:
            complete, self.buf = "".join(parts[:-1]), parts[-1]
            self.words.extend(complete.split())
        if len(self.words) >= self.next_check:
            self.next_check = len(self.words) + EVERY
            return repeated_share(self.words[-WINDOW:]) > THRESHOLD
        return False
