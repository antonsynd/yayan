"""Phone-error-rate evaluation of synthesized speech.

``recognize(wav_path)`` runs a universal phone recognizer; scoring lives in
:mod:`yayan.eval.scoring` and needs no third-party packages.
"""

from __future__ import annotations

import os
from functools import lru_cache

from .recognizer import PhoneRecognizer, ZipaRecognizer, load_recognizer
from .scoring import Alignment, Normalization, aggregate, align, phones, score

__all__ = [
    "Alignment",
    "Normalization",
    "PhoneRecognizer",
    "ZipaRecognizer",
    "aggregate",
    "align",
    "load_recognizer",
    "phones",
    "recognize",
    "score",
]


@lru_cache(maxsize=None)
def _default_recognizer() -> PhoneRecognizer:
    return load_recognizer()


def recognize(wav_path: str | os.PathLike) -> list[str]:
    """IPA phone tokens of an audio file, using the default recognizer."""
    return _default_recognizer().recognize(wav_path)
