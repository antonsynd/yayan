"""Length-preserving simplified/traditional conversion (OpenCC, Apache-2.0)."""

from __future__ import annotations

from functools import lru_cache

from opencc import OpenCC


@lru_cache(maxsize=None)
def _converter(config: str) -> OpenCC:
    return OpenCC(config)


def convert(text: str, config: str) -> str:
    """Convert with an OpenCC config ("s2t", "t2s"), one output character per input one."""
    converted = _converter(config).convert(text)
    if len(converted) == len(text):
        return converted
    pairs = ((char, _converter(config).convert(char)) for char in text)
    return "".join(new if len(new) == 1 else char for char, new in pairs)
