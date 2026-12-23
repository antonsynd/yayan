"""Choosing one Middle Chinese reading for a polyphonic character.

The context signal is modern Mandarin: pypinyin reads the surrounding text, and the
candidate whose regular Mandarin reflex is closest to that reading wins. Ties (often
上 vs 去 after a voiced obstruent, which merged) go to the first rhyme-book entry.

Measured on regulated Tang verse, where metre fixes 平/仄 independently of any
dictionary: on 11,732 occurrences of 平/仄-ambiguous characters in poems not used to
build the table below, taking the first entry gives 74.5%, Mandarin alone 86.2%, and
this module (with `VERSE_TONE`) 90.3%, with 仄 recall at 76.0%. Choices between 平
readings with different rimes, checked by rhyme, were right in 232 of 284 cases
(81.7%). Not measured: 上 vs 去, other same-class contrasts, and prose.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Sequence

from pypinyin import Style, lazy_pinyin
from pypinyin.core import Pinyin

from .mandarin import regular_reflex
from .script import convert

# Characters whose usual Mandarin citation reading points to the wrong class, with the
# class preferred in >= 65% of >= 10 metrically fixed Tang verse positions. Applied only
# outside pypinyin's dictionary phrases: 校長 and 長大 are evidence for zhang3, a lone 長
# is not.
VERSE_TONE = {**dict.fromkeys("長爲看量沈教論令忘", "平"), **dict.fromkeys("觀騎", "仄")}

_PINYIN = re.compile(r"^(zh|ch|sh|[bpmfdtnlgkhjqxrzcsyw]?)(.*?)([1-5]?)$")
_VELAR = {"j": "g", "q": "k", "x": "h"}
_SIBILANT = {"j": "z", "q": "c", "x": "s"}
_RIME = {
    "in": "en", "ing": "eng", "un": "en", "ün": "en",
    "ong": "eng", "iong": "eng", "iu": "ou", "ui": "ei",
}  # fmt: skip


def _split(pinyin: str) -> tuple[str, ...]:
    return _PINYIN.match(pinyin.replace("v", "ü")).groups()


def _rime_class(final: str) -> str:
    return re.sub("^[iuü](?=.)", "", _RIME.get(final, final))


def reflex_score(predicted: str, actual: str) -> int:
    """0-6 similarity of a predicted reflex to an actual numbered-pinyin syllable."""
    (i1, f1, t1), (i2, f2, t2) = _split(predicted), _split(actual)
    score = 0
    if i1 == i2:
        score += 2
    elif any(m.get(i1, i1) == m.get(i2, i2) for m in (_VELAR, _SIBILANT)):
        score += 1
    if f1 == f2:
        score += 2
    elif _rime_class(f1) == _rime_class(f2):
        score += 1
    if not t1:  # 入聲 with a voiceless initial: Mandarin tone unpredictable
        score += 1
    elif t1 == t2:
        score += 2
    return score


@lru_cache(maxsize=4096)
def mandarin_reading(text: str) -> tuple[str, ...]:
    """Numbered pinyin per character of a run of Han characters ("" if unknown).

    pypinyin's phrase dictionary is mostly simplified (音乐, not 音樂), hence the conversion.
    """
    result = tuple(
        lazy_pinyin(
            convert(text, "t2s"),
            style=Style.TONE3,
            neutral_tone_with_five=True,
            errors=lambda run: [""] * len(run),
        )
    )
    return result if len(result) == len(text) else ("",) * len(text)


_segmenter = Pinyin()


@lru_cache(maxsize=4096)
def in_phrase(text: str) -> tuple[bool, ...]:
    """Per character: did pypinyin read it as part of a multi-character phrase?

    Uses the segmentation `lazy_pinyin` itself applies. Where this is False the reading
    is just the character's citation form and says nothing about the context.
    """
    words = _segmenter.seg(convert(text, "t2s"))
    return tuple(len(word) > 1 for word in words for _ in word)


def choose_by_mandarin(run: str, offset: int, positions: Sequence[str]) -> tuple[int, str]:
    """Pick among candidate 描述 for ``run[offset]``; return ``(index, reason)``."""
    char = run[offset]
    actual = mandarin_reading(run)[offset]
    if not actual:
        return 0, "first"
    allowed = list(range(len(positions)))
    reason = "mandarin"
    # 為 is written 爲 in the table
    preferred = VERSE_TONE.get("爲" if char == "為" else char)
    if preferred and not in_phrase(run)[offset]:
        same_class = [i for i in allowed if (positions[i][-1] == "平") == (preferred == "平")]
        if same_class:
            allowed, reason = same_class, "verse"
    scores = {i: reflex_score(regular_reflex(positions[i]), actual) for i in allowed}
    best = max(allowed, key=scores.__getitem__)
    if sum(s == scores[best] for s in scores.values()) > 1:
        reason += "-tie"
    return best, reason
