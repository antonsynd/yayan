"""Chinese text -> Middle Chinese IPA, one record per input character."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Iterable, Mapping, Sequence

from tshet_uinh import 資料 as _data

from .polyphones import choose_by_mandarin
from .reconstructions import DEFAULT_SYSTEM, SYSTEMS, baxter, derive, parse_position
from .script import convert
from .tones import DEFAULT_CONVENTION, contour
from .variants import VARIANTS

MINOR, MAJOR = "|", "‖"
_MINOR_PUNCT = set("，、；：,;:—–…‥（）()")
_MAJOR_PUNCT = set("。！？.!?｡\n")


@dataclass(frozen=True)
class Reading:
    """One Middle Chinese reading of a character."""

    ipa: str  # segments only, tokenizable with yayan.ipa.tokenize_ipa
    tone: str  # 平, 上, 去 or 入
    position: str  # 音韻地位 (描述) the IPA was derived from, e.g. 端一東平
    notation: str  # the reconstruction's own spelling, before clean-up
    baxter: str  # Baxter's transcription of the same position
    voicing: str  # 全清, 次清, 全濁 or 次濁
    fanqie: str | None  # 反切; None if the source has none
    gloss: str  # rhyme-book gloss ("" for a reading supplied by the caller)


@dataclass(frozen=True)
class Syllable:
    """Result for one input character.

    kind: "han" (has readings), "unknown" (Chinese character without data),
    "punct" (`pause` is "|", "‖", or None for quotes, title marks etc.) or "other" (passed through).
    """

    char: str
    kind: str
    candidates: tuple[Reading, ...] = ()
    chosen: int | None = None  # index into candidates
    reason: str | None = None  # only, mandarin, mandarin-tie, verse, verse-tie, first, override
    headword: str | None = None  # rhyme-book form looked up, when it differs from `char`
    pause: str | None = None

    @property
    def reading(self) -> Reading | None:
        return None if self.chosen is None else self.candidates[self.chosen]


# (text, index, candidates) -> index of the reading to use, or None for the default choice
Chooser = Callable[[str, int, Sequence[Reading]], "int | None"]


def is_han(char: str) -> bool:
    cp = ord(char)
    return (
        char == "〇"
        or 0x3400 <= cp <= 0x4DBF
        or 0x4E00 <= cp <= 0x9FFF
        or 0xF900 <= cp <= 0xFAFF
        or 0x20000 <= cp <= 0x3FFFF
    )


def headword(char: str) -> str:
    """The form under which `char` is looked up in the rhyme book."""
    char = unicodedata.normalize("NFC", char)
    return VARIANTS.get(char, char)


def _make_reading(position: str, system: str, fanqie: str | None = None, gloss: str = ""):
    parsed = parse_position(position)
    ipa, notation = derive(parsed.描述, system)
    return Reading(
        ipa=ipa,
        tone=parsed.聲,
        position=parsed.描述,
        notation=notation,
        baxter=baxter(parsed),
        voicing=parsed.清濁,
        fanqie=fanqie,
        gloss=gloss,
    )


@lru_cache(maxsize=8192)
def _readings(head: str, system: str) -> tuple[Reading, ...]:
    entries: dict[str, Reading] = {}
    for entry in _data.query字頭(head):
        position = entry.音韻地位.描述
        if position not in entries:
            entries[position] = _make_reading(position, system, entry.反切, entry.釋義)
    return tuple(entries.values())


def readings(char: str, system: str = DEFAULT_SYSTEM) -> tuple[Reading, ...]:
    """All readings of a character, in rhyme-book order (empty if there is no data)."""
    if system not in SYSTEMS:
        raise ValueError(f"unknown system {system!r}; available: {', '.join(SYSTEMS)}")
    return _readings(headword(char), system)


def _apply_override(value: str, candidates: tuple[Reading, ...], system: str):
    for i, reading in enumerate(candidates):
        if value in (reading.position, reading.baxter):
            return candidates, i
    try:
        extra = _make_reading(value, system)
    except ValueError as error:
        options = ", ".join(f"{r.position}={r.baxter}" for r in candidates) or "none"
        raise ValueError(
            f"override {value!r} is neither a candidate ({options}) nor a valid 音韻地位"
        ) from error
    return (*candidates, extra), len(candidates)


def to_ipa(
    text: str,
    system: str = DEFAULT_SYSTEM,
    *,
    overrides: Mapping[int | str, str] | None = None,
    choose: Chooser | None = None,
    simplified: bool = False,
) -> list[Syllable]:
    """Read `text` in Middle Chinese; returns exactly one `Syllable` per character.

    overrides: fixes readings. Keys are character indices or characters (an index beats
        a character); values are a candidate's `position` or `baxter` string, or any
        valid 描述, which also supplies readings for characters without data.
    choose: hook called for every character with more than one candidate; return an
        index, or None to keep the default choice.
    simplified: convert simplified input to traditional with OpenCC before lookup.
    """
    if system not in SYSTEMS:
        raise ValueError(f"unknown system {system!r}; available: {', '.join(SYSTEMS)}")
    overrides = overrides or {}
    source = convert(text, "s2t") if simplified else text
    result: list[Syllable] = []
    run, run_start, run_end = "", 0, 0

    for i, (char, lookup) in enumerate(zip(text, source)):
        if not is_han(char):
            pause = MAJOR if char in _MAJOR_PUNCT else MINOR if char in _MINOR_PUNCT else None
            is_punct = pause or unicodedata.category(char)[0] == "P"
            result.append(Syllable(char, "punct" if is_punct else "other", pause=pause))
            continue

        head = headword(lookup)
        candidates = readings(lookup, system)
        override = overrides.get(i, overrides.get(char))
        if override is not None:
            candidates, chosen = _apply_override(override, candidates, system)
            reason = "override"
        elif not candidates:
            result.append(Syllable(char, "unknown"))
            continue
        elif len(candidates) == 1:
            chosen, reason = 0, "only"
        else:
            picked = choose(text, i, candidates) if choose else None
            if picked is not None:
                if not 0 <= picked < len(candidates):
                    raise ValueError(f"choose() returned {picked} for {char!r} at {i}")
                chosen, reason = picked, "override"
            else:
                if i >= run_end:  # entering a new run of Han characters
                    run_start = i
                    while run_start and is_han(source[run_start - 1]):
                        run_start -= 1
                    run_end = i + 1
                    while run_end < len(source) and is_han(source[run_end]):
                        run_end += 1
                    run = source[run_start:run_end]
                chosen, reason = choose_by_mandarin(
                    run, i - run_start, [r.position for r in candidates]
                )
        result.append(
            Syllable(
                char,
                "han",
                candidates,
                chosen,
                reason,
                headword=head if head != char else None,
            )
        )
    return result


def ipa_string(
    syllables: Iterable[Syllable],
    *,
    tones: bool = False,
    convention: str = DEFAULT_CONVENTION,
    skip_unknown: bool = False,
) -> str:
    """Join chosen readings: ``.`` between syllables, ``|`` / ``‖`` for pauses.

    With `tones`, each syllable is followed by a conjectural contour from `tones.CONTOURS`.
    Non-Chinese text is dropped. A Chinese character without a reading raises ValueError
    unless `skip_unknown` is set.
    """
    out: list[str] = []
    for syllable in syllables:
        if syllable.pause:
            if out and out[-1] in (MINOR, MAJOR):  # collapse runs, keeping the stronger
                out[-1] = max(out[-1], syllable.pause, key=(MINOR, MAJOR).index)
            elif out:
                out.append(syllable.pause)
        elif syllable.kind == "unknown":
            if not skip_unknown:
                raise ValueError(
                    f"no Middle Chinese reading for {syllable.char!r}; "
                    "pass one via overrides, or skip_unknown=True"
                )
        elif (reading := syllable.reading) is not None:
            if out and out[-1] not in (MINOR, MAJOR):
                out.append(".")
            mark = contour(reading.tone, reading.voicing, convention) if tones else ""
            out.append(reading.ipa + mark)
    return "".join(out)
