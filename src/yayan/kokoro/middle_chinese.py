"""Turn front-end syllables into a phoneme string for STOCK Kokoro-82M.

Stock Kokoro has no symbol for some Middle Chinese phones and no way to write
tone register, so this step is lossy. Every loss is explicit: phone swaps are
listed in `STOCK_SUBSTITUTIONS` and reported per utterance, and tone contours
are reduced to the three arrows Kokoro's Mandarin voices were trained on. Once
the model is fine-tuned with its own symbols this module should shrink to
nothing.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field

from yayan.frontend import DEFAULT_CONVENTION, MAJOR, MINOR, Syllable, contour, ipa_string
from yayan.ipa.features import IPA_VOWEL_INFO

from .mapping import map_ipa

# Stopgaps for the default `unt` reconstruction; an empty value drops the mark.
STOCK_SUBSTITUTIONS: dict[str, str] = {
    "ˤ": "",  # pharyngealised (Division II) vowels lose the contrast
    "\u032f": "",  # non-syllabic mark
    "\u031a": "",  # unreleased mark (other reconstructions)
    "ʑ": "ʒ",
    "ʐ": "ʒ",
    "ɦ": "ɣ",  # other reconstructions
}

_CHAO = "˩˨˧˦˥"
_PAUSES = {MINOR: ", ", MAJOR: ". "}


def tone_arrow(chao: str) -> str:
    """Reduce a Chao-letter contour to Kokoro's level/rising/falling arrow.

    Register is lost: ˦ and ˨ both become →.
    """
    start, end = _CHAO.index(chao[0]), _CHAO.index(chao[-1])
    return "→" if start == end else "↗" if end > start else "↘"


def _insert_after_nucleus(phonemes: str, mark: str) -> str:
    """Put `mark` after the last vowel, where Kokoro's Mandarin G2P puts tone."""
    for index in range(len(phonemes) - 1, -1, -1):
        if phonemes[index] in IPA_VOWEL_INFO:
            return phonemes[: index + 1] + mark + phonemes[index + 1 :]
    return phonemes + mark


@dataclass(frozen=True)
class SyllableSpan:
    """Where one character's syllable sits in `KokoroText.phonemes`."""

    char: str
    ipa: str
    start: int  # phonemes[start:end], tone arrow included
    end: int
    tone: str  # 平, 上, 去 or 入
    contour: str  # Chao letters
    arrow: str  # what the contour is reduced to, even when tones are not written


@dataclass
class KokoroText:
    phonemes: str
    ipa: str  # the intended IPA, without tone, for evaluation
    substituted: list[tuple[str, str]] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    syllables: list[SyllableSpan] = field(default_factory=list)


def to_kokoro(
    syllables: Iterable[Syllable],
    vocab: Collection[str],
    *,
    tones: bool = True,
    convention: str = DEFAULT_CONVENTION,
    substitutions: Mapping[str, str] = STOCK_SUBSTITUTIONS,
    syllable_separator: str = "",
) -> KokoroText:
    """Build one Kokoro phoneme string from chosen readings and pauses.

    Characters without a reading raise ValueError; non-Chinese text is dropped.
    Kokoro's Mandarin G2P writes syllables of a word with no separator, which is
    the default here; pass ``syllable_separator=" "`` for word-like spacing.
    """
    syllables = list(syllables)
    result = KokoroText("", ipa_string(syllables).rstrip(MINOR + MAJOR))  # raises on unknowns
    parts: list[str] = []
    for syllable in syllables:
        if syllable.pause:
            if parts and parts[-1] in _PAUSES.values():  # collapse runs, keeping the stronger
                if syllable.pause == MAJOR:
                    parts[-1] = _PAUSES[MAJOR]
            elif parts:
                parts.append(_PAUSES[syllable.pause])
            continue
        reading = syllable.reading
        if reading is None:
            continue
        mapped = map_ipa(reading.ipa, vocab, substitutions)
        result.substituted += [s for s in mapped.substituted if s not in result.substituted]
        result.unsupported += [u for u in mapped.unsupported_items if u not in result.unsupported]
        phonemes = mapped.kokoro_phonemes
        chao = contour(reading.tone, reading.voicing, convention)
        arrow = tone_arrow(chao)
        if tones:
            phonemes = _insert_after_nucleus(phonemes, arrow)
        if parts and parts[-1] not in _PAUSES.values():
            parts.append(syllable_separator)
        start = sum(map(len, parts))
        parts.append(phonemes)
        result.syllables.append(
            SyllableSpan(
                syllable.char, reading.ipa, start, start + len(phonemes), reading.tone, chao, arrow
            )
        )
    result.phonemes = "".join(parts).strip()
    return result
