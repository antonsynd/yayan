"""Does a syllable's pitch go the way it was meant to?

F0 comes from Praat's autocorrelation tracker (via parselmouth) over the whole
recording. A syllable's stretch of the track is then reduced to one number, the
excursion in semitones, and classified as level, rising or falling.

Decision rule (every threshold is a field of :class:`ToneRule`):

1. Take the voiced frames in the scored window, which runs from just after the
   start of the rime to just after the end of the syllable (`syllable_window`).
   The onset is left out because it lowers F0 for reasons that have nothing to
   do with tone; the end is late because a Mandarin rise or fall is completed
   around, not before, the syllable's end.
2. Octave errors: a frame closer to the window's median after a shift of one
   octave is shifted. Whatever still jumps by more than `max_jump_st` between
   frames splits the track, as does an unvoiced gap longer than `max_gap_s`.
   Only the longest piece is scored. Creak usually shows up as one of these
   (unvoiced frames or a halved F0), so a creaky edge is cut off, not measured.
3. Drop the first `skip_s` of that piece (at most `skip_fraction` of it), where
   a voiced obstruent leaves F0 dipping. The skip is the same for every onset,
   so that syllable types stay comparable.
4. If less than `min_voiced_s` remains, the shape is undetermined. This is what
   happens to very short stop-coda syllables; nothing is extrapolated.
5. Fit a line. Its total change over the piece is the excursion: at least
   `min_excursion_st` is rising, at most minus that is falling, else level.

Only the direction is judged. Register (high or low level) is reported as
`median_hz` but does not affect the shape, and a dip or peak inside the syllable
is reduced to its overall trend.

The window offsets were chosen on 20 Mandarin sentences spoken by Kokoro with
known tones, and checked on 20 others (scripts/tone_experiment.py). They assume
spans from `KokoroSynthesizer.synthesize_with_spans`; recalibrate them for
another aligner or voice.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from yayan.ipa import tokenize_ipa
from yayan.ipa.features import IPA_VOWEL_INFO

LEVEL, RISING, FALLING, UNDETERMINED = "level", "rising", "falling", "undetermined"
SHAPES = (LEVEL, RISING, FALLING)
ARROW_SHAPES = {"→": LEVEL, "↗": RISING, "↘": FALLING}

_VOICED_OBSTRUENTS = frozenset("bdɡgɖɟɢvzʑʐʒðβɣʁʕɦʣʥʤ")
_STOPS = frozenset("ptkʈcqʔbdɡg")


@dataclass(frozen=True)
class ToneRule:
    floor_hz: float = 75.0
    ceiling_hz: float = 600.0
    step_s: float = 0.005
    max_jump_st: float = 3.0  # between neighbouring frames
    max_gap_s: float = 0.020
    skip_s: float = 0.040
    skip_fraction: float = 0.25
    min_voiced_s: float = 0.050
    min_excursion_st: float = 2.0
    window_start_s: float = 0.025  # added to the rime's start
    window_end_s: float = 0.050  # added to the syllable's end


DEFAULT_RULE = ToneRule()


@dataclass(frozen=True)
class F0Track:
    times: np.ndarray  # seconds, evenly spaced
    hz: np.ndarray  # 0 where unvoiced


@dataclass(frozen=True)
class ToneMeasurement:
    shape: str
    voiced_s: float  # length of the piece that was scored
    excursion_st: float | None = None
    median_hz: float | None = None
    reason: str | None = None  # why the shape is undetermined


def track_f0(audio: np.ndarray, sample_rate: int, rule: ToneRule = DEFAULT_RULE) -> F0Track:
    """F0 of mono audio. Needs praat-parselmouth (the ``eval`` extra)."""
    import parselmouth

    audio = np.asarray(audio, dtype=np.float64)
    if len(audio) < sample_rate * 3 / rule.floor_hz + 1:  # Praat's analysis window
        return F0Track(np.zeros(0), np.zeros(0))
    pitch = parselmouth.Sound(audio, sample_rate).to_pitch_ac(
        time_step=rule.step_s, pitch_floor=rule.floor_hz, pitch_ceiling=rule.ceiling_hz
    )
    return F0Track(pitch.xs(), pitch.selected_array["frequency"])


def measure_tone(
    track: F0Track,
    start_s: float = -math.inf,
    end_s: float = math.inf,
    rule: ToneRule = DEFAULT_RULE,
) -> ToneMeasurement:
    """Classify the contour between two times; see the module docstring."""
    inside = (track.times >= start_s) & (track.times < end_s) & (track.hz > 0)
    times, hz = track.times[inside], track.hz[inside]
    if not len(times):
        return ToneMeasurement(UNDETERMINED, 0.0, reason="unvoiced")

    st = 12 * np.log2(hz)
    offset = st - np.median(st)
    st = st - 12 * (np.abs(offset) > 6) * np.sign(offset)

    step = float(np.median(np.diff(track.times))) if len(track.times) > 1 else rule.step_s
    breaks = (np.diff(times) > rule.max_gap_s + step * 1.01) | (
        np.abs(np.diff(st)) > rule.max_jump_st
    )
    edges = [0, *(np.flatnonzero(breaks) + 1), len(times)]
    first, last = max(zip(edges, edges[1:]), key=lambda e: times[e[1] - 1] - times[e[0]])
    times, st = times[first:last], st[first:last]

    duration = times[-1] - times[0] + step
    keep = times >= times[0] + min(rule.skip_s, rule.skip_fraction * duration)
    keep[-1] = True  # a lone frame would otherwise skip itself
    times, st = times[keep], st[keep]
    voiced = float(times[-1] - times[0] + step)
    median_hz = float(2 ** (np.median(st) / 12))
    if voiced < rule.min_voiced_s - step / 2 or len(times) < 3:
        return ToneMeasurement(UNDETERMINED, voiced, None, median_hz, "too short")

    slope = float(np.polyfit(times - times[0], st, 1)[0])
    excursion = slope * float(times[-1] - times[0])
    return ToneMeasurement(shape_of(excursion, rule), voiced, excursion, median_hz)


def syllable_window(
    rime_start_s: float, end_s: float, rule: ToneRule = DEFAULT_RULE
) -> tuple[float, float]:
    """The times to pass to :func:`measure_tone` for a syllable at these times."""
    return rime_start_s + rule.window_start_s, end_s + rule.window_end_s


def shape_of(excursion_st: float, rule: ToneRule = DEFAULT_RULE) -> str:
    if excursion_st >= rule.min_excursion_st:
        return RISING
    if excursion_st <= -rule.min_excursion_st:
        return FALLING
    return LEVEL


def rime_offset(phonemes: str) -> int:
    """Index of the first vowel symbol of a syllable (0 if it has none)."""
    return next((i for i, c in enumerate(phonemes) if c in IPA_VOWEL_INFO), 0)


def syllable_type(ipa: str) -> dict[str, bool]:
    """Whether one syllable of intended IPA starts with a voiced obstruent or ends in a stop."""
    bases = [token[0] for token in tokenize_ipa(ipa)]
    return {
        "voiced_obstruent_onset": bool(bases) and bases[0] in _VOICED_OBSTRUENTS,
        "stop_coda": len(bases) > 1 and bases[-1] in _STOPS,
    }


def agreement(pairs: Iterable[tuple[str, str]]) -> dict:
    """Confusion table and agreement rate of (intended, measured) shapes.

    An undetermined syllable is counted separately, neither right nor wrong.
    """
    confusion = {i: dict.fromkeys((*SHAPES, UNDETERMINED), 0) for i in SHAPES}
    for intended, measured in pairs:
        confusion[intended][measured] += 1
    total = sum(sum(row.values()) for row in confusion.values())
    undetermined = sum(row[UNDETERMINED] for row in confusion.values())
    scored = total - undetermined
    agree = sum(confusion[s][s] for s in SHAPES)
    return {
        "syllables": total,
        "undetermined": undetermined,
        "scored": scored,
        "agree": agree,
        "rate": agree / scored if scored else None,
        "confusion": confusion,
    }
