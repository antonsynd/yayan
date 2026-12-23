"""Phone-error-rate scoring: normalization, alignment, feature-weighted cost.

No heavy imports: standard library and :mod:`yayan.ipa.features` only.

Reference and hypothesis always go through the same :func:`phones` function, so
an identical transcription scores zero whatever the normalization.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Iterable, Sequence

from yayan.ipa import MODIFIER_LETTERS, PhononFeatureEncoder, canonical, nfd, tokenize_ipa

# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

# Tone letters, superscript/ASCII digits, up/downstep, and the contour arrows
# used by Kokoro's misaki phonemizer.
_TONE_SPACING = set("˥˦˧˨˩꜒꜓꜔꜕꜖¹²³⁴⁵⁰0123456789ꜛꜜ↗↘↓↑→")
# Combining tone diacritics.  U+0303 (nasal) and U+0327 (in ç) are not tones.
_TONE_COMBINING = set("\u030b\u0301\u0304\u0300\u030f\u030c\u0302\u1dc4\u1dc5\u1dc8")
_LENGTH = set("ːˑ\u0306")
_UNRELEASED = set("\u031a")
_SYLLABICITY = set("\u0329\u030d\u032f\u0311")
_BREATHY = set("\u0324ʱ")
# Narrow place/height/rounding detail.
_NARROW = set("\u031f\u0320\u0318\u0319\u031d\u031e\u0308\u033d\u032a\u033a\u033b\u0339\u031c\u0334")
_ASPIRATION = set("ʰ")

# Modifier letters that belong to the preceding phone: the tokenizer's own, plus
# ones it leaves as separate tokens.
_MODIFIERS = set(MODIFIER_LETTERS) | set("ʼ˞ʱⁿˡˀ")

# Spelling variants beyond yayan.ipa.canonical.
_ALIASES = (("ɚ", "ə˞"), ("ɝ", "ɜ˞"))


@dataclass(frozen=True)
class Normalization:
    """What is removed from both reference and hypothesis before scoring.

    Stress marks, syllable/word boundaries, punctuation and tie bars are always
    removed: they are not phones, and recognizers do not emit them reliably.
    """

    strip_tone: bool = True
    strip_length: bool = True
    strip_unreleased: bool = True
    strip_syllabicity: bool = True
    strip_breathy: bool = True
    strip_narrow: bool = True
    strip_aspiration: bool = False
    strip_all_diacritics: bool = False

    def removed_characters(self) -> set[str]:
        removed: set[str] = set()
        for flag, chars in (
            (self.strip_tone, _TONE_SPACING | _TONE_COMBINING),
            (self.strip_length, _LENGTH),
            (self.strip_unreleased, _UNRELEASED),
            (self.strip_syllabicity, _SYLLABICITY),
            (self.strip_breathy, _BREATHY),
            (self.strip_narrow, _NARROW),
            (self.strip_aspiration, _ASPIRATION),
        ):
            if flag:
                removed |= chars
        return removed

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def none(cls) -> "Normalization":
        return cls(**{name: False for name in cls.__dataclass_fields__})


def _is_separator(char: str) -> bool:
    if char in "ˈˌ‖|‿.▁":
        return True
    # Whitespace, control/format characters and punctuation (not IPA letters).
    return unicodedata.category(char)[0] in "ZCP"


def _append(tokens: list[str], token: str) -> None:
    if tokens and (token[0] in _MODIFIERS or token[0] in _LENGTH):
        tokens[-1] += token
    else:
        tokens.append(token)


def phones(ipa: str, norm: Normalization = Normalization()) -> list[str]:
    """Normalize an IPA string and split it into NFC phone tokens."""
    # Affricates are scored as stop + fricative. The recognizer emits no syllable
    # boundaries, so a coda stop before a sibilant onset (t.s) cannot be told from
    # an affricate; splitting both keeps a dropped coda a deletion.
    text = canonical("".join(c for c in nfd(ipa) if not _is_separator(c)))
    for old, new in _ALIASES:
        text = text.replace(old, new)
    removed = norm.removed_characters()
    text = "".join(c for c in text if c not in removed)
    if norm.strip_all_diacritics:
        text = "".join(
            c for c in text if unicodedata.category(c) != "Mn" and c not in _MODIFIERS
        )

    tokens: list[str] = []
    for token in tokenize_ipa(text, affricates=False):
        _append(tokens, token)
    return [unicodedata.normalize("NFC", t) for t in tokens]


def removed_characters_in(ipa: str, norm: Normalization) -> Counter:
    """Which characters of ``ipa`` the normalization options will delete."""
    removed = norm.removed_characters()
    return Counter(c for c in nfd(ipa) if c in removed)


# ---------------------------------------------------------------------------
# Feature distance
# ---------------------------------------------------------------------------

_ENCODER = PhononFeatureEncoder()

# Per-dimension weights, in PHONON_FEATURE_NAMES order (default 1).
_WEIGHTS = {"place": 3.0, "height": 2.0, "backness": 1.5, "rounded": 0.5, "long": 0.5}
_SCALE = 4.0  # weighted L1 distance that counts as a completely different phone
_FLOOR = 0.1  # distinct symbols with identical vectors (e.g. kʷ vs k)


@lru_cache(maxsize=None)
def feature_vector(phone: str) -> tuple[float, ...] | None:
    """18D vector for a phone, or None if the encoder does not know it."""
    text = nfd(phone)
    base = "".join(
        c for c in text if unicodedata.category(c) != "Mn" and c not in _MODIFIERS | _LENGTH
    )
    marks = "".join(c for c in text if c not in base)
    keep = "".join(c for c in marks if c in "ʰ\u0303\u0330\u0324ː")
    vector = _ENCODER.encode_phoneme(base + keep)
    if not any(vector):
        return None
    if "ʱ" in marks:
        vector[_ENCODER.FEATURE_NAMES.index("spread_glottis")] = 1.0
    if "ʼ" in marks:
        vector[_ENCODER.FEATURE_NAMES.index("constricted_glottis")] = 1.0
    return tuple(vector)


@lru_cache(maxsize=None)
def substitution_cost(a: str, b: str) -> float:
    """Feature-weighted cost in [0, 1]; 1 if either phone is unknown."""
    if a == b:
        return 0.0
    va, vb = feature_vector(a), feature_vector(b)
    if va is None or vb is None:
        return 1.0
    if va[0] != vb[0]:  # vowel vs consonant
        return 1.0
    distance = sum(
        _WEIGHTS.get(name, 1.0) * abs(x - y)
        for name, x, y in zip(_ENCODER.FEATURE_NAMES, va, vb)
    )
    return min(1.0, max(_FLOOR, distance / _SCALE))


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    op: str  # "ok", "sub", "ins" or "del"
    ref: str | None
    hyp: str | None
    cost: float


@dataclass(frozen=True)
class Alignment:
    steps: tuple[Step, ...]

    def count(self, op: str) -> int:
        return sum(1 for s in self.steps if s.op == op)

    @property
    def substitutions(self) -> int:
        return self.count("sub")

    @property
    def insertions(self) -> int:
        return self.count("ins")

    @property
    def deletions(self) -> int:
        return self.count("del")

    @property
    def distance(self) -> float:
        return sum(s.cost for s in self.steps)

    @property
    def ref_length(self) -> int:
        return sum(1 for s in self.steps if s.ref is not None)

    @property
    def error_rate(self) -> float:
        """Distance over reference length (can exceed 1 with many insertions)."""
        if self.ref_length:
            return self.distance / self.ref_length
        return 1.0 if self.steps else 0.0


def align(ref: Sequence[str], hyp: Sequence[str], *, weighted: bool = False) -> Alignment:
    """Minimum-cost edit alignment; insertions and deletions cost 1."""
    sub = substitution_cost if weighted else (lambda a, b: 0.0 if a == b else 1.0)
    n, m = len(ref), len(hyp)
    table = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        table[i][0] = float(i)
    for j in range(1, m + 1):
        table[0][j] = float(j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            table[i][j] = min(
                table[i - 1][j - 1] + sub(ref[i - 1], hyp[j - 1]),
                table[i - 1][j] + 1.0,
                table[i][j - 1] + 1.0,
            )

    steps: list[Step] = []
    i, j = n, m
    while i or j:
        if i and j:
            cost = sub(ref[i - 1], hyp[j - 1])
            if abs(table[i][j] - (table[i - 1][j - 1] + cost)) < 1e-9:
                op = "ok" if ref[i - 1] == hyp[j - 1] else "sub"
                steps.append(Step(op, ref[i - 1], hyp[j - 1], cost))
                i, j = i - 1, j - 1
                continue
        if i and abs(table[i][j] - (table[i - 1][j] + 1.0)) < 1e-9:
            steps.append(Step("del", ref[i - 1], None, 1.0))
            i -= 1
        else:
            steps.append(Step("ins", None, hyp[j - 1], 1.0))
            j -= 1
    return Alignment(tuple(reversed(steps)))


# ---------------------------------------------------------------------------
# Items and aggregates
# ---------------------------------------------------------------------------


def score(ref: Sequence[str], hyp: Sequence[str]) -> dict:
    """Score one utterance's phone tokens, plain and feature-weighted."""
    plain = align(ref, hyp)
    weighted = align(ref, hyp, weighted=True)
    used = set(ref) | set(hyp)
    return {
        "ref_phones": list(ref),
        "hyp_phones": list(hyp),
        "ref_length": len(ref),
        "substitutions": plain.substitutions,
        "insertions": plain.insertions,
        "deletions": plain.deletions,
        "per": plain.error_rate,
        "weighted_distance": weighted.distance,
        "weighted_per": weighted.error_rate,
        "alignment": [[s.op, s.ref, s.hyp] for s in plain.steps],
        "unknown_to_encoder": sorted(p for p in used if feature_vector(p) is None),
    }


def aggregate(items: Iterable[dict], top: int = 15) -> dict:
    """Pool per-item results: corpus-level rates weighted by reference length."""
    items = list(items)
    subs: Counter = Counter()
    ins: Counter = Counter()
    dels: Counter = Counter()
    for item in items:
        for op, ref, hyp in item["alignment"]:
            if op == "sub":
                subs[(ref, hyp)] += 1
            elif op == "ins":
                ins[hyp] += 1
            elif op == "del":
                dels[ref] += 1

    totals = {
        key: sum(item[key] for item in items)
        for key in ("ref_length", "substitutions", "insertions", "deletions", "weighted_distance")
    }
    length = totals["ref_length"]
    errors = totals["substitutions"] + totals["insertions"] + totals["deletions"]
    return {
        "items": len(items),
        **totals,
        "per": errors / length if length else 0.0,
        "weighted_per": totals["weighted_distance"] / length if length else 0.0,
        "top_substitutions": [[r, h, c] for (r, h), c in subs.most_common(top)],
        "top_insertions": ins.most_common(top),
        "top_deletions": dels.most_common(top),
        "unknown_to_encoder": sorted({p for i in items for p in i["unknown_to_encoder"]}),
    }


# ---------------------------------------------------------------------------
# Target spans (an item synthesized or recorded inside a longer utterance)
# ---------------------------------------------------------------------------


def target_phone_span(
    ipa: str, span: Sequence[int], norm: Normalization = Normalization()
) -> tuple[int, int]:
    """Turn a character span of ``ipa`` into an index range of ``phones(ipa, norm)``.

    ``span`` is ``[start, end)`` in characters, so a manifest stays valid under
    any normalization options.

    Raises:
        ValueError: if the span is out of range or cuts through a phone.
    """
    start, end = span
    if not 0 <= start < end <= len(ipa):
        raise ValueError(f"bad target span {list(span)} for {ipa!r}")
    head, target, tail = (phones(part, norm) for part in (ipa[:start], ipa[start:end], ipa[end:]))
    if head + target + tail != phones(ipa, norm):
        raise ValueError(f"target span {list(span)} cuts through a phone in {ipa!r}")
    return len(head), len(head) + len(target)


def _target_steps(alignment: Alignment, start: int, end: int) -> tuple[list[Step], int]:
    """The steps belonging to reference phones ``[start, end)``.

    An insertion belongs to the target if it falls anywhere between the last
    reference phone before the target and the first one after it.  Insertions
    at those two edges could be the context's instead, so they are also
    counted; in an isolated utterance every insertion is the target's.
    """
    steps: list[Step] = []
    edge_insertions = 0
    position = 0  # reference phones consumed so far
    for step in alignment.steps:
        if step.ref is None:
            if start <= position <= end:
                steps.append(step)
                edge_insertions += (position == start and start > 0) or (
                    position == end and end < alignment.ref_length
                )
            continue
        if start <= position < end:
            steps.append(step)
        position += 1
    return steps, edge_insertions


def score_target(ref: Sequence[str], hyp: Sequence[str], start: int, end: int) -> dict:
    """Score only ``ref[start:end]``, aligned as part of the whole utterance.

    Returns the same keys as :func:`score` (so :func:`aggregate` accepts it),
    with ``hyp_phones`` the recognized phones attributed to the target, plus
    ``edge_insertions``: how many insertions sit on a target/context boundary.
    """
    plain, edges = _target_steps(align(ref, hyp), start, end)
    weighted, _ = _target_steps(align(ref, hyp, weighted=True), start, end)
    plain_part = Alignment(tuple(plain))
    weighted_part = Alignment(tuple(weighted))
    result_ref = [s.ref for s in plain if s.ref is not None]
    result_hyp = [s.hyp for s in plain if s.hyp is not None]
    used = set(result_ref) | set(result_hyp)
    return {
        "ref_phones": result_ref,
        "hyp_phones": result_hyp,
        "ref_length": len(result_ref),
        "substitutions": plain_part.substitutions,
        "insertions": plain_part.insertions,
        "deletions": plain_part.deletions,
        "per": plain_part.error_rate,
        "weighted_distance": weighted_part.distance,
        "weighted_per": weighted_part.error_rate,
        "edge_insertions": edges,
        "alignment": [[s.op, s.ref, s.hyp] for s in plain],
        "unknown_to_encoder": sorted(p for p in used if feature_vector(p) is None),
    }
