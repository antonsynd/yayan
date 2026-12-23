"""Map an IPA string onto Kokoro's symbols, reporting whatever does not fit.

The only rewrites made without being asked are notational: ASCII ``g`` to
``ɡ``, and affricate digraphs (with or without a tie bar) to the single
character Kokoro's G2P uses. No phone is ever swapped for a similar one; pass
``substitutions`` to do that explicitly.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field

from yayan.ipa import AFFRICATE_LIGATURES, canonical, nfd, tokenize_ipa

_LENGTH = "ːˑ"

# In Kokoro's vocabulary but meaning something other than the IPA character:
# capitals are custom diphthong/reduced-vowel codes, "." is a sentence end
# (a pause), whereas in IPA it is a syllable break.
_NOT_IPA = frozenset("AIOQSTWY.")


@dataclass(frozen=True)
class Unsupported:
    """One piece of the input that did not reach the phoneme string."""

    item: str  # the symbol or diacritic with no Kokoro equivalent
    token: str  # the IPA token it came from
    token_index: int  # -1 if the tokenizer itself discarded it
    kind: str  # "base" (whole token omitted), "modifier" or "orphan"


@dataclass
class MappingResult:
    ipa: str
    kokoro_phonemes: str
    unsupported: list[Unsupported] = field(default_factory=list)
    substituted: list[tuple[str, str]] = field(default_factory=list)

    @property
    def unsupported_items(self) -> list[str]:
        return [u.item for u in self.unsupported]


def map_ipa(
    ipa: str,
    vocab: Collection[str],
    substitutions: Mapping[str, str] | None = None,
) -> MappingResult:
    """Convert ``ipa`` to a Kokoro phoneme string.

    Args:
        ipa: arbitrary IPA; spaces and punctuation in ``vocab`` pass through.
        vocab: Kokoro's symbols (see :func:`yayan.kokoro.load_vocab`).
        substitutions: optional ``{IPA: Kokoro string}``. A key may be a whole
            token (``"kʰ"``) or a single symbol or diacritic (``"ɦ"``, ``"ʷ"``).
            An empty value discards it. Every use is listed in ``substituted``.

    Raises:
        ValueError: if a substitution produces a symbol outside ``vocab``.
    """
    subs = {nfd(k): v for k, v in (substitutions or {}).items()}
    for key, value in subs.items():
        bad = [c for c in value if c not in vocab]
        if bad:
            raise ValueError(f"substitution {key!r} -> {value!r}: not in vocab: {bad}")

    text = canonical(ipa)

    out: list[str] = []
    result = MappingResult(ipa=ipa, kokoro_phonemes="")
    tokens = tokenize_ipa(text)

    # tokenize_ipa discards combining marks that have no base; report those.
    pos = 0
    base_kept = True
    for index, token in enumerate(tokens):
        start = text.find(token, pos)
        for ch in text[pos:start]:
            previous = tokens[index - 1] if index else ""
            result.unsupported.append(Unsupported(ch, previous, -1, "orphan"))
        pos = start + len(token)
        if token in _LENGTH and not base_kept:
            # The phone it lengthens was dropped; do not lengthen its neighbour.
            result.unsupported.append(Unsupported(token, tokens[index - 1], index, "modifier"))
            continue
        base_kept = _map_token(token, index, vocab, subs, out, result)
    for ch in text[pos:]:
        previous = tokens[-1] if tokens else ""
        result.unsupported.append(Unsupported(ch, previous, -1, "orphan"))

    result.kokoro_phonemes = "".join(out)
    return result


def _map_token(
    token: str,
    index: int,
    vocab: Collection[str],
    subs: Mapping[str, str],
    out: list[str],
    result: MappingResult,
) -> bool:
    """Append the token's symbols to `out`; False if its base was dropped."""
    if token in subs:
        out.append(subs[token])
        result.substituted.append((token, subs[token]))
        return bool(subs[token])

    # Split into units: the base (an affricate counts as one) then modifiers.
    base_len = 2 if token[:2] in AFFRICATE_LIGATURES else 1
    units = [token[:base_len], *token[base_len:]]

    for i, unit in enumerate(units):
        if unit in subs:
            out.append(subs[unit])
            result.substituted.append((unit, subs[unit]))
            if i == 0 and not subs[unit]:
                return False
            continue
        symbol = AFFRICATE_LIGATURES.get(unit, unit)
        if symbol in vocab and symbol not in _NOT_IPA:
            out.append(symbol)
            continue
        kind = "base" if i == 0 else "modifier"
        result.unsupported.append(Unsupported(unit, token, index, kind))
        if i == 0:
            # Without its base, a modifier would attach to the previous phone.
            for rest in units[1:]:
                result.unsupported.append(Unsupported(rest, token, index, "modifier"))
            return False
    return True
