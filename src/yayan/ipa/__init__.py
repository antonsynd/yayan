"""IPA tokenizer and 18D articulatory feature encoder (ported from phonon)."""

from .features import (
    AFFRICATE_LIGATURES,
    MODIFIER_LETTERS,
    PhononFeatureEncoder,
    canonical,
    nfd,
    tokenize_ipa,
)

__all__ = [
    "AFFRICATE_LIGATURES",
    "MODIFIER_LETTERS",
    "PhononFeatureEncoder",
    "canonical",
    "nfd",
    "tokenize_ipa",
]
