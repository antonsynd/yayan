"""
IPA tokenizer and 18D articulatory feature encoder.

Ported from phonon (data/features.py). Phones are encoded by articulation, so
that similar sounds get nearby vectors.
"""

from __future__ import annotations

import unicodedata

# The 18 feature dimensions
# Phonetically clean vector with major class, vowel geometry, place, manner,
# laryngeal, and modifier features.
PHONON_FEATURE_NAMES = [
    "vowel",             # 0: 1=vowel, 0=consonant
    "sonorant",          # 1: 1=sonorant (vowels, nasals, approximants, trills, taps)
    "height",            # 2: vowel height (0=close, 1=open)
    "backness",          # 3: vowel backness (0=front, 1=back)
    "rounded",           # 4: lip rounding
    "place",             # 5: consonant place (0=bilabial → 1=glottal)
    "stop",              # 6: manner: plosive closure
    "fricative",         # 7: manner: turbulent airflow
    "nasal",             # 8: manner: nasal airflow
    "approximant",       # 9: manner: approximant/glide
    "trill",             # 10: manner: trill
    "tap",               # 11: manner: tap/flap
    "lateral",           # 12: lateral airflow
    "voiced",            # 13: vocal fold vibration
    "spread_glottis",    # 14: aspirated / breathy
    "constricted_glottis",  # 15: creaky / ejective
    "long",              # 16: geminate or long vowel
    "nasalized",         # 17: vowel nasalization
]

# ============================================================================
# IPA Tokenizer
# ============================================================================

# Combining diacritics that modify the base character
COMBINING_DIACRITICS = {
    "\u0329": "syllabic",  # ̩  syllabic
    "\u0303": "nasalized",  # ̃  nasalized
    "\u031a": "unreleased",  # ̚  unreleased
    "\u02b0": "aspirated",  # ʰ  aspirated
    "\u02b7": "labialized",  # ʷ  labialized
    "\u02b2": "palatalized",  # ʲ  palatalized
    "\u02e0": "velarized",  # ˠ  velarized
    "\u02e4": "pharyngealized",  # ˤ  pharyngealized
    "\u0325": "voiceless",  # ̥  voiceless
    "\u032c": "voiced",  # ̬  voiced
    "\u0324": "breathy",  # ̤  breathy voice
    "\u0330": "creaky",  # ̰  creaky voice
    "\u031f": "advanced",  # ̟  advanced
    "\u0320": "retracted",  # ̠  retracted
    "\u0308": "centralized",  # ̈  centralized
    "\u033d": "mid-centralized",  # ̽  mid-centralized
    "\u031d": "raised",  # ̝  raised
    "\u031e": "lowered",  # ̞  lowered
    "\u0318": "ATR",  # ̘  advanced tongue root
    "\u0319": "RTR",  # ̙  retracted tongue root
    "\u032a": "dental",  # ̪  dental
    "\u033a": "apical",  # ̺  apical
    "\u033b": "laminal",  # ̻  laminal
    "\u0339": "more_rounded",  # ̹  more rounded
    "\u031c": "less_rounded",  # ̜  less rounded
    "\u0334": "velarized_l",  # ̴  velarized (for dark l)
}

# Suprasegmentals and tone marks (these segment boundaries)
SUPRASEGMENTALS = {
    "ˈ": "primary_stress",
    "ˌ": "secondary_stress",
    "ː": "long",
    "ˑ": "half_long",
    "̆": "extra_short",
    "|": "minor_break",
    "‖": "major_break",
    ".": "syllable_break",
    "‿": "linking",
}

# Tone diacritics
TONE_MARKS = {
    "˥": "tone_5",  # extra high
    "˦": "tone_4",  # high
    "˧": "tone_3",  # mid
    "˨": "tone_2",  # low
    "˩": "tone_1",  # extra low
    "̋": "tone_extra_high",
    "́": "tone_high",
    "̄": "tone_mid",
    "̀": "tone_low",
    "̏": "tone_extra_low",
    "̌": "tone_rising",
    "̂": "tone_falling",
}

# Affricates, treated as single phones. Longest first, for matching.
COMPLEX_SEGMENTS = ("tʃ", "dʒ", "ts", "dz", "tɕ", "dʑ", "ʈʂ", "ɖʐ")

# Digraph -> the single character Kokoro's G2P (misaki) writes.
AFFRICATE_LIGATURES = {
    "ts": "ʦ",
    "dz": "ʣ",
    "tʃ": "ʧ",
    "dʒ": "ʤ",
    "tɕ": "ʨ",
    "dʑ": "ʥ",
    "ʈʂ": "ꭧ",
}
TIE_BARS = ("\u0361", "\u035c")

# Modifier letters that belong to the preceding phone.
MODIFIER_LETTERS = "\u02b0\u02b7\u02b2\u02e0\u02e4"

_SPELLINGS = (
    *((tie, "") for tie in TIE_BARS),
    ("g", "ɡ"),
    *((ligature, digraph) for digraph, ligature in AFFRICATE_LIGATURES.items()),
    ("tʂ", "ʈʂ"),
    ("dʐ", "ɖʐ"),
)


def nfd(text: str) -> str:
    """NFD-normalize, keeping ç whole (NFD would split it into c + cedilla)."""
    return unicodedata.normalize("NFD", text).replace("c\u0327", "ç")


def canonical(text: str) -> str:
    """One spelling per phone: NFD, no tie bars, ɡ, affricates as digraphs."""
    text = nfd(text)
    for old, new in _SPELLINGS:
        text = text.replace(old, new)
    return text


def tokenize_ipa(text: str, affricates: bool = True) -> list[str]:
    """
    Split an IPA string into phone tokens.

    A token is a base (one letter, or an affricate from COMPLEX_SEGMENTS) plus
    the combining marks and modifier letters that follow it, in any order.
    Stress, length, breaks and Chao tone letters are tokens of their own. A
    combining mark with no base is dropped. With ``affricates=False`` an
    affricate is two tokens, stop then fricative.

    Example:
        >>> tokenize_ipa("ˈpʰæŋ.tɕʰi")
        ['ˈ', 'pʰ', 'æ', 'ŋ', '.', 'tɕʰ', 'i']
    """
    text = nfd(text)
    tokens = []
    i = 0
    while i < len(text):
        char = text[i]
        if char in SUPRASEGMENTALS or char in TONE_MARKS:
            tokens.append(char)
            i += 1
            continue
        if unicodedata.category(char) == "Mn":  # orphan combining mark
            i += 1
            continue
        segments = COMPLEX_SEGMENTS if affricates else ()
        base = next((seg for seg in segments if text.startswith(seg, i)), char)
        end = i + len(base)
        while end < len(text) and (
            unicodedata.category(text[end]) == "Mn" or text[end] in MODIFIER_LETTERS
        ):
            end += 1
        tokens.append(text[i:end])
        i = end
    return tokens


# ============================================================================
# Feature Encoding
# ============================================================================

# Place of articulation encoding (for consonants)
# Continuous scale from front to back of vocal tract
PLACE_VALUES = {
    "bilabial": 0.0,
    "labiodental": 0.1,
    "dental": 0.2,
    "alveolar": 0.3,
    "labial-velar": 0.35,  # w: dual bilabial+velar articulation
    "postalveolar": 0.4,
    "retroflex": 0.5,
    "alveolo-palatal": 0.55,
    "palatal": 0.6,
    "velar": 0.7,
    "uvular": 0.8,
    "pharyngeal": 0.9,
    "glottal": 1.0,
}

# Manner encoding: maps manner string → set of active manner dims (indices 6-12)
# Affricates set both stop + fricative (linguistically motivated: stop-fricative sequence)
# Nasals get their own dim (not stop, despite oral closure)
MANNER_DIMS = {
    "plosive":             {"stop"},
    "nasal":               {"nasal"},
    "fricative":           {"fricative"},
    "affricate":           {"stop", "fricative"},       # multi-hot
    "approximant":         {"approximant"},
    "trill":               {"trill"},
    "flap":                {"tap"},
    "tap":                 {"tap"},
    "lateral_fricative":   {"fricative", "lateral"},
    "lateral_approximant": {"approximant", "lateral"},
}

# Sonorant manners (periodic sounds)
SONORANT_MANNERS = {"nasal", "approximant", "trill", "flap", "tap", "lateral_approximant"}

# IPA symbol → place/manner (for common consonants)
IPA_CONSONANT_INFO = {
    # Plosives
    "p": ("bilabial", "plosive", False),
    "b": ("bilabial", "plosive", True),
    "t": ("alveolar", "plosive", False),
    "d": ("alveolar", "plosive", True),
    "ʈ": ("retroflex", "plosive", False),
    "ɖ": ("retroflex", "plosive", True),
    "c": ("palatal", "plosive", False),
    "ɟ": ("palatal", "plosive", True),
    "k": ("velar", "plosive", False),
    "ɡ": ("velar", "plosive", True),
    "q": ("uvular", "plosive", False),
    "ɢ": ("uvular", "plosive", True),
    "ʔ": ("glottal", "plosive", False),
    # Nasals
    "m": ("bilabial", "nasal", True),
    "ɱ": ("labiodental", "nasal", True),
    "n": ("alveolar", "nasal", True),
    "ɳ": ("retroflex", "nasal", True),
    "ɲ": ("palatal", "nasal", True),
    "ŋ": ("velar", "nasal", True),
    "ɴ": ("uvular", "nasal", True),
    # Fricatives
    "ɸ": ("bilabial", "fricative", False),
    "β": ("bilabial", "fricative", True),
    "f": ("labiodental", "fricative", False),
    "v": ("labiodental", "fricative", True),
    "θ": ("dental", "fricative", False),
    "ð": ("dental", "fricative", True),
    "s": ("alveolar", "fricative", False),
    "z": ("alveolar", "fricative", True),
    "ʃ": ("postalveolar", "fricative", False),
    "ʒ": ("postalveolar", "fricative", True),
    "ʂ": ("retroflex", "fricative", False),
    "ʐ": ("retroflex", "fricative", True),
    "ɕ": ("alveolo-palatal", "fricative", False),
    "ʑ": ("alveolo-palatal", "fricative", True),
    "ç": ("palatal", "fricative", False),
    "ʝ": ("palatal", "fricative", True),
    "x": ("velar", "fricative", False),
    "ɣ": ("velar", "fricative", True),
    "χ": ("uvular", "fricative", False),
    "ʁ": ("uvular", "fricative", True),
    "ħ": ("pharyngeal", "fricative", False),
    "ʕ": ("pharyngeal", "fricative", True),
    "h": ("glottal", "fricative", False),
    "ɦ": ("glottal", "fricative", True),
    # Lateral fricatives
    "ɬ": ("alveolar", "lateral_fricative", False),
    "ɮ": ("alveolar", "lateral_fricative", True),
    # Approximants
    "ʋ": ("labiodental", "approximant", True),
    "ɹ": ("alveolar", "approximant", True),
    "ɻ": ("retroflex", "approximant", True),
    "j": ("palatal", "approximant", True),
    "ɥ": ("palatal", "approximant", True),  # labial-palatal; rounding is not encoded for consonants
    "ɰ": ("velar", "approximant", True),
    "w": ("labial-velar", "approximant", True),  # dual articulation: labial + velar
    # Lateral approximants
    "l": ("alveolar", "lateral_approximant", True),
    "ɭ": ("retroflex", "lateral_approximant", True),
    "ʎ": ("palatal", "lateral_approximant", True),
    "ʟ": ("velar", "lateral_approximant", True),
    # Trills
    "ʙ": ("bilabial", "trill", True),
    "r": ("alveolar", "trill", True),
    "ʀ": ("uvular", "trill", True),
    # Taps/flaps
    "ⱱ": ("labiodental", "flap", True),
    "ɾ": ("alveolar", "flap", True),
    "ɽ": ("retroflex", "flap", True),
    # Affricates (complex segments treated as single phonemes)
    "tʃ": ("postalveolar", "affricate", False),
    "dʒ": ("postalveolar", "affricate", True),
    "ts": ("alveolar", "affricate", False),
    "dz": ("alveolar", "affricate", True),
    "tɕ": ("alveolo-palatal", "affricate", False),
    "dʑ": ("alveolo-palatal", "affricate", True),
    "ʈʂ": ("retroflex", "affricate", False),
    "ɖʐ": ("retroflex", "affricate", True),
    # Clicks (simplified - clicks are complex)
    "ʘ": ("bilabial", "plosive", False),  # bilabial click
    "ǀ": ("dental", "plosive", False),  # dental click
    "ǃ": ("alveolar", "plosive", False),  # (post)alveolar click
    "ǂ": ("palatal", "plosive", False),  # palatoalveolar click
    "ǁ": ("alveolar", "plosive", False),  # alveolar lateral click
}

# IPA vowels → height/backness/roundedness
# Values are normalized [0, 1]
IPA_VOWEL_INFO = {
    # Close vowels
    "i": (0.0, 0.0, False),
    "y": (0.0, 0.0, True),
    "ɨ": (0.0, 0.5, False),
    "ʉ": (0.0, 0.5, True),
    "ɯ": (0.0, 1.0, False),
    "u": (0.0, 1.0, True),
    # Near-close
    "ɪ": (0.15, 0.15, False),
    "ʏ": (0.15, 0.15, True),
    "ʊ": (0.15, 0.85, True),
    # Close-mid
    "e": (0.3, 0.0, False),
    "ø": (0.3, 0.0, True),
    "ɘ": (0.3, 0.5, False),
    "ɵ": (0.3, 0.5, True),
    "ɤ": (0.3, 1.0, False),
    "o": (0.3, 1.0, True),
    # Mid
    "ə": (0.5, 0.5, False),
    # Open-mid
    "ɛ": (0.6, 0.0, False),
    "œ": (0.6, 0.0, True),
    "ɜ": (0.6, 0.5, False),
    "ɞ": (0.6, 0.5, True),
    "ʌ": (0.6, 1.0, False),
    "ɔ": (0.6, 1.0, True),
    # Near-open
    "æ": (0.75, 0.0, False),
    "ɐ": (0.75, 0.5, False),
    # Open
    "a": (1.0, 0.0, False),
    "ɶ": (1.0, 0.0, True),
    "ɑ": (1.0, 1.0, False),
    "ɒ": (1.0, 1.0, True),
}


class PhononFeatureEncoder:
    """
    18D phonetic feature vectors.

    Dims 0-1:   Major class (vowel, sonorant)
    Dims 2-4:   Vowel geometry (height, backness, rounded)
    Dim 5:      Consonant place (continuous 0→1)
    Dims 6-12:  Manner (multi-hot: stop, fricative, nasal, approximant, trill, tap, lateral)
    Dims 13-15: Laryngeal (voiced, spread_glottis, constricted_glottis)
    Dims 16-17: Modifiers (long, nasalized)
    """

    FEATURE_DIM = 18
    FEATURE_NAMES = PHONON_FEATURE_NAMES

    # Index constants for readability
    _I_VOWEL = 0
    _I_SONORANT = 1
    _I_HEIGHT = 2
    _I_BACKNESS = 3
    _I_ROUNDED = 4
    _I_PLACE = 5
    _I_STOP = 6
    _I_FRICATIVE = 7
    _I_NASAL = 8
    _I_APPROXIMANT = 9
    _I_TRILL = 10
    _I_TAP = 11
    _I_LATERAL = 12
    _I_VOICED = 13
    _I_SPREAD_GLOTTIS = 14
    _I_CONSTRICTED_GLOTTIS = 15
    _I_LONG = 16
    _I_NASALIZED = 17

    # Map manner dim names to vector indices
    _MANNER_NAME_TO_IDX = {
        "stop": 6, "fricative": 7, "nasal": 8, "approximant": 9,
        "trill": 10, "tap": 11, "lateral": 12,
    }

    def encode_phoneme(self, symbol: str) -> list[float]:
        """Encode a single IPA phoneme as an 18D feature vector."""
        # Strip combining marks for base lookup
        base = "".join(
            c
            for c in nfd(symbol)
            if unicodedata.category(c) != "Mn" and c not in MODIFIER_LETTERS
        )

        # Check diacritics/modifiers on original symbol
        is_long = "ː" in symbol
        is_nasalized = "\u0303" in symbol
        is_aspirated = "ʰ" in symbol
        is_creaky = "\u0330" in symbol
        is_breathy = "\u0324" in symbol

        vec = [0.0] * self.FEATURE_DIM

        # ── Vowels ──
        if base in IPA_VOWEL_INFO:
            height, backness, rounded = IPA_VOWEL_INFO[base]
            vec[self._I_VOWEL] = 1.0
            vec[self._I_SONORANT] = 1.0
            vec[self._I_HEIGHT] = height
            vec[self._I_BACKNESS] = backness
            vec[self._I_ROUNDED] = 1.0 if rounded else 0.0
            vec[self._I_VOICED] = 1.0
            vec[self._I_LONG] = 1.0 if is_long else 0.0
            vec[self._I_NASALIZED] = 1.0 if is_nasalized else 0.0
            return vec

        # ── Consonants ──
        if base in IPA_CONSONANT_INFO:
            place_name, manner, voiced = IPA_CONSONANT_INFO[base]

            vec[self._I_VOWEL] = 0.0
            vec[self._I_PLACE] = PLACE_VALUES.get(place_name, 0.5)
            vec[self._I_VOICED] = 1.0 if voiced else 0.0

            # Manner features (multi-hot via MANNER_DIMS)
            active_dims = MANNER_DIMS.get(manner, set())
            for dim_name in active_dims:
                idx = self._MANNER_NAME_TO_IDX.get(dim_name)
                if idx is not None:
                    vec[idx] = 1.0

            # Sonorant
            vec[self._I_SONORANT] = 1.0 if manner in SONORANT_MANNERS else 0.0

            # Laryngeal modifiers
            if is_aspirated or is_breathy:
                vec[self._I_SPREAD_GLOTTIS] = 1.0
            if is_creaky:
                vec[self._I_CONSTRICTED_GLOTTIS] = 1.0

            # ɦ is inherently breathy-voiced (spread glottis is its defining feature vs h)
            if base == "ɦ":
                vec[self._I_SPREAD_GLOTTIS] = 1.0

            vec[self._I_LONG] = 1.0 if is_long else 0.0
            return vec

        # Unknown phoneme — return zeros
        return vec

    def encode_sequence(self, ipa_string: str) -> list[list[float]]:
        """
        Encode an IPA string as a sequence of feature vectors.

        Skips suprasegmentals (stress marks, syllable breaks).
        """
        tokens = tokenize_ipa(ipa_string)
        vectors = []

        for tok in tokens:
            # Skip prosodic markers
            if tok in SUPRASEGMENTALS or tok in TONE_MARKS:
                continue
            vectors.append(self.encode_phoneme(tok))

        return vectors

    def decode_features(self, vector: list[float]) -> dict:
        """
        Decode a feature vector into human-readable features.
        Useful for debugging and visualization.
        """
        return {name: vector[i] for i, name in enumerate(self.FEATURE_NAMES)}
