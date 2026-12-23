"""Text front-end: convert text or X-SAMPA to IPA for synthesis.

Provides:
  - X-SAMPA → IPA mechanical conversion
  - English text → IPA via phonemizer (wraps espeak-ng) with fallback
  - Sentence-level tokenization with pause insertion

Install for text-to-IPA:
    pip install phonemizer
    # Also requires espeak-ng: brew install espeak-ng (macOS)
"""

from __future__ import annotations

# X-SAMPA → IPA mapping table (comprehensive)
XSAMPA_TO_IPA = {
    # Vowels
    "i": "i", "y": "y", "1": "ɨ", "}": "ʉ", "M": "ɯ", "u": "u",
    "I": "ɪ", "Y": "ʏ", "U": "ʊ",
    "e": "e", "2": "ø", "@\\": "ɘ", "8": "ɵ", "7": "ɤ", "o": "o",
    "@": "ə",
    "E": "ɛ", "9": "œ", "3": "ɜ", "3\\": "ɞ", "V": "ʌ", "O": "ɔ",
    "{": "æ", "6": "ɐ",
    "a": "a", "&": "ɶ", "A": "ɑ", "Q": "ɒ",

    # Consonants — plosives
    "p": "p", "b": "b", "t": "t", "d": "d",
    "t`": "ʈ", "d`": "ɖ", "c": "c", "J\\": "ɟ",
    "k": "k", "g": "ɡ", "q": "q", "G\\": "ɢ", "?": "ʔ",

    # Nasals
    "m": "m", "F": "ɱ", "n": "n", "n`": "ɳ",
    "J": "ɲ", "N": "ŋ", "N\\": "ɴ",

    # Fricatives
    "p\\": "ɸ", "B": "β", "f": "f", "v": "v",
    "T": "θ", "D": "ð", "s": "s", "z": "z",
    "S": "ʃ", "Z": "ʒ", "s`": "ʂ", "z`": "ʐ",
    "C": "ç", "j\\": "ʝ", "x": "x", "G": "ɣ",
    "X": "χ", "R": "ʁ", "X\\": "ħ", "?\\": "ʕ",
    "h": "h", "h\\": "ɦ",

    # Lateral fricatives
    "K": "ɬ", "K\\": "ɮ",

    # Approximants
    "P": "ʋ", "r\\": "ɹ", "r\\`": "ɻ",
    "j": "j", "M\\": "ɰ", "w": "w",

    # Lateral approximants
    "l": "l", "l`": "ɭ", "L": "ʎ", "L\\": "ʟ",

    # Trills
    "B\\": "ʙ", "r": "r", "R\\": "ʀ",

    # Taps/flaps
    "v\\": "ⱱ", "4": "ɾ", "r`": "ɽ",

    # Affricates (as digraphs)
    "tS": "tʃ", "dZ": "dʒ", "ts": "ts", "dz": "dz",

    # Suprasegmentals
    '"': "ˈ", "%": "ˌ", ":": "ː", ":\\": "ˑ",
    ".": ".", "-": "",

    # Diacritics
    "~": "̃",  # nasalized
    "_h": "ʰ",  # aspirated
    "_w": "ʷ",  # labialized
    "_j": "ʲ",  # palatalized
}


def xsampa_to_ipa(text: str) -> str:
    """Convert X-SAMPA string to IPA.

    Handles multi-character X-SAMPA sequences by trying longest match first.

    Args:
        text: X-SAMPA transcription

    Returns:
        IPA string
    """
    result = []
    i = 0
    # Sort keys by length (longest first) for greedy matching
    sorted_keys = sorted(XSAMPA_TO_IPA.keys(), key=len, reverse=True)

    while i < len(text):
        if text[i] == " ":
            result.append(" ")
            i += 1
            continue

        matched = False
        for key in sorted_keys:
            if text[i:].startswith(key):
                result.append(XSAMPA_TO_IPA[key])
                i += len(key)
                matched = True
                break

        if not matched:
            # Pass through unknown characters
            result.append(text[i])
            i += 1

    return "".join(result)


def _phonemizer_available() -> bool:
    """Check if phonemizer (espeak-ng backend) is available."""
    try:
        from phonemizer import phonemize
        from phonemizer.backend import EspeakBackend
        EspeakBackend.is_available()
        return True
    except (ImportError, RuntimeError):
        return False


def text_to_ipa(
    text: str,
    language: str = "en-us",
    preserve_punctuation: bool = True,
) -> str:
    """Convert English text to IPA using phonemizer (espeak-ng).

    Args:
        text: Input text (e.g., "Hello world")
        language: Language code for espeak-ng
        preserve_punctuation: Keep sentence-ending punctuation as pauses

    Returns:
        IPA transcription string

    Raises:
        RuntimeError: If phonemizer/espeak-ng is not installed
    """
    if not _phonemizer_available():
        raise RuntimeError(
            "phonemizer is not installed. Install with:\n"
            "  pip install phonemizer\n"
            "  brew install espeak-ng  # macOS\n"
            "  apt install espeak-ng   # Linux"
        )

    from phonemizer import phonemize

    ipa = phonemize(
        text,
        language=language,
        backend="espeak",
        strip=True,
        preserve_punctuation=preserve_punctuation,
        with_stress=True,
    )

    return ipa.strip()


def text_to_ipa_with_pauses(
    text: str,
    language: str = "en-us",
) -> str:
    """Convert text to IPA with explicit pause markers between sentences.

    Splits on sentence boundaries (., !, ?) and inserts spaces between
    words (which the synthesizer treats as word-boundary pauses).

    Args:
        text: Input text
        language: Language code

    Returns:
        IPA string with word boundaries marked by spaces
    """
    import re

    # Split into sentences
    sentences = re.split(r'([.!?]+)', text)
    parts = []

    for part in sentences:
        part = part.strip()
        if not part or re.match(r'^[.!?]+$', part):
            continue
        try:
            ipa = text_to_ipa(part, language)
            if ipa:
                parts.append(ipa)
        except RuntimeError:
            # Phonemizer not available — pass through as-is
            parts.append(part)

    return "  ".join(parts)  # double space = longer pause


def auto_to_ipa(text: str, input_format: str = "auto") -> str:
    """Convert input text to IPA based on detected or specified format.

    Args:
        text: Input text
        input_format: "ipa" (passthrough), "xsampa", "text", or "auto" (detect)

    Returns:
        IPA string
    """
    if input_format == "ipa":
        return text

    if input_format == "xsampa":
        return xsampa_to_ipa(text)

    if input_format == "text":
        return text_to_ipa_with_pauses(text)

    # Auto-detect
    # If it contains IPA characters, treat as IPA
    ipa_chars = set("ɪɛæɑɔʊəɜɹʃʒθðŋʔɡɫ")
    if any(c in ipa_chars for c in text):
        return text

    # If it contains X-SAMPA special chars, treat as X-SAMPA
    xsampa_chars = set("{}@\\")
    if any(c in xsampa_chars for c in text):
        return xsampa_to_ipa(text)

    # Otherwise, treat as text
    if _phonemizer_available():
        return text_to_ipa_with_pauses(text)

    # Last resort: pass through (user probably typed IPA)
    return text
