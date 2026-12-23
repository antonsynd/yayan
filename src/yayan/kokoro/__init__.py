"""Stock Kokoro-82M driven by raw phoneme strings (its G2P is never called).

How misaki 0.9.4, Kokoro's G2P library, writes Mandarin
-------------------------------------------------------
Read from ``misaki/zh.py``, ``misaki/transcription.py`` and
``misaki/zh_frontend.py``. There are two incompatible schemes.

Kokoro-82M (v1.0, the model used here, ``zf_*``/``zm_*`` voices) uses
``ZHG2P(version=None)``: pinyin -> IPA, then ``ZHG2P.retone``.

* Tones are arrows, not Chao letters: tone 1 ``˥`` -> ``→``, tone 2 ``˧˥`` ->
  ``↗``, tone 3 ``˧˩˧`` -> ``↓``, tone 4 ``˥˩`` -> ``↘``; neutral tone is
  unmarked. The arrow follows the nuclear vowel or diphthong, before a coda
  nasal (中国话 -> ``ꭧʊ→ŋkwo↗ xwa↘``).
* Affricates are single characters: ``ʦ`` (ts), ``ʨ`` (tɕ), ``ꭧ`` (U+AB67,
  ʈʂ); aspiration is a following ``ʰ``.
* The apical vowels of zhi/chi/shi/ri and zi/ci/si are both written ``ɨ``.
* The non-syllabic mark U+032F in ``ai̯ au̯ ei̯ ou̯`` is removed.
* No syllable separator; words are separated by spaces.

Kokoro-82M-v1.1-zh (a different checkpoint, not used here) uses
``ZHFrontend``: Bopomofo letters and some Chinese characters as custom symbols
(``ZH_MAP``), with tones as the digits 1-5.

The v1.0 vocabulary also holds custom English codes (``A I O W Y Q S T``,
``ᵊ ᵻ``). It has no ``ɦ ʑ ʐ ʷ``, no unreleased mark ``̚`` and no Chao tone
letters.
"""

from .mapping import MappingResult, Unsupported, map_ipa
from .synth import DEFAULT_VOICE, SAMPLE_RATE, KokoroSynthesizer
from .vocab import DEFAULT_REPO_ID, load_vocab

__all__ = [
    "DEFAULT_REPO_ID",
    "DEFAULT_VOICE",
    "SAMPLE_RATE",
    "KokoroSynthesizer",
    "MappingResult",
    "Unsupported",
    "load_vocab",
    "map_ipa",
]
