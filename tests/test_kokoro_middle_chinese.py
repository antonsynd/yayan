"""Bridge from front-end syllables to stock-Kokoro phonemes (no model needed)."""

import pytest

pytest.importorskip("tshet_uinh")

from yayan.frontend import to_ipa
from yayan.kokoro.middle_chinese import _insert_after_nucleus, to_kokoro, tone_arrow

# Enough of Kokoro's vocabulary for these tests.
VOCAB = set("abdeijklmnopstuwxzŋɑɕɖəɡɣɨɲʂʈʒʔʰʣʥʦʨꭧ→↗↘↓ ,.")


def test_tone_arrow_reduces_contours():
    assert tone_arrow("˦") == tone_arrow("˨") == "→"
    assert tone_arrow("˦˥") == "↗"
    assert tone_arrow("˦˩") == "↘"


def test_arrow_goes_after_last_vowel():
    assert _insert_after_nucleus("ɣwɑŋ", "→") == "ɣwɑ→ŋ"
    assert _insert_after_nucleus("lju", "→") == "lju→"
    assert _insert_after_nucleus("m", "→") == "m→"


def test_output_stays_inside_vocab_and_reports_losses():
    syllables = to_ipa("白日依山盡，黃河入海流。")
    result = to_kokoro(syllables, VOCAB)
    assert set(result.phonemes) <= VOCAB
    assert not result.unsupported
    assert ("ˤ", "") in result.substituted  # 白 and 山 are Division II in `unt`
    assert ", " in result.phonemes
    assert "|" in result.ipa and "→" not in result.ipa


def test_no_tones():
    result = to_kokoro(to_ipa("東"), VOCAB, tones=False)
    assert not set(result.phonemes) & set("→↗↘↓")


def test_unknown_character_raises():
    syllables = to_ipa("瀟")  # not in the rhyme-book data
    assert syllables[0].kind == "unknown"
    with pytest.raises(ValueError):
        to_kokoro(syllables, VOCAB)


def test_adjacent_pauses_keep_the_stronger():
    result = to_kokoro(to_ipa("東，。山"), VOCAB, tones=False)
    assert ". " in result.phonemes and "," not in result.phonemes
    assert "‖" in result.ipa
