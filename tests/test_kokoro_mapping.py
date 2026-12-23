import json

import pytest

from yayan.kokoro import load_vocab, map_ipa

# A small stand-in for Kokoro's vocabulary; no model download.
VOCAB = {s: i for i, s in enumerate(" ,.ːʰʲ̃↗TAaikŋtuɡçʦʥꭧxɑ", start=1)}


def test_supported_input_passes_through():
    result = map_ipa("tʰuŋ, kã", VOCAB)
    assert result.kokoro_phonemes == "tʰuŋ, ka\u0303"
    assert result.unsupported == []


def test_notational_rewrites():
    assert map_ipa("g", VOCAB).kokoro_phonemes == "ɡ"
    assert map_ipa("tsʰa dʑi ʈ͡ʂu", VOCAB).kokoro_phonemes == "ʦʰa ʥi ꭧu"
    assert map_ipa("ça", VOCAB).kokoro_phonemes == "ça"


def test_unsupported_diacritic_is_reported_and_base_kept():
    result = map_ipa("ak̚", VOCAB)
    assert result.kokoro_phonemes == "ak"
    assert [(u.item, u.token, u.kind) for u in result.unsupported] == [
        ("\u031a", "k\u031a", "modifier")
    ]


def test_unsupported_base_takes_its_modifiers_with_it():
    result = map_ipa("aɦʲa", VOCAB)
    assert result.kokoro_phonemes == "aa"
    assert result.unsupported_items == ["ɦ", "ʲ"]


def test_mark_discarded_by_tokenizer_is_still_reported():
    result = map_ipa("tʰ̚a", VOCAB)
    assert result.kokoro_phonemes == "tʰa"
    assert result.unsupported_items == ["\u031a"]


def test_custom_codes_and_syllable_break_are_not_taken_as_ipa():
    result = map_ipa("a.Ta", VOCAB)
    assert result.kokoro_phonemes == "aa"
    assert result.unsupported_items == [".", "T"]


def test_substitutions_are_explicit_and_recorded():
    result = map_ipa("ɦak̚", VOCAB, {"ɦ": "x", "\u031a": ""})
    assert result.kokoro_phonemes == "xak"
    assert result.substituted == [("ɦ", "x"), ("\u031a", "")]
    assert result.unsupported == []


def test_substitution_outside_vocab_is_rejected():
    with pytest.raises(ValueError):
        map_ipa("a", VOCAB, {"a": "ɶ"})


def test_load_vocab_reads_config(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"vocab": {"a": 1}}), encoding="utf-8")
    assert load_vocab(config) == {"a": 1}


def test_c_cedilla_and_dropped_length():
    vocab = set("açkː")
    assert map_ipa("ça", vocab).unsupported_items == []
    dropped = map_ipa("kɶː", vocab)  # the length mark must not move onto k
    assert dropped.kokoro_phonemes == "k"
    assert dropped.unsupported_items == ["ɶ", "ː"]
