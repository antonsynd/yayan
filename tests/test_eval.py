"""Scoring and normalization math for yayan.eval.  No model, no audio."""

import pytest

from yayan.eval.scoring import (
    Normalization,
    aggregate,
    align,
    feature_vector,
    phones,
    removed_characters_in,
    score,
    substitution_cost,
)


def test_default_normalization_strips_prosody_and_tone():
    assert phones("ˈpʰaːŋ˥˩. má t̚") == ["pʰ", "a", "ŋ", "m", "a", "t"]


def test_options_can_be_turned_off():
    norm = Normalization(strip_length=False, strip_unreleased=False)
    assert phones("aːt̚", norm) == ["aː", "t̚"]
    assert phones("tʰa", Normalization(strip_aspiration=True)) == ["t", "a"]
    assert phones("tʷã", Normalization(strip_all_diacritics=True)) == ["t", "a"]


@pytest.mark.parametrize(
    "variant, canonical",
    [("g", "ɡ"), ("t͡ɕ", "tɕ"), ("ʨʰ", "tɕʰ"), ("tʂ", "ʈʂ"), ("ɚ", "ə˞")],
)
def test_spelling_variants_agree(variant, canonical):
    assert phones(variant) == phones(canonical)


def test_affricate_is_stop_plus_fricative():
    assert phones("tɕʰa") == ["t", "ɕʰ", "a"]
    assert phones("pat.sa") == ["p", "a", "t", "s", "a"]


def test_boundaries_do_not_change_tokenization():
    assert phones("kat.sa") == phones("katsa")


def test_coda_and_onset_are_not_fused_into_labial_velar():
    assert phones("aŋ.ma") == ["a", "ŋ", "m", "a"]
    assert phones("ak.pʰa") == ["a", "k", "pʰ", "a"]


def test_c_cedilla_survives():
    assert phones("ça", Normalization(strip_all_diacritics=True)) == ["ç", "a"]


def test_nasalization_is_not_a_tone():
    assert phones("ã́") == ["ã"]


def test_removed_characters_are_counted():
    counts = removed_characters_in("b̤a˥", Normalization())
    assert counts == {"\u0324": 1, "˥": 1}


def test_alignment_counts():
    result = align(list("abcd"), list("axcde"))
    assert (result.substitutions, result.insertions, result.deletions) == (1, 1, 0)
    assert result.error_rate == pytest.approx(0.5)
    assert align(list("abc"), list("ac")).deletions == 1


def test_alignment_empty_sides():
    assert align([], []).error_rate == 0.0
    assert align([], ["a"]).error_rate == 1.0
    assert align(["a", "b"], []).error_rate == 1.0


def test_feature_costs_are_ordered():
    assert 0 < substitution_cost("t", "d") < substitution_cost("t", "a") == 1.0
    assert substitution_cost("p", "t") < substitution_cost("p", "l")
    assert substitution_cost("i", "e") < substitution_cost("i", "ɑ")
    assert substitution_cost("ɕ", "ʃ") < substitution_cost("ɕ", "m")
    assert substitution_cost("k", "kʷ") > 0
    assert substitution_cost("t", "t") == 0


def test_unknown_phone_costs_one_and_is_reported():
    assert feature_vector("ɓ") is None
    assert substitution_cost("ɓ", "b") == 1.0
    assert score(["ɓ", "ɕ"], ["b", "ɕ"])["unknown_to_encoder"] == ["ɓ"]


def test_weighted_per_is_lower_than_plain_for_near_misses():
    result = score(["t", "a"], ["d", "a"])
    assert result["per"] == pytest.approx(0.5)
    assert 0 < result["weighted_per"] < 0.5


def test_aggregate_pools_by_reference_length():
    summary = aggregate([score(["t"], ["d"]), score(list("abc"), list("abc"))])
    assert summary["per"] == pytest.approx(0.25)
    assert summary["top_substitutions"] == [["t", "d", 1]]
