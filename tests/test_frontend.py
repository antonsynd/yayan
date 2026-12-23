"""Tests for characters -> Middle Chinese IPA.

UPSTREAM_DIGESTS and UPSTREAM_SAMPLES were produced by running the original JavaScript
(nk2028/tshet-uinh-examples @ 4a2e21e, with tshet-uinh 0.15.4) over every attested
phonological position, so they check the Python ports against their source.
"""

import hashlib
import subprocess
import sys
import unicodedata
from pathlib import Path

import pytest

pytest.importorskip("tshet_uinh")
pytest.importorskip("pypinyin")
pytest.importorskip("opencc")

from tshet_uinh import 資料  # noqa: E402

from yayan.frontend import (  # noqa: E402
    CONTOURS,
    DEFAULT_SYSTEM,
    SYSTEMS,
    contour,
    ipa_string,
    readings,
    to_ipa,
)
from yayan.frontend.mandarin import regular_reflex  # noqa: E402
from yayan.frontend.old_chinese import readings as old_chinese_readings  # noqa: E402
from yayan.frontend.reconstructions import baxter, derive, parse_position  # noqa: E402
from yayan.frontend.variants import VARIANTS  # noqa: E402
from yayan.ipa.features import (  # noqa: E402
    SUPRASEGMENTALS,
    TONE_MARKS,
    PhononFeatureEncoder,
    tokenize_ipa,
)

POSITIONS = sorted(p.描述 for p in 資料.iter音韻地位())

UPSTREAM_DIGESTS = {
    "unt": "90f07913e105bdad4a5674406b3306dd78686d94a20df1ddfe4e8e707d24815e",
    "unt_rtr": "98c3e7abf854135c2790525db61337a0bde3a32831bc1198be2e630878c481d1",
    "karlgren": "fc87b732a6a2717db5d667113dc371a6797257824c5efe30f743cc4fb95f3e5e",
    "wangli": "d8a779d4611ec746d29c4a6cae0ea500ffcac03b0dde645cbbeea776071f8082",
    "panwuyun": "d1db5ebf9a59b0c07346c107947ac2310341d6114bb3c4304940dee77547ef7a",
    "baxter": "5920c916c6d53b5a673155bed6210bb5101c50971ad7f5692f5c19e638b2aa01",
    "putonghua": "f0595f1613efb904c1b41e992e11beb517f19b97c360ff407a240f35ec873bca",
}

SAMPLE_COLUMNS = ("unt", "unt_rtr", "karlgren", "wangli", "panwuyun", "baxter", "putonghua")
UPSTREAM_SAMPLES = {
    "端一東平": ("tuŋ", "t̙uŋ", "tuŋ", "tuŋ", "tuŋ", "tuwng", "dong1"),
    "見三C東平": ("kɰuŋ", "kuŋ", "ki̯uŋ", "kĭuŋ", "kɨuŋ", "kjuwng", "jiong1"),
    "見開二麻平": ("kaˤ", "qaˤ", "ka", "ka", "kᵚæ", "kae", "jia1"),
    "羣開三B支平": ("ɡɹie̯", "ɡɹie̯", "ɡʱjie̯", "ɡʱĭe", "ɡɨe", "gje", "qi2"),
    "明三C微平": ("mɰuj", "muj", "mjwe̯i", "mĭwəi", "mʷɨɤi", "mj+j", "wei2"),
    "日開三真入": ("ɲit", "ɲit", "ȵʑi̯ĕt", "nʑĭĕt", "ȵit", "nyit", "ri4"),
    "從一東平": ("dzuŋ", "d̙z̙uŋ", "dzʱuŋ", "dzʱuŋ", "dzuŋ", "dzuwng", "cong2"),
}


def _port(column, position):
    if column == "baxter":
        return baxter(parse_position(position))
    if column == "putonghua":
        return regular_reflex(position)
    return derive(position, column)[1]


def _nfd(text):
    return unicodedata.normalize("NFD", text)


@pytest.mark.parametrize("position", UPSTREAM_SAMPLES)
def test_ports_match_upstream_samples(position):
    actual = [_nfd(_port(column, position)) for column in SAMPLE_COLUMNS]
    assert actual == [_nfd(x) for x in UPSTREAM_SAMPLES[position]]


@pytest.mark.parametrize("column", UPSTREAM_DIGESTS)
def test_ports_match_upstream_on_every_position(column):
    assert len(POSITIONS) == 3804
    dump = "".join(f"{p}\t{_nfd(_port(column, p))}\n" for p in POSITIONS)
    assert hashlib.sha256(dump.encode()).hexdigest() == UPSTREAM_DIGESTS[column]


# --- IPA inventory ----------------------------------------------------------


@pytest.mark.parametrize("system", SYSTEMS)
def test_ipa_tokenizes_losslessly(system):
    for position in POSITIONS:
        ipa = derive(position, system)[0]
        tokens = tokenize_ipa(ipa)
        assert "".join(tokens) == _nfd(ipa)
        assert not [t for t in tokens if t in TONE_MARKS or t in SUPRASEGMENTALS]


@pytest.mark.parametrize("system", SYSTEMS)
def test_no_phones_unknown_to_encoder(system):
    encoder = PhononFeatureEncoder()
    phones = {t for p in POSITIONS for t in tokenize_ipa(derive(p, system)[0])}
    assert {t for t in phones if not any(encoder.encode_phoneme(t))} == set()


@pytest.mark.parametrize("system", SYSTEMS)
def test_checked_tone_has_stop_coda(system):
    for position in POSITIONS:
        ipa = derive(position, system)[0]
        assert (ipa[-1] in "ptk") == (position[-1] == "入"), (position, ipa)


# --- readings ---------------------------------------------------------------


@pytest.mark.parametrize("char", "東長樂行重還")
def test_candidates_are_the_rhyme_book_entries(char):
    expected = list(dict.fromkeys(e.音韻地位.描述 for e in 資料.query字頭(char)))
    candidates = readings(char)
    assert [r.position for r in candidates] == expected
    for r in candidates:
        assert r.tone == r.position[-1]
        assert (r.ipa, r.notation) == derive(r.position)


def test_one_record_per_character_and_default_system():
    text = "白日，abc 山。\n"
    result = to_ipa(text)
    assert "".join(s.char for s in result) == text
    assert [s.kind for s in result] == (
        ["han"] * 2 + ["punct"] + ["other"] * 4 + ["han", "punct", "punct"]
    )
    assert result == to_ipa(text, DEFAULT_SYSTEM)
    assert [s.pause for s in result if s.kind == "punct"] == ["|", "‖", "‖"]


def test_variants_resolve_to_headwords():
    heads = {e.字頭 for e in 資料.廣韻.iter條目()}
    assert set(VARIANTS.values()) <= heads
    assert set(VARIANTS) & heads == {"為"}
    (syllable,) = to_ipa("間")
    assert syllable.headword == "閒"
    assert syllable.candidates == readings("閒")
    assert readings("為") == readings("爲")


def test_simplified_input():
    simplified, traditional = to_ipa("头发，发展", simplified=True), to_ipa("頭髮，發展")
    assert [s.reading for s in simplified] == [s.reading for s in traditional]
    assert "".join(s.char for s in simplified) == "头发，发展"


def test_unknown_character():
    result = to_ipa("瀟湘")
    assert (result[0].kind, result[0].reading) == ("unknown", None)
    with pytest.raises(ValueError, match="瀟"):
        ipa_string(result)
    assert ipa_string(result, skip_unknown=True) == derive("心開三陽平")[0]


def test_unknown_system():
    with pytest.raises(ValueError, match="panwuyun"):
        to_ipa("東", "nope")


# --- polyphones -------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "index", "position"),
    [
        ("音樂", 1, "疑二江入"),
        ("快樂", 1, "來開一唐入"),
        ("重陽", 0, "澄三鍾平"),
        ("銀行", 1, "匣開一唐平"),
        ("行人", 0, "匣開二庚平"),
        ("長安", 0, "澄開三陽平"),
    ],
)
def test_context_selects_reading(text, index, position):
    syllable = to_ipa(text)[index]
    assert len(syllable.candidates) > 1
    assert syllable.reading.position == position


@pytest.mark.parametrize(
    ("text", "index", "position"),
    [("校長", 1, "知開三陽上"), ("長大", 0, "知開三陽上"), ("命令", 1, "來開三清去")],
)
def test_phrase_evidence_beats_verse_preference(text, index, position):
    """The phrase confirms the citation reading, so VERSE_TONE must not apply."""
    syllable = to_ipa(text)[index]
    assert syllable.reading.position == position
    assert syllable.reason.startswith("mandarin")


def test_verse_preference_applies_without_phrase_evidence():
    (syllable,) = to_ipa("長")
    assert (syllable.reading.position, syllable.reason) == ("澄開三陽平", "verse")


def test_overrides():
    by_char = to_ipa("行行", overrides={"行": "匣開一唐平", 1: "haengH"})
    assert [s.reading.position for s in by_char] == ["匣開一唐平", "匣開二庚去"]
    assert {s.reason for s in by_char} == {"override"}
    supplied = to_ipa("瀟", overrides={"瀟": "心開四蕭平"})[0]
    assert supplied.reading.ipa == derive("心開四蕭平")[0]
    with pytest.raises(ValueError, match="匣開一唐平"):
        to_ipa("行", overrides={"行": "nonsense"})


def test_choose_hook():
    calls = []

    def choose(text, index, candidates):
        calls.append((text, index, len(candidates)))
        return len(candidates) - 1 if index == 1 else None

    default, hooked = to_ipa("長長東"), to_ipa("長長東", choose=choose)
    assert [c[1] for c in calls] == [0, 1]
    assert hooked[0] == default[0]
    assert (hooked[1].chosen, hooked[1].reason) == (len(readings("長")) - 1, "override")
    with pytest.raises(ValueError):
        to_ipa("長", choose=lambda *_: 99)


# --- output -----------------------------------------------------------------


def test_ipa_string_and_contours():
    result = to_ipa("白日，「山」。")
    ipa = [s.reading.ipa for s in result if s.reading]
    assert ipa_string(result) == f"{ipa[0]}.{ipa[1]}|{ipa[2]}‖"
    # 白 is 全濁 入, 日 次濁 入, 山 全清 平
    low, high = CONTOURS["unt"]["low"], CONTOURS["unt"]["high"]
    assert ipa_string(result, tones=True) == (
        f"{ipa[0]}{low[3]}.{ipa[1]}{high[3]}|{ipa[2]}{high[0]}‖"
    )
    assert contour("去", "全濁", "pan2013") == contour("去", "全清", "pan2013")
    with pytest.raises(ValueError):
        contour("平", "全清", "nope")


def test_old_chinese_is_an_explicit_stub():
    with pytest.raises(NotImplementedError):
        old_chinese_readings("東")


def test_cli():
    script = Path(__file__).parents[1] / "scripts" / "hanzi_to_ipa.py"
    run = subprocess.run(
        [sys.executable, str(script), "--plain", "--system", "panwuyun", "東"],
        capture_output=True,
        encoding="utf-8",
        check=True,
    )
    assert run.stdout.strip() == derive("端一東平", "panwuyun")[0]
