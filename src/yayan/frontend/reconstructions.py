"""Phonological position (音韻地位) -> segmental IPA, for several reconstructions.

The derivation rules are ported from nk2028/tshet-uinh-examples (MIT, Copyright
(c) 2020-2026 nk2028), commit 4a2e21e32fed841f78a557bf4b3220d9b62fd5ab, files
unt.js, karlgren.js, wangli.js, panwuyun.js and baxter.js. Each port reproduces
the upstream output string exactly (tests/test_frontend.py holds digests of the
upstream output over every attested position); `to_standard_ipa` then rewrites
Sinological notation into symbols `yayan.ipa.tokenize_ipa` can segment.

Nothing here encodes tone: the 平上去入 category travels separately, and 入聲 shows
up in the segments only as its stop coda.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

from tshet_uinh import 音韻地位 as Position

# ---------------------------------------------------------------------------
# Shared tables
# ---------------------------------------------------------------------------

_INITIALS = {
    "幫": "p", "滂": "pʰ", "並": "b", "明": "m",
    "端": "t", "透": "tʰ", "定": "d", "泥": "n", "來": "l",
    "知": "ʈ", "徹": "ʈʰ", "澄": "ɖ", "孃": "ɳ",
    "見": "k", "溪": "kʰ", "羣": "ɡ", "疑": "ŋ",
    "精": "ts", "清": "tsʰ", "從": "dz", "心": "s", "邪": "z",
    "莊": "tʂ", "初": "tʂʰ", "崇": "dʐ", "生": "ʂ", "俟": "ʐ",
    "章": "tɕ", "昌": "tɕʰ", "常": "dʑ", "書": "ɕ", "船": "ʑ",
}  # fmt: skip



def _nucleus(table: dict[str, str], rime: str) -> tuple[str, int]:
    """Find `rime` in a {nucleus: rimes-by-coda-column} table."""
    for vowel, rimes in table.items():
        if rime in rimes:
            return vowel, rimes.index(rime)
    raise ValueError(f"rime not covered: {rime}")


def _codas(p: Position, open_: str, checked: str) -> list[str]:
    row = checked if p.聲 == "入" else open_
    return ["", *(c.strip() for c in row)]


# ---------------------------------------------------------------------------
# unt (Wang & Gong 2026, per the upstream header)
# ---------------------------------------------------------------------------

_UNT_RIMES = [
    ("脂　│　　　│幽　│　　│真臻　│侵　　", "i"),
    ("之　│微　　│　　│蒸　│殷　　│　　　", "ɨ"),
    ("尤侯│＿＿＿│＿＿│東＿│文＿＿│＿＿＿", "u"),
    ("支　│齊祭　│蕭宵│青　│先仙　│鹽添　", "e"),
    ("佳　│皆　　│　　│耕　│山　　│咸　　", "eˤ"),
    ("魚　│灰咍廢│豪　│登　│元魂痕│覃嚴凡", "ə"),
    ("虞模│　　　│　　│冬鍾│　　　│　　　", "o"),
    ("＿＿│＿＿＿│＿＿│江＿│＿＿＿│＿＿＿", "oˤ"),
    ("麻　│夬　　│肴　│庚清│刪　　│銜　　", "a"),
    ("歌　│泰　　│　　│陽唐│寒　　│談　　", "ɑ"),
]
_RTR = "\u0319"


def _unt(p: Position, *, rtr: bool) -> str:
    """unt's reconstruction.

    The scheme requires Division III to be told apart from the rest in one of two
    notations: `rtr=True` marks non-III onsets (RTR diacritic / uvulars),
    `rtr=False` marks III with a medial (ɰ, ɹ, j) and leaves other onsets plain.
    """
    for c1, ab in (("微", "脂"), ("殷文", "真"), ("元", "仙"), ("嚴凡", "鹽")):
        if p.屬於(f"銳音 {c1}韻"):
            p = p.調整(f"{ab}韻")
    if p.屬於("銳音 幽韻"):
        p = p.調整("尤韻 開合中立" + (" 四等" if p.組 == "端" else ""))
    if p.屬於("明母 尤韻"):
        p = p.調整("侯韻 一等 不分類")

    if p.屬於("云母 開口 非 (深咸攝 入聲)"):
        onset = ""
    else:
        onset = {
            **_INITIALS, "曉": "x", "匣": "ɣ", "云": "w", "影": "ʔ", "日": "ɲ", "以": "j",
        }[p.母]  # fmt: skip
    if rtr and p.屬於("(幫端精見影組 或 來母) 非 三等"):
        onset = "".join(c if c == "ʰ" else c + _RTR for c in onset)
        uvular = {"k": "q", "kʰ": "qʰ", "ŋ": "ɴ", "x": "χ", "ɣ": "ʁ"}
        onset = uvular.get(onset.replace(_RTR, ""), onset)

    medial = {"A": "j", "B": "ɹ"}.get(p.類 or "", "")
    if p.屬於("合口 非 云母"):
        medial += "w"

    row, vowel = next(r for r in _UNT_RIMES if p.韻 in r[0])
    if p.韻 in "麻夬肴庚清刪銜" and p.等 == "二":
        vowel = "aˤ"
    column = next(i for i, cell in enumerate(row.split("│")) if p.韻 in cell)
    coda = ["", *"jwŋnm"][column]
    if p.聲 == "入":
        coda = {"ŋ": "k", "n": "t", "m": "p"}[coda]

    if not rtr:
        if p.類 == "C":
            medial = "ɰ" + medial
        elif p.屬於("莊組 三等"):
            medial = "ɹ" + medial
        elif p.屬於("銳音 三等 非 以母"):
            medial = "j" + medial

    if p.韻 == "支":
        vowel = "ie̯"
    elif p.屬於("微韻 非 開口"):
        vowel = "u"

    if p.等 == "四" and vowel == "a":  # 爹
        medial = "j" + medial
    if vowel[0] == "i":
        medial = medial.replace("j", "", 1)
    elif vowel[0] == "ɨ":
        medial = medial.replace("ɰ", "", 1)
    elif vowel[0] in "uo":
        medial = medial.replace("w", "", 1)
    return onset + medial + vowel + coda


# ---------------------------------------------------------------------------
# Karlgren (later works: Grammata Serica etc.)
# ---------------------------------------------------------------------------

_KARLGREN_INITIALS = {
    **_INITIALS,
    "並": "bʱ", "定": "dʱ", "羣": "ɡʱ", "從": "dzʱ", "崇": "dʐʱ", "俟": "dʐʱ",
    "知": "ȶ", "徹": "ȶʰ", "澄": "ȡʱ", "孃": "ȵ",
    "影": "ʔ", "曉": "x", "匣": "ɣ", "以": "", "云": "j",
    "船": "dʑʱ", "常": "ʑ", "日": "ȵʑ",
}  # fmt: skip
_KARLGREN_VOWELS = {
    "i": "脂", "u": "虞東",
    "ĕ": "　　　真幽　", "ə̆": "　蒸　殷　侵", "ŏ": "魚鍾", "e̯i": "微", "ə̯̆u": "尤",
    "e": "　青齊先蕭添", "ə": "　登　痕　　", "o": "模冬", "ie̯": "支", "ə̯u": "侯",
    "ɛ": "　清祭仙宵鹽", "ɐ": "　庚廢元　嚴", "ɔ": "　江",
    "æ": "　耕　臻　　",
    "ă": "　　皆山　咸", "ɑ̆": "　　咍　　覃",
    "a": "麻陽佳刪肴銜", "ɑ": "歌唐泰寒豪談",
}  # fmt: skip
_KARLGREN_U = ("模冬灰文魂韻", "歌寒韻 非 開口", "真韻 合口 (A類 或 銳音 非 莊組)")
_KARLGREN_W = (
    "合口 非 虞韻 或 魚鍾凡韻",
    "幫組 (微廢元韻 或 庚韻 三等 或 陽夬刪韻 或 皆韻 或 山韻 入聲 或 泰韻 或 唐韻 舒聲)",
    "明母 耕韻",
)


def _karlgren(p: Position) -> str:
    rime = {"文": "殷", "魂": "痕", "灰": "咍", "凡": "嚴", "之": "脂", "夬": "佳"}.get(p.韻, p.韻)
    vowel, column = _nucleus(_KARLGREN_VOWELS, rime)
    coda = _codas(p, "ŋinum", "k t p")[column]
    vowel = {"ə̆": "ə", "ŏ": "o"}.get(vowel, vowel)
    if vowel == "ə̯̆u":
        vowel = "ə̯u"

    medial = "j" if p.屬於("止攝 (鈍音 非 云母 或 來母)") else ""
    if p.屬於("三等 非 止攝"):
        medial += "i̯"
    if p.等 == "四":
        medial += "i"
    if any(map(p.屬於, _KARLGREN_U)):
        medial += "u"
    elif any(map(p.屬於, _KARLGREN_W)):
        medial += "w"
    return _KARLGREN_INITIALS[p.母] + medial + vowel + coda


# ---------------------------------------------------------------------------
# Wang Li (漢語史稿)
# ---------------------------------------------------------------------------

_WANGLI_INITIALS = {
    **_KARLGREN_INITIALS,
    "孃": "n", "云": "ɣ", "以": "j", "影": "", "日": "nʑ",
    "莊": "tʃ", "初": "tʃʰ", "崇": "dʒʱ", "生": "ʃ", "俟": "dʒʱ",
}  # fmt: skip
_WANGLI_VOWELS = {
    "i": "脂", "u": "模東",
    "ĕ": "　　　真　侵",
    "e": "支青齊先蕭添", "ə": "之蒸微文尤　", "o": "魚冬",
    "ɛ": "　清祭仙宵鹽", "ɔ": "　江",
    "æ": "　耕夬山　　", "ɐ": "　庚廢元　嚴", "ɒ": "　　咍　　覃",
    "a": "麻陽佳刪肴銜", "ɑ": "歌唐泰寒豪談",
}  # fmt: skip


def _wangli(p: Position) -> str:
    rime = {
        "鍾": "冬", "虞": "模", "皆": "廢", "灰": "咍", "臻": "先", "殷": "文", "魂": "文",
        "痕": "文", "登": "蒸", "侯": "尤", "幽": "尤", "咸": "嚴", "凡": "嚴",
    }.get(p.韻, p.韻)  # fmt: skip
    vowel, column = _nucleus(_WANGLI_VOWELS, rime)
    coda = _codas(p, "ŋinum", "k t p")[column]
    medial = ""
    if p.韻 in "齊先蕭青添幽":
        medial = "i"
    elif p.屬於("三四等 非 脂韻"):
        medial = "ĭ"
    if p.屬於(
        "冬灰文魂韻 或 泰寒歌韻 非 開口 或 唐登韻 合口 或 真韻 合口 (A類 或 銳音 非 莊組)"
    ):
        medial += "u"
    elif p.屬於("合口 非 虞韻 或 鍾凡韻 或 幫組 微廢元陽韻"):
        medial += "w"
    return _WANGLI_INITIALS[p.母] + medial + vowel + coda


# ---------------------------------------------------------------------------
# Pan Wuyun (漢語古音手冊, 2023)
# ---------------------------------------------------------------------------

_PAN_INITIALS = {
    **_INITIALS, "影": "ʔ", "曉": "h", "匣": "ɦ", "云": "ɦᶤ", "日": "ȵ", "以": "j",
}  # fmt: skip
_PAN_VOWELS = {
    "ɪ": "　　　臻　　",
    "i": "脂　侵真　幽", "ɨ": "之蒸　殷微尤", "u": "侯東　文　　",
    "e": "　青添先齊蕭", "ə": "　登覃痕咍　", "o": "模冬　魂灰　",
    "ᴇ": "支清鹽仙祭宵", "ɤ": "魚　　元　　", "ʊ": "虞鍾",
    "ɛ": "佳耕咸山皆　", "a": "　陽嚴　廢　", "ɔ": "　江",
    "æ": "麻庚銜刪夬肴", "ɑ": "歌唐談寒泰豪",
}  # fmt: skip


def _panwuyun(p: Position) -> str:
    rime = "嚴" if p.韻 == "凡" else p.韻
    vowel, column = _nucleus(_PAN_VOWELS, rime)
    # 入聲 has only three codas; upstream indexes the same columns
    coda = ["", *("kpt" if p.聲 == "入" else "ŋmniu")][column]

    medial = ""
    if p.呼 == "合" and coda not in ("m", "p", "u") and vowel not in "uoʊɔ":
        medial += "ʷ"
    if (
        p.組 == "幫"
        and coda not in ("ŋ", "k", "m", "p", "u")
        and vowel in "ɨəɤaɑ"
        and p.韻 != "泰"
    ):
        medial += "ʷ"
    if p.屬於("庚韻 三等"):
        medial += "ɨ"
    else:
        if p.屬於("二等 或 B類 非 蒸幽韻 非 云母") or (
            vowel in "ɪiᴇæ" and p.屬於("莊組 三等 非 庚韻")
        ):
            medial += "ᵚ" if p.等 == "二" else "ɨ"
        if (p.等 == "三" and vowel not in "ɪiɨ" and "ɨ" not in medial) or p.屬於(
            "端組 麻庚清韻 四等"
        ):
            medial += "i" if vowel in "ᴇæ" else "ɨ"
    if vowel in "oʊ" and not medial:
        medial = "u̯"
    if p.韻 == "凡":
        medial += "u̯"
    vowel = {"尤": "i", "幽": "ɨ", "微": "ɤ", "支": "e"}.get(p.韻, vowel)
    if p.韻 == "微":
        medial += "ɨ"
    return _PAN_INITIALS[p.母] + medial + vowel + coda


# ---------------------------------------------------------------------------
# Baxter's transcription (2014 conventions): a notation, not a sound value.
# Tone letters are included because they are part of the transcription.
# ---------------------------------------------------------------------------

_BAXTER_INITIALS = {
    "幫": "p", "滂": "ph", "並": "b", "明": "m",
    "端": "t", "透": "th", "定": "d", "泥": "n", "來": "l",
    "知": "tr", "徹": "trh", "澄": "dr", "孃": "nr",
    "精": "ts", "清": "tsh", "從": "dz", "心": "s", "邪": "z",
    "莊": "tsr", "初": "tsrh", "崇": "dzr", "生": "sr", "俟": "zr",
    "章": "tsy", "昌": "tsyh", "常": "dzy", "日": "ny", "書": "sy", "船": "zy", "以": "y",
    "見": "k", "溪": "kh", "羣": "g", "疑": "ng",
    "影": "'", "曉": "x", "匣": "h", "云": "h",
}  # fmt: skip
_BAXTER_RIMES = {
    "東": "uwng", "冬": "owng", "模": "u", "泰": "aj", "灰": "oj", "咍": "oj", "魂": "on",
    "痕": "on", "寒": "an", "豪": "aw", "歌": "a", "唐": "ang", "登": "ong", "侯": "uw",
    "覃": "om", "談": "am",
    "江": "aewng", "佳": "ea", "皆": "eaj", "夬": "aej", "刪": "aen", "山": "ean", "肴": "aew",
    "麻": "ae", "庚": "aeng", "耕": "eang", "咸": "eam", "銜": "aem",
    "齊": "ej", "先": "en", "蕭": "ew", "青": "eng", "添": "em",
    "支": "je", "脂": "ij", "之": "i", "微": "j+j", "魚": "jo", "虞": "ju", "祭": "jej",
    "廢": "joj", "宵": "jew", "尤": "juw", "幽": "jiw",
    "鍾": "jowng", "真": "in", "臻": "in", "文": "jun", "殷": "j+n", "元": "jon", "仙": "jen",
    "陽": "jang", "清": "jeng", "蒸": "ing", "侵": "im", "鹽": "jem", "嚴": "jaem", "凡": "jom",
}  # fmt: skip


@lru_cache(maxsize=None)
def _baxter(description: str) -> str:
    p = parse_position(description)
    rime = _BAXTER_RIMES[p.韻]
    if p.屬於("東歌麻庚韻 三四等"):
        rime = "j" + rime
    if p.屬於("章組 或 日以母"):
        rime = rime.removeprefix("j")
    if p.屬於("A類 非 麻幽陽韻"):
        rime = "ji" + rime[1:] if rime.startswith("j") else "j" + rime
    if p.屬於("(合口 或 灰魂韻) 非 虞文凡韻"):
        rime = "jw" + rime[1:] if rime.startswith("j") else "w" + rime
    if p.聲 == "入":
        for nasal, stop in (("ng", "k"), ("m", "p"), ("n", "t")):
            if rime.endswith(nasal):
                rime = rime.removesuffix(nasal) + stop
                break
    return _BAXTER_INITIALS[p.母] + rime + {"上": "X", "去": "H"}.get(p.聲, "")


def baxter(position: Position) -> str:
    """Baxter's (2014-style) Middle Chinese transcription, e.g. ``tuwng``."""
    return _baxter(position.描述)


# ---------------------------------------------------------------------------
# Notation clean-up
# ---------------------------------------------------------------------------

# Rewrites are notational only: same intended sound, symbol the shared tokenizer
# keeps attached to its base (or that standard IPA actually has).
_NOTATION = [
    ("t̙s̙", "ts̙"), ("d̙z̙", "dz̙"),   # one RTR mark per affricate
    ("tʂ", "ʈʂ"), ("dʐ", "ɖʐ"),       # retroflex affricates
    ("ʱ", "\u0324"),                  # breathy release -> breathy-voice diacritic
    ("ȶ", "c\u031f"), ("ȡ", "ɟ\u031f"), ("ȵ", "ɲ\u031f"),  # alveolo-palatals
    ("ĭ", "i\u032f"),                 # Wang Li's short i medial = non-syllabic i
    ("ᴇ", "e\u031e"),                 # small-cap E = mid front vowel
    ("ᵚ", "ɯ\u032f"), ("ᶤ", "ɨ\u032f"), ("ʷ", "w"),  # superscript glides
]  # fmt: skip


def to_standard_ipa(notation: str) -> str:
    text = unicodedata.normalize("NFD", notation)
    for old, new in _NOTATION:
        text = text.replace(unicodedata.normalize("NFD", old), new)
    return text


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Reconstruction:
    name: str
    description: str
    derive: Callable[[Position], str]


SYSTEMS: dict[str, Reconstruction] = {
    r.name: r
    for r in (
        Reconstruction(
            "unt",
            "unt / Wang & Gong 2026, Division III written with medials (ɰ, ɹ, j)",
            lambda p: _unt(p, rtr=False),
        ),
        Reconstruction(
            "unt_rtr",
            "unt / Wang & Gong 2026, author's default notation: RTR onsets and uvulars",
            lambda p: _unt(p, rtr=True),
        ),
        Reconstruction("karlgren", "Karlgren, later works", _karlgren),
        Reconstruction("wangli", "Wang Li, 漢語史稿", _wangli),
        Reconstruction("panwuyun", "Pan Wuyun, 漢語古音手冊 (2023)", _panwuyun),
    )
}

# Default reconstruction. `unt` keeps every contrast of the scheme while using the
# plainest phone inventory of the systems here. Change it in this one place.
DEFAULT_SYSTEM = "unt"


def parse_position(description: str) -> Position:
    """Parse a 描述 such as ``端一東平``, allowing attested marginal positions."""
    return Position.from描述(description, 邊緣地位種類=("@UNCHECKED@",))


@lru_cache(maxsize=None)
def derive(description: str, system: str = DEFAULT_SYSTEM) -> tuple[str, str]:
    """Return ``(ipa, upstream_notation)`` for a phonological position."""
    try:
        reconstruction = SYSTEMS[system]
    except KeyError:
        raise ValueError(f"unknown system {system!r}; available: {', '.join(SYSTEMS)}") from None
    notation = reconstruction.derive(parse_position(description))
    return to_standard_ipa(notation), notation
