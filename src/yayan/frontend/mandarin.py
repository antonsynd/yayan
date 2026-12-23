"""Regular Mandarin reflex of a Middle Chinese phonological position.

Port of putonghua.js from nk2028/tshet-uinh-examples (MIT, Copyright (c) 2020-2026
nk2028; same commit as `reconstructions`). Used only to pick between candidate
readings of a polyphonic character, never to produce output.

Returns numbered pinyin without the tone digit for voiceless-initial 入聲, whose
Mandarin tone is not predictable (``"zhu"``, versus ``"dong1"``).
"""

from __future__ import annotations

from functools import lru_cache

from .reconstructions import parse_position


def _first(p, rules):
    """First matching (condition, result) in a nested decision list; True = else."""
    for condition, result in rules:
        if condition is True or p.屬於(condition):
            return _first(p, result) if isinstance(result, list) else result
    raise ValueError(f"no rule covers {p.描述}")


_INITIALS = [
    ("幫滂並母 C類", "f"), ("幫母", "b"), ("滂母", "p"),
    ("並母", [("平聲", "p"), (True, "b")]),
    ("明母", [("C類", "w"), (True, "m")]),
    ("端母", "d"), ("透母", "t"), ("定母", [("平聲", "t"), (True, "d")]),
    ("泥孃母", "n"), ("來母", "l"),
    ("精母", "z"), ("清母", "c"), ("從母", [("平聲", "c"), (True, "z")]), ("心邪母", "s"),
    ("知莊章母", "zh"), ("徹初昌母", "ch"), ("澄崇母", [("平聲", "ch"), (True, "zh")]),
    ("常母", [("平聲 陽聲韻", "ch"), (True, "sh")]), ("生書俟船母", "sh"), ("日母", "r"),
    ("見母", "g"), ("溪母", "k"), ("羣母", [("平聲", "k"), (True, "g")]), ("曉匣母", "h"),
    ("以母 蟹攝 三四等 合口", "r"), ("疑影云以母", ""),
]  # fmt: skip

_OPEN_FINALS = [
    ("通攝", [("三四等 牙喉音", "iong"), (True, "ueng")]),
    ("止攝", [("合口", [("莊組", "uai"), (True, "uei")]), (True, "er")]),
    ("遇攝", [("三四等", "ü"), (True, "u")]),
    ("蟹攝", [
        ("廢韻 平上聲 章組", [("合口", "uai"), (True, "ai")]),
        ("三四等", [("合口 莊組", "uai"), ("合口", "uei"), (True, "i")]),
        ("二等 開口 溪影母", "ai"),
        ("佳韻 合口 牙喉音", "ua"),
        ("佳韻 開口 疑母", "ia"),
        ("二等", [("開口 牙喉音", "ie"), ("合口", "uai"), (True, "ai")]),
        ("一等", [("開口", "ai"), (True, "uei")]),
    ]),
    ("臻深攝", [
        ("三四等", [("合口", "ün"), (True, "in")]),
        ("合口 或 舌齒音", "uen"), (True, "en"),
    ]),
    ("山咸攝", [
        ("三四等", [("合口", "üan"), (True, "ian")]),
        ("二等 牙喉音 開口", "ian"),
        ("合口", "uan"), (True, "an"),
    ]),
    ("效攝", [("三四等 或 二等 牙喉音", "iao"), (True, "ao")]),
    ("果假攝", [
        ("三四等", [("合口", "üe"), (True, "ie")]),
        ("二等", [("合口", "ua"), ("牙喉音", "ia"), (True, "a")]),
        ("一等", [("開口 牙喉音", "e"), (True, "uo")]),
    ]),
    ("宕江攝", [
        ("合口 或 莊組 或 二等 知組", "uang"),
        ("三四等 或 二等 牙喉音", "iang"), (True, "ang"),
    ]),
    ("梗曾攝", [
        ("三四等", [("合口", "iong"), (True, "ing")]),
        ("合口", "ueng"), (True, "eng"),
    ]),
    ("流攝", [
        ("幽韻 幫滂並母", "iao"), ("尤韻 脣音 非 (幫母 上聲)", "u"),
        ("三四等", "iou"), (True, "ou"),
    ]),
]  # fmt: skip

_CHECKED_FINALS = [
    ("通攝", [("三四等 牙喉音", "ü"), (True, "u")]),
    ("臻深攝", [
        ("莊組", [("合口", "uai"), (True, "e")]),
        ("三四等", [("合口 或 脣音 C類", "ü"), (True, "i")]),
        ("脣音", "o"), ("合口", "u"), (True, "e"),
    ]),
    ("山咸攝", [
        ("二等 或 莊組 或 脣音 C類", [("合口", "ua"), ("牙喉音", "ia"), (True, "a")]),
        ("三四等", [("合口", "üe"), (True, "ie")]),
        ("開口", [("牙喉音", "e"), (True, "a")]), (True, "uo"),
    ]),
    ("宕江攝", [("三四等 或 二等 牙喉音", "üe"), ("一等 開口 牙喉音", "e"), (True, "uo")]),
    ("梗曾攝", [
        ("三四等 非 莊組", [("合口", "ü"), (True, "i")]),
        ("開口", "e"), (True, "uo"),
    ]),
]  # fmt: skip

_TONES = [
    ("清音", [("平聲", "1"), ("上聲", "3"), ("去聲", "4"), (True, "")]),
    ("平聲", "2"), ("上聲", [("全濁", "4"), (True, "3")]), ("去聲", "4"),
    ("全濁", "2"), (True, "4"),
]  # fmt: skip


@lru_cache(maxsize=None)
def regular_reflex(description: str) -> str:
    """Predicted pinyin (``ü`` kept after n/l only) for a 描述 like ``端一東平``."""
    p = parse_position(description)
    if p.屬於("明母 尤東韻"):
        p = parse_position(f"明一{'侯' if p.韻 == '尤' else p.韻}{p.聲}")
    if p.屬於("云母 通攝 舒聲"):
        p = p.調整("匣母", ("@UNCHECKED@",))

    initial = _first(p, _INITIALS)
    final = _first(p, _CHECKED_FINALS if p.聲 == "入" else _OPEN_FINALS)
    tone = _first(p, _TONES)

    # palatalization
    if final == "er" or final[0] in "iü":
        initial = {"g": "j", "k": "q", "h": "x"}.get(initial, initial)
        if final != "er":
            initial = {"z": "j", "c": "q", "s": "x"}.get(initial, initial)
    if final == "er":
        if initial == "r":
            initial = ""
        else:
            final = "i"

    if initial in ("n", "l") and final in ("ua", "uai", "uang", "uei"):
        final = final[1:]
    if final[0] == "ü" and initial in ("n", "l") and final not in ("ü", "üe"):
        final = "u" + ("e" if final[1] == "n" else "") + final[1:]
    if initial in ("zh", "ch", "sh", "r", "f", "w"):
        if final == "i":
            if initial in "fw":
                final = "ei"
        elif final[0] in "iü":
            final = (
                ("u" if final[0] == "ü" else "")
                + ("e" if final[1:2] == "n" else "")
                + final[1:]
            )
            if final == "ue":
                final = "uo"
            elif final == "e" and initial in "fw":
                final = "o"
    if initial in ("b", "p", "m", "f", "w") and final[0] == "u" and final[1:]:
        final = final[1:]

    # spelling
    if not initial:
        if final[0] in "iü":
            initial = "y"
        if final[0] == "u":
            initial = "w"
        if initial and final[0] != "ü" and final[1:2] not in ("", "n"):
            final = final[1:]
    final = {"iou": "iu", "uei": "ui", "uen": "un", "ueng": "ong"}.get(final, final)
    if final[0] == "ü" and initial not in ("n", "l"):
        final = "u" + final[1:]
    return initial + final + tone
