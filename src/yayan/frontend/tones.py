"""Tone category -> pitch contour. EDIT HERE to change how tones are realised.

Only the categories 平上去入 are attested. The contours below are modern scholars'
conjectures, so they live in this table and nowhere else; `Reading.tone` never
contains pitch. Contours use Chao letters (˥ high ... ˩ low).
"""

from __future__ import annotations

CATEGORIES = "平上去入"

# convention -> register -> contour for 平, 上, 去, 入
# "low" applies to syllables with a voiced obstruent initial (全濁), "high" to the rest.
CONTOURS: dict[str, dict[str, tuple[str, str, str, str]]] = {
    # As coded in unt.js (nk2028/tshet-uinh-examples), option 五度符號.
    "unt": {
        "high": ("˦", "˦˥", "˦˩", "˦"),
        "low": ("˨", "˨˥", "˨˩", "˨"),
    },
    # Pan & Zhang 2013, as coded in panwuyun.js: no register split.
    "pan2013": {
        "high": ("˧", "˧˥", "˥˩", "˧"),
        "low": ("˧", "˧˥", "˥˩", "˧"),
    },
}

DEFAULT_CONVENTION = "unt"


def contour(tone: str, voicing: str, convention: str = DEFAULT_CONVENTION) -> str:
    """Chao-letter contour for a category (平上去入) and voicing class (全清 ... 次濁)."""
    try:
        table = CONTOURS[convention]
    except KeyError:
        raise ValueError(
            f"unknown tone convention {convention!r}; available: {', '.join(CONTOURS)}"
        ) from None
    return table["low" if voicing == "全濁" else "high"][CATEGORIES.index(tone)]
