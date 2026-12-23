#!/usr/bin/env python
"""Real Mandarin syllables as a control for the phone recognizer.

    python scripts/calibrate_recognizer.py            # download, write manifests
    python scripts/eval_per.py output/calibration/wang_isolated/manifest.json

The audio is hugolpz/audio-cmn (CC BY-SA 4.0: syllables spoken by Chen Wang,
words by Yue Tan).  It is for local evaluation only and stays under output/.

The same syllables make three conditions:

* ``wang_isolated``  one syllable, speaker Chen Wang
* ``tan_isolated``   one syllable (a single character), speaker Yue Tan
* ``tan_words``      the same character inside a word, speaker Yue Tan, with
  ``target_span`` marking the syllable

Reference IPA is toneless and follows Kokoro's Mandarin conventions (misaki):
b d g are voiceless unaspirated [p t k], p t k are aspirated, h is [x], r is
[ɻ], the apical vowels of zi/ci/si and zhi/chi/shi/ri are both [ɨ], -ong is
[ʊŋ], -ian is [jɛn], bo/po/mo/fo have [wo], and ü is [y].
"""

from __future__ import annotations

import argparse
import json
import random
import re
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

from _common import ROOT

REPO = "hugolpz/audio-cmn"
COMMIT = "3b48e380c5eb5d23c1d3d815d52c182a812c81c8"

INITIALS = {
    "zh": "ʈʂ", "ch": "ʈʂʰ", "sh": "ʂ",
    "b": "p", "p": "pʰ", "m": "m", "f": "f",
    "d": "t", "t": "tʰ", "n": "n", "l": "l",
    "g": "k", "k": "kʰ", "h": "x",
    "j": "tɕ", "q": "tɕʰ", "x": "ɕ",
    "r": "ɻ", "z": "ts", "c": "tsʰ", "s": "s",
}  # fmt: skip

# Keys are finals in full spelling: iou, uei, uen, and v for ü.
FINALS = {
    "a": "a", "o": "wo", "e": "ɤ", "ai": "ai", "ei": "ei", "ao": "au", "ou": "ou",
    "an": "an", "en": "ən", "ang": "aŋ", "eng": "əŋ", "ong": "ʊŋ",
    "i": "i", "ia": "ja", "ie": "je", "iao": "jau", "iou": "jou", "ian": "jɛn",
    "in": "in", "iang": "jaŋ", "ing": "iŋ", "iong": "jʊŋ",
    "u": "u", "ua": "wa", "uo": "wo", "uai": "wai", "uei": "wei", "uan": "wan",
    "uen": "wən", "uang": "waŋ", "ueng": "wəŋ",
    "v": "y", "ve": "ɥe", "van": "ɥɛn", "vn": "yn",
}  # fmt: skip

# Syllables written with y or w have no initial consonant.
ZERO_INITIAL = {
    "yi": "i", "ya": "ia", "ye": "ie", "yao": "iao", "you": "iou", "yan": "ian",
    "yin": "in", "yang": "iang", "ying": "ing", "yong": "iong",
    "yu": "v", "yue": "ve", "yuan": "van", "yun": "vn",
    "wu": "u", "wa": "ua", "wo": "uo", "wai": "uai", "wei": "uei", "wan": "uan",
    "wen": "uen", "wang": "uang", "weng": "ueng",
}  # fmt: skip

SHORT_FINALS = {"iu": "iou", "ui": "uei", "un": "uen"}


def split_pinyin(syllable: str) -> tuple[str, str]:
    """(initial, full final) of a toneless syllable; ü is written v.

    Raises:
        ValueError: for er, syllabic nasals and anything else not in the table.
    """
    if syllable in ZERO_INITIAL:
        return "", ZERO_INITIAL[syllable]
    initial = next((i for i in INITIALS if syllable.startswith(i)), "")
    final = syllable[len(initial) :]
    if initial in ("j", "q", "x") and final.startswith("u"):
        final = "v" + final[1:]
    final = SHORT_FINALS.get(final, final) if initial else final
    if final not in FINALS:
        raise ValueError(f"not in the pinyin table: {syllable!r}")
    return initial, final


def pinyin_to_ipa(syllable: str) -> str:
    initial, final = split_pinyin(syllable)
    if final == "i" and initial in ("z", "c", "s", "zh", "ch", "sh", "r"):
        return INITIALS[initial] + "ɨ"
    return INITIALS.get(initial, "") + FINALS[final]


def coda_class(final: str) -> str:
    ipa = FINALS[final]
    return "n" if ipa.endswith("n") else "ŋ" if ipa.endswith("ŋ") else "vocalic"


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def word_readings(word: str) -> list[str]:
    from pypinyin import Style, lazy_pinyin

    return lazy_pinyin(word, style=Style.TONE3, neutral_tone_with_five=True)


def select(names: set[str], syllables: set[str], per_cell: int, seed: int) -> list[dict]:
    """Syllables with all three recordings, balanced over coda class and tone.

    ``names`` are the recorded words, ``syllables`` the recorded syllables.
    Only characters with a single reading are used, so the reference does not
    depend on guessing which reading the speaker chose.
    """
    from pypinyin import Style, pinyin

    words_by_char: dict[str, list[str]] = {}
    for word in sorted(names):
        if len(word) in (2, 3) and all("\u4e00" <= c <= "\u9fff" for c in word):
            for char in set(word):
                words_by_char.setdefault(char, []).append(word)

    cells: dict[tuple[str, str], list[dict]] = {}
    for char in sorted(n for n in names if len(n) == 1 and n in words_by_char):
        readings = pinyin(char, style=Style.TONE3, heteronym=True)[0]
        if len(readings) != 1 or not (match := re.fullmatch(r"([a-z]+)([1-4])", readings[0])):
            continue
        toned, (base, tone) = readings[0], match.groups()
        if toned not in syllables:
            continue
        try:
            initial, final = split_pinyin(base)
        except ValueError:
            continue
        contexts = [
            w for w in words_by_char[char]
            if w.count(char) == 1 and word_readings(w)[w.index(char)] == toned
            and all(_convertible(r) for r in word_readings(w))
        ]  # fmt: skip
        if contexts:
            cells.setdefault((coda_class(final), tone), []).append(
                {"char": char, "pinyin": toned, "initial": initial, "words": contexts}
            )

    rng = random.Random(seed)
    onsets: Counter = Counter()
    used: set[str] = set()
    chosen = []
    for _ in range(per_cell):
        for key in sorted(cells):
            pool = [c for c in cells[key] if c["pinyin"] not in used]
            if not pool:
                continue
            rarest = min(onsets[c["initial"]] for c in pool)
            item = rng.choice([c for c in pool if onsets[c["initial"]] == rarest])
            item["word"] = rng.choice(item.pop("words"))
            item["coda"], item["tone"] = key
            onsets[item["initial"]] += 1
            used.add(item["pinyin"])
            chosen.append(item)
    return chosen


def _convertible(reading: str) -> bool:
    try:
        split_pinyin(reading.rstrip("12345"))
    except ValueError:
        return False
    return True


def entries(item: dict) -> dict[str, dict]:
    """The three manifest entries (without ``wav``) for one selected syllable."""
    ipa = pinyin_to_ipa(item["pinyin"].rstrip("1234"))
    meta = {key: item[key] for key in ("char", "pinyin", "coda", "tone")}
    word = item["word"]
    parts = [pinyin_to_ipa(r.rstrip("12345")) for r in word_readings(word)]
    position = word.index(item["char"])
    start = sum(len(p) + 1 for p in parts[:position])
    return {
        "wang_isolated": {"ipa": ipa, **meta},
        "tan_isolated": {"ipa": ipa, **meta},
        "tan_words": {
            "ipa": " ".join(parts),
            "target_ipa": ipa,
            "target_span": [start, start + len(ipa)],
            "word": word,
            **meta,
        },
    }


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "calibration")
    parser.add_argument("--per-cell", type=int, default=8, help="syllables per coda class x tone")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    tree_path = args.output / "src" / "tree.json"
    tree_path.parent.mkdir(parents=True, exist_ok=True)
    if not tree_path.is_file():
        tree_path.write_bytes(fetch(f"https://api.github.com/repos/{REPO}/git/trees/{COMMIT}?recursive=1"))
    paths = [x["path"] for x in json.loads(tree_path.read_text(encoding="utf-8"))["tree"]]

    def recorded(folder: str) -> set[str]:
        prefix = f"64k/{folder}/cmn-"
        return {p[len(prefix) : -4] for p in paths if p.startswith(prefix) and p.endswith(".mp3")}

    chosen = select(recorded("hsk"), recorded("syllabs"), args.per_cell, args.seed)
    manifests: dict[str, list[dict]] = {}
    for index, item in enumerate(chosen):
        sources = {
            "wang_isolated": f"64k/syllabs/cmn-{item['pinyin']}.mp3",
            "tan_isolated": f"64k/hsk/cmn-{item['char']}.mp3",
            "tan_words": f"64k/hsk/cmn-{item['word']}.mp3",
        }
        for condition, entry in entries(item).items():
            directory = args.output / condition
            directory.mkdir(parents=True, exist_ok=True)
            entry["wav"] = f"{index:03d}.mp3"  # an mp3, despite the key's name
            entry["source"] = sources[condition]
            url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/" + urllib.parse.quote(entry["source"])
            (directory / entry["wav"]).write_bytes(fetch(url))
            manifests.setdefault(condition, []).append(entry)

    for condition, manifest in manifests.items():
        path = args.output / condition / "manifest.json"
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", "utf-8")
        print(f"{len(manifest)} items: {path}")
    print("onsets: " + ", ".join(f"{o or 'none'} {n}" for o, n in Counter(c["initial"] for c in chosen).most_common()))
    print("coda x tone: " + ", ".join(f"{c}{t} {n}" for (c, t), n in sorted(Counter((c["coda"], c["tone"]) for c in chosen).items())))


if __name__ == "__main__":
    main()
