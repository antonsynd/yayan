#!/usr/bin/env python
"""Synthesize the controlled tone experiments that scripts/eval_tone.py scores.

    python scripts/tone_experiment.py mandarin|grid [-o output/tone/<name>]

mandarin  Kokoro's own Mandarin, written by its own G2P tables: the check that
          the measurement works. Tone 3 and neutral tone are left unscored.
grid      syllables x the three arrows x isolated or inside a level-tone carrier.

Also saves the F0 curve the model asked its vocoder for, next to each WAV.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from _common import ROOT  # sets the HF_HOME default; keep before HF imports
from speak import add_times

from yayan.eval.tone import ARROW_SHAPES, rime_offset
from yayan.kokoro.synth import DEFAULT_VOICE

GRID = {
    "plain": "ma ni xau la fan".split(),
    "voiced": "ba da ɡa za ɣa".split(),
    "stop": "pat tək kap mit lak".split(),
    "voiced+stop": "bak dit ɡap".split(),
}
# Mandarin 他说 _ 他听, every tone level and every neighbouring onset voiceless.
CARRIER = (("tʰa→", "ʂwo→"), ("tʰa→", "tʰi→ŋ"))

MANDARIN_SYLLABLES = [s + t for s in "ma ni hao ba da fan tang shi mian guo".split() for t in "124"]
# The scoring window and threshold were chosen on the first list and checked on the second.
CALIBRATION_SENTENCES = (
    "今天天气非常不错。 他昨天去学校看书。 明天上课别忘带书。 中国人民热爱和平。 妈妈在厨房做晚饭。 "
    "爸爸每天坐车上班。 图书馆在学校旁边。 这条路一直通到城南。 春天花园里开满鲜花。 他从来不吃白糖。 "
    "这个问题非常困难。 飞机明天从北京出发。 医生建议他多休息。 学生们在操场踢足球。 我们全家一起去旅行。 "
    "夏天的夜晚十分凉快。 他突然站起来说话。 这本书的作者是谁。 新房子离地铁站不远。 老师正在黑板上写字。"
).split()
HELD_OUT_SENTENCES = (
    "昨天晚上下大雪。 他的爷爷今年八十岁。 商店门前停着自行车。 秋天树叶慢慢变黄。 火车从南方开来。 "
    "弟弟喜欢听音乐。 这幅画特别漂亮。 冬天湖面结冰。 邮局就在银行对面。 他每天早晨跑步锻炼。 "
    "电影七点半开始放映。 国家图书馆藏书丰富。 蓝天白云十分美丽。 他工作认真负责。 山上空气特别新鲜。 "
    "同学们围着桌子谈话。 牛奶放在冰箱里。 月亮从东边升起来。 门外传来敲门声。 科学技术发展迅速。"
).split()


def with_arrow(syllable: str, arrow: str) -> str:
    from yayan.kokoro.middle_chinese import _insert_after_nucleus

    return _insert_after_nucleus(syllable, arrow)


def grid_items():
    """Yield (group, target-only, [(text, target or None), ...])."""
    for kind, syllables in GRID.items():
        for syllable in syllables:
            for arrow, shape in ARROW_SHAPES.items():
                target = (with_arrow(syllable, arrow), {"ipa": syllable, "tone_shape": shape})
                yield [with_group(target, f"{kind}, isolated")]
                yield [with_group(target, f"{kind}, isolated + period"), (".", None)]
                for gap, name in ((" ", "spaced"), ("", "unspaced")):
                    before = [(s, None) for s in CARRIER[0]]
                    after = [(s, None) for s in CARRIER[1]]
                    pieces = before + [with_group(target, f"{kind}, {name}")] + after
                    yield [p for piece in pieces for p in (piece, (gap, None))][:-1]


def with_group(target, group):
    return target[0], {**target[1], "group": group}


def mandarin_items():
    import jieba
    from misaki.zh import ZHG2P
    from pypinyin import Style, lazy_pinyin

    def syllable(pinyin, group):
        text = ZHG2P.py2ipa(pinyin).replace("\u032f", "")
        arrow = next((c for c in text if c in ARROW_SHAPES), None)
        shape = ARROW_SHAPES.get(arrow)
        segments = "".join(c for c in text if c not in "→↗↘↓")
        return text, {"ipa": segments, "char": pinyin, "tone_shape": shape, "group": group}

    for pinyin in MANDARIN_SYLLABLES:
        yield [syllable(pinyin, "isolated")]
        yield [syllable(pinyin, "isolated + period"), (".", None)]
    for name, sentences in (("calibration", CALIBRATION_SENTENCES), ("held out", HELD_OUT_SENTENCES)):
        for sentence in sentences:
            words = [
                lazy_pinyin(word, style=Style.TONE3, neutral_tone_with_five=True)
                for word in jieba.lcut(sentence.rstrip("。"))
            ]
            # Kokoro's G2P puts spaces between words; the others are for comparison.
            for spacing in ("words", "none", "syllables"):
                group = f"{name}, spaces: {spacing}"
                pieces = []
                for word in words:
                    for position, pinyin in enumerate(word):
                        gap = spacing == "syllables" or (spacing == "words" and position == 0)
                        if pieces and gap:
                            pieces.append((" ", None))
                        pieces.append(syllable(pinyin, group))
                yield [*pieces, (".", None)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", choices=["mandarin", "grid"])
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--voice", default=DEFAULT_VOICE)
    args = parser.parse_args()
    output = args.output or ROOT / "output" / "tone" / args.experiment
    output.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import soundfile as sf
    import torch

    from yayan.kokoro import SAMPLE_RATE, KokoroSynthesizer

    synth = KokoroSynthesizer()
    requested = {}
    synth.model.decoder.register_forward_pre_hook(lambda _, inputs: requested.update(f0=inputs[1]))

    manifest = []
    items = grid_items() if args.experiment == "grid" else mandarin_items()
    for index, pieces in enumerate(items):
        phonemes, records = "", []
        for text, record in pieces:
            if record is not None:
                start = len(phonemes)
                record = {
                    **record,
                    "kokoro": text,
                    "symbols": [start, start + len(text)],
                    "rime_symbol": start + rime_offset(text),
                }
                records.append(record)
            phonemes += text
        torch.manual_seed(0)  # the vocoder adds noise
        audio, spans = synth.synthesize_with_spans(phonemes, args.voice)
        add_times(records, spans)
        name = f"{index:03d}"
        sf.write(output / f"{name}.wav", audio, SAMPLE_RATE)
        np.save(output / f"{name}_f0.npy", requested["f0"].squeeze().cpu().numpy())
        manifest.append(
            {
                "ipa": "".join(c for c in phonemes if c not in "→↗↘↓"),
                "wav": f"{name}.wav",
                "f0_npy": f"{name}_f0.npy",
                "kokoro_phonemes": phonemes,
                "voice": args.voice,
                "syllables": records,
            }
        )
    path = output / "manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(f"{len(manifest)} items; manifest: {path}")


if __name__ == "__main__":
    main()
