#!/usr/bin/env python
"""Chinese text -> Middle Chinese IPA -> stock Kokoro audio.

    python scripts/speak.py 白日依山盡，黃河入海流。 [-o output/speak] [--voice zf_xiaobei]

Writes one WAV per sentence plus manifest.json, which scripts/eval_per.py reads.
This is the un-fine-tuned baseline: see yayan/kokoro/middle_chinese.py for what
is lost on the way into stock Kokoro.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from _common import ROOT  # sets the HF_HOME default; keep before HF imports

from yayan.eval.tone import ARROW_SHAPES, rime_offset
from yayan.frontend import DEFAULT_SYSTEM, MAJOR, SYSTEMS, to_ipa
from yayan.kokoro.synth import DEFAULT_VOICE


def sentences(syllables):
    """Split at major pauses."""
    current = []
    for syllable in syllables:
        current.append(syllable)
        if syllable.pause == MAJOR:
            yield current
            current = []
    if current:
        yield current


def syllable_records(converted) -> list[dict]:
    """What scripts/eval_tone.py needs to know about each syllable."""
    records = []
    for s in converted.syllables:
        kokoro = converted.phonemes[s.start : s.end]
        records.append(
            {
                "char": s.char,
                "ipa": s.ipa,
                "kokoro": kokoro,
                "symbols": [s.start, s.end],
                "rime_symbol": s.start + rime_offset(kokoro),
                "tone": s.tone,
                "contour": s.contour,
                "tone_shape": ARROW_SHAPES[s.arrow],
            }
        )
    return records


def add_times(records: list[dict], spans) -> None:
    """Turn symbol positions into seconds, given one span per symbol."""
    for record in records:
        start, end = record["symbols"]
        if end > start:
            record["start_s"] = spans[start][0]
            record["rime_start_s"] = spans[record["rime_symbol"]][0]
            record["end_s"] = spans[end - 1][1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("text", nargs="*", help="text to speak (default: stdin)")
    parser.add_argument("-o", "--output", type=Path, default=ROOT / "output" / "speak")
    parser.add_argument("--system", default=DEFAULT_SYSTEM, choices=sorted(SYSTEMS))
    parser.add_argument("--simplified", action="store_true", help="input is simplified")
    parser.add_argument("--voice", default=DEFAULT_VOICE)
    parser.add_argument("--no-tones", action="store_true")
    parser.add_argument("--spaced", action="store_true", help="space between syllables")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true", help="print phonemes, no audio")
    args = parser.parse_args()

    from yayan.kokoro import load_vocab
    from yayan.kokoro.middle_chinese import to_kokoro

    text = " ".join(args.text) if args.text else sys.stdin.read()
    syllables = to_ipa(text, args.system, simplified=args.simplified)
    unknown = sorted({s.char for s in syllables if s.kind == "unknown"})
    if unknown:
        sys.exit(f"no Middle Chinese reading for: {' '.join(unknown)}")

    synth = None
    if args.dry_run:
        vocab = load_vocab()
    else:
        import soundfile as sf

        from yayan.kokoro import SAMPLE_RATE, KokoroSynthesizer

        synth = KokoroSynthesizer(device=args.device)
        vocab = synth.vocab
        args.output.mkdir(parents=True, exist_ok=True)

    manifest = []
    for index, sentence in enumerate(sentences(syllables)):
        converted = to_kokoro(
            sentence,
            vocab,
            tones=not args.no_tones,
            syllable_separator=" " if args.spaced else "",
        )
        if not converted.phonemes:
            continue
        entry = {
            "text": "".join(s.char for s in sentence).strip(),
            "ipa": converted.ipa,
            "wav": None,
            "kokoro_phonemes": converted.phonemes,
            "substituted": converted.substituted,
            "unsupported": converted.unsupported,
            "voice": args.voice,
            "tones_written": not args.no_tones,
            "syllables": syllable_records(converted),
        }
        print(f"{entry['text']}\n  IPA     {converted.ipa}\n  Kokoro  {converted.phonemes}")
        if converted.substituted or converted.unsupported:
            print(f"  lossy   substituted={converted.substituted} dropped={converted.unsupported}")
        if synth is not None:
            try:
                audio, spans = synth.synthesize_with_spans(
                    converted.phonemes, args.voice, args.speed
                )
            except ValueError as error:  # e.g. sentence longer than the model's context
                entry["error"] = str(error)
                print(f"  FAILED  {error}", file=sys.stderr)
            else:
                entry["wav"] = f"{index:03d}.wav"
                sf.write(args.output / entry["wav"], audio, SAMPLE_RATE)
                entry["duration_s"] = round(len(audio) / SAMPLE_RATE, 3)
                add_times(entry["syllables"], spans)
        manifest.append(entry)

    if synth is not None:
        path = args.output / "manifest.json"
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", "utf-8")
        print(f"{len(manifest)} sentence(s); manifest: {path}")


if __name__ == "__main__":
    main()
