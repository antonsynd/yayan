#!/usr/bin/env python
"""Feed Middle-Chinese-like IPA to stock Kokoro and write WAVs plus a manifest.

    python scripts/probe_kokoro.py [--input items.txt] [--voice zf_xiaobei]

With --carrier each item is synthesized inside a carrier phrase; the manifest
then has the whole phrase as ``ipa``, the item as ``target_ipa`` and its
character range within ``ipa`` as ``target_span``, which eval_per.py scores
separately.

Weights are cached under $HF_HOME (default: <repo>/.hf-cache).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from _common import ROOT  # sets the HF_HOME default; keep before HF imports

from yayan.kokoro.synth import DEFAULT_VOICE

# Illustrative syllables only, chosen to stress likely weak spots.
DEFAULT_ITEMS = (
    "tuŋ tʰuŋ duŋ tək̚ pat̚ kap̚ ɲit̚ ŋa ʔɑk̚ bjaŋ dʑiɛm ɣuɑ ʈjuŋ ɖjɛn zi ɕiɛn "
    "tsʰɑŋ dzɑŋ liɪp̚ mjuɛn kʰɨo ŋɨɐn xɑu ɦɑu "
    # plain Mandarin-like controls
    "ma ni xau"
).split()

# 我说 ___ 好, in Kokoro's Mandarin conventions. The target sits between a vowel
# and a fricative, so no carrier stop or affricate can absorb a coda stop.
DEFAULT_CARRIER = "wo↓ ʂwo→ {} xau↓"


def in_carrier(item: str, carrier: str) -> tuple[str, list[int]]:
    """Place ``item`` in ``carrier``; return the phrase and the item's char span."""
    if carrier.count("{}") != 1:
        raise ValueError(f"carrier needs exactly one {{}}: {carrier!r}")
    prefix, suffix = carrier.split("{}")
    return prefix + item + suffix, [len(prefix), len(prefix) + len(item)]


def read_items(path: Path) -> list[str]:
    """One IPA item per line; blank lines and lines starting with # are skipped."""
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, help="text file, one IPA item per line")
    parser.add_argument("--voice", default=DEFAULT_VOICE)
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "probe")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument(
        "--carrier",
        default=DEFAULT_CARRIER,
        help="phrase each item is said inside; {} marks the item (default: %(default)r)",
    )
    parser.add_argument(
        "--isolated",
        action="store_true",
        help="say each item alone (stock Kokoro degrades badly on isolated syllables)",
    )
    args = parser.parse_args()
    if args.isolated:
        args.carrier = None

    import numpy as np
    import soundfile as sf

    from yayan.kokoro import SAMPLE_RATE, KokoroSynthesizer, map_ipa

    items = read_items(args.input) if args.input else DEFAULT_ITEMS
    args.output.mkdir(parents=True, exist_ok=True)

    synth = KokoroSynthesizer(device=args.device)
    manifest = []
    synth_seconds = 0.0
    for index, item in enumerate(items):
        ipa, span = (item, None) if args.carrier is None else in_carrier(item, args.carrier)
        mapped = map_ipa(ipa, synth.vocab)
        entry = {
            "ipa": ipa,
            "wav": None,
            "kokoro_phonemes": mapped.kokoro_phonemes,
            "unsupported": mapped.unsupported_items,
            "voice": args.voice,
        }
        if span is not None:
            entry.update(target_ipa=item, target_span=span, carrier=args.carrier)
        # Never synthesize a bare carrier for an item Kokoro cannot say at all.
        if map_ipa(item, synth.vocab).kokoro_phonemes.strip():
            start = time.perf_counter()
            audio = synth.synthesize(mapped.kokoro_phonemes, args.voice, args.speed)
            synth_seconds += time.perf_counter() - start
            entry["wav"] = f"{index:03d}_{args.voice}.wav"
            sf.write(args.output / entry["wav"], audio, SAMPLE_RATE)
            entry["duration_s"] = round(len(audio) / SAMPLE_RATE, 3)
            entry["peak"] = round(float(np.abs(audio).max()), 4)
            entry["rms"] = round(float(np.sqrt(np.mean(audio**2))), 4)
        manifest.append(entry)
        print(
            f"{ipa}\t{mapped.kokoro_phonemes}\tunsupported={entry['unsupported']}\t"
            f"{entry.get('duration_s')}s peak={entry.get('peak')} rms={entry.get('rms')}"
        )

    path = args.output / "manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", "utf-8")
    audio_seconds = sum(e.get("duration_s", 0) for e in manifest)
    print(
        f"{len(manifest)} items, {audio_seconds:.1f}s audio in {synth_seconds:.1f}s "
        f"on {args.device}; manifest: {path}"
    )


if __name__ == "__main__":
    main()
