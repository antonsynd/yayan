#!/usr/bin/env python
"""Convert Chinese text to Middle Chinese IPA.

Examples:
    python scripts/hanzi_to_ipa.py 白日依山盡，黃河入海流。
    python scripts/hanzi_to_ipa.py --system panwuyun --tones 長安
    python scripts/hanzi_to_ipa.py --all --override 行=匣開一唐平 五言行
    echo 床前明月光 | python scripts/hanzi_to_ipa.py --plain
"""

from __future__ import annotations

import argparse
import sys

from yayan.frontend import (
    CONTOURS,
    DEFAULT_CONVENTION,
    DEFAULT_SYSTEM,
    SYSTEMS,
    contour,
    ipa_string,
    to_ipa,
)


def parse_override(value: str) -> tuple[int | str, str]:
    key, separator, reading = value.partition("=")
    if not (separator and key and reading):
        raise argparse.ArgumentTypeError("expected CHAR=READING or INDEX=READING")
    return (int(key) if key.isascii() and key.isdigit() else key), reading


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("text", nargs="*", help="text to convert (default: stdin)")
    parser.add_argument("--system", choices=SYSTEMS, default=DEFAULT_SYSTEM)
    parser.add_argument("--simplified", action="store_true", help="input is simplified")
    parser.add_argument("--plain", action="store_true", help="print only the IPA string")
    parser.add_argument("--all", action="store_true", help="list every candidate reading")
    parser.add_argument("--tones", action="store_true", help="add conjectural pitch contours")
    parser.add_argument("--contours", choices=CONTOURS, default=DEFAULT_CONVENTION)
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        type=parse_override,
        metavar="CHAR|INDEX=READING",
        help="force a reading, given as 描述 or Baxter transcription (repeatable)",
    )
    args = parser.parse_args()

    text = " ".join(args.text) if args.text else sys.stdin.read().rstrip("\n")
    try:
        syllables = to_ipa(
            text, args.system, overrides=dict(args.override), simplified=args.simplified
        )
    except ValueError as error:
        parser.error(str(error))

    missing = [s.char for s in syllables if s.kind == "unknown"]
    if missing:
        print(f"warning: no reading for {' '.join(missing)}", file=sys.stderr)

    if not args.plain:
        for s in syllables:
            for i, r in enumerate(s.candidates):
                if i != s.chosen and not args.all:
                    continue
                mark = contour(r.tone, r.voicing, args.contours) if args.tones else ""
                columns = [
                    s.char if i == s.chosen else "",
                    r.ipa + mark,
                    r.tone,
                    r.position,
                    r.baxter,
                    f"{s.reason} ({len(s.candidates)})" if i == s.chosen else "",
                ]
                print("\t".join(columns))
    print(
        ipa_string(syllables, tones=args.tones, convention=args.contours, skip_unknown=True)
    )
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
