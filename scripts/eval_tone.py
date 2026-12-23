#!/usr/bin/env python
"""Agreement between intended tone shapes and the pitch movement in the audio.

    python scripts/eval_tone.py output/speak/manifest.json

The manifest is a JSON list of objects with ``wav`` (relative to the manifest)
and ``syllables``, a list of objects:

    ipa            intended IPA of the syllable, for the breakdown by type
    tone_shape     "level", "rising", "falling", or null to leave it unscored
    start_s,end_s  where the syllable is in the audio
    rime_start_s   optional: where its first vowel starts; scoring begins here
    group          optional: any label to break the results down by

An entry may also name ``f0_npy``, the F0 the synthesizer asked for (Hz, evenly
spaced over the whole audio). ``--f0 model`` scores that instead of the tracked
F0, which separates a tracking failure from a synthesis failure.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median

import _common  # noqa: F401  (sets the HF_HOME default)
import numpy as np

from yayan.eval.tone import (
    DEFAULT_RULE,
    SHAPES,
    UNDETERMINED,
    F0Track,
    agreement,
    measure_tone,
    syllable_type,
    syllable_window,
    track_f0,
)


def load_track(entry: dict, folder: Path, source: str, rule) -> F0Track:
    import soundfile as sf

    audio, rate = sf.read(folder / entry["wav"])
    if source == "audio":
        return track_f0(audio, rate, rule)
    hz = np.load(folder / entry["f0_npy"])
    times = (np.arange(len(hz)) + 0.5) * (len(audio) / rate) / len(hz)
    return F0Track(times, np.where(hz > 10, hz, 0))  # the vocoder treats <= 10 as unvoiced


def score_manifest(entries: list[dict], folder: Path, source: str, rule):
    rows, failures = [], []
    for index, entry in enumerate(entries):
        try:
            if not entry.get("wav"):
                raise ValueError("not synthesized")
            if "syllables" not in entry:
                raise ValueError("no `syllables` in this entry")
            track = load_track(entry, folder, source, rule)
            for position, syllable in enumerate(entry["syllables"]):
                if syllable.get("tone_shape") is None:
                    continue
                start = syllable.get("rime_start_s", syllable["start_s"])
                window = syllable_window(start, syllable["end_s"], rule)
                measured = measure_tone(track, *window, rule)
                rows.append(
                    {
                        "index": index,
                        "wav": entry["wav"],
                        "position": position,
                        "label": syllable.get("char") or syllable["ipa"],
                        "ipa": syllable["ipa"],
                        "group": syllable.get("group"),
                        "intended": syllable["tone_shape"],
                        **asdict(measured),
                        **syllable_type(syllable["ipa"]),
                    }
                )
        except Exception as error:  # one bad item must not lose the run
            failures.append({"index": index, "wav": entry.get("wav"), "error": repr(error)})
    return rows, failures


def summarize(rows: list[dict]) -> dict:
    summary = agreement((r["intended"], r["shape"]) for r in rows)
    summary["median_excursion_st"] = {
        shape: median(values) if values else None
        for shape in SHAPES
        for values in [[r["excursion_st"] for r in rows if r["intended"] == shape and r["excursion_st"] is not None]]
    }
    return summary


def breakdowns(rows: list[dict]) -> dict[str, dict]:
    parts: dict[str, list] = defaultdict(list)
    parts["all"] = rows
    for key, yes, no in (
        ("voiced_obstruent_onset", "voiced-obstruent onset", "other onset"),
        ("stop_coda", "stop coda", "no stop coda"),
    ):
        for value, label in ((True, yes), (False, no)):
            parts[label] = [r for r in rows if r[key] is value]
    for row in rows:
        if row["group"] is not None:
            parts[f"group: {row['group']}"].append(row)
    return {label: summarize(part) for label, part in parts.items() if part}


def print_report(report: dict, verbose: bool) -> None:
    if verbose:
        for r in report["syllables"]:
            moved = "" if r["excursion_st"] is None else f"{r['excursion_st']:+.1f} st"
            print(
                f"{r['wav']:<28} {r['label']:<8} {r['intended']:<8} {r['shape']:<13}"
                f"{moved:>9}  {r['voiced_s'] * 1000:4.0f} ms  {r['reason'] or ''}"
            )
        print()
    for failure in report["failures"]:
        print(f"FAILED {failure['wav']}: {failure['error']}")
    print(f"F0 source: {report['f0_source']}; level means under {report['rule']['min_excursion_st']} st")
    print(f"\n{'':<34}{'agree':>12}  {'undet.':>6}   median excursion (st): level rising falling")
    for label, s in report["summary"].items():
        rate = "-" if s["rate"] is None else f"{s['agree']}/{s['scored']} {s['rate']:.0%}"
        moves = " ".join("     -" if v is None else f"{v:+6.1f}" for v in s["median_excursion_st"].values())
        print(f"{label:<34}{rate:>12}  {s['undetermined']:>6}   {moves:>40}")
    print(f"\nintended \\ measured  " + " ".join(f"{s:>12}" for s in (*SHAPES, UNDETERMINED)))
    for intended, row in report["summary"]["all"]["confusion"].items():
        print(f"{intended:<20} " + " ".join(f"{n:>12}" for n in row.values()))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("manifest", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="results JSON (default: <manifest dir>/tone.json)")
    parser.add_argument("--f0", choices=["audio", "model"], default="audio")
    parser.add_argument("--threshold", type=float, default=DEFAULT_RULE.min_excursion_st, metavar="ST")
    parser.add_argument("-v", "--verbose", action="store_true", help="list every syllable")
    args = parser.parse_args(argv)

    rule = replace(DEFAULT_RULE, min_excursion_st=args.threshold)
    entries = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows, failures = score_manifest(entries, args.manifest.parent, args.f0, rule)
    if not rows:
        for failure in failures:
            print(f"FAILED {failure['wav']}: {failure['error']}", file=sys.stderr)
        print("no syllable to score", file=sys.stderr)
        return 1
    report = {
        "manifest": str(args.manifest),
        "f0_source": args.f0,
        "rule": asdict(rule),
        "summary": breakdowns(rows),
        "syllables": rows,
        "failures": failures,
    }
    default_name = "tone.json" if args.f0 == "audio" else "tone_model_f0.json"
    output = args.output or args.manifest.parent / default_name
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print_report(report, args.verbose)
    print(f"\nresults: {output}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
