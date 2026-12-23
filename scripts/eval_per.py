#!/usr/bin/env python
"""Phone error rate of synthesized audio against its intended IPA.

The manifest is a JSON list of objects with ``ipa`` (intended IPA) and ``wav``
(path relative to the manifest's directory).  An entry may also carry
``target_span``, a ``[start, end)`` character range of ``ipa``: errors are then
also reported for that span alone (an entry without it is its own target).
Other keys are ignored.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import fields, replace
from pathlib import Path

import _common  # noqa: F401  (sets the HF_HOME default)

from yayan.eval import Normalization, aggregate, load_recognizer, phones, score
from yayan.eval.scoring import removed_characters_in, score_target, target_phone_span

FLAGS = [f.name for f in fields(Normalization)]


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("manifest", nargs="?", default="output/probe/manifest.json", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="results JSON (default: <manifest dir>/per.json)")
    parser.add_argument("--recognizer", default="zipa-large", choices=["zipa-small", "zipa-large"])
    parser.add_argument("--model-dir", type=Path, help="directory with model.onnx and tokens.txt")
    parser.add_argument("--top", type=int, default=15, help="confusions to list")
    for name in FLAGS:
        parser.add_argument(
            "--" + name.replace("_", "-"),
            action=argparse.BooleanOptionalAction,
            default=getattr(Normalization(), name),
        )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.manifest.is_file():
        print(f"manifest not found: {args.manifest}", file=sys.stderr)
        return 2
    entries = json.loads(args.manifest.read_text(encoding="utf-8"))
    norm = replace(Normalization(), **{name: getattr(args, name) for name in FLAGS})
    recognizer = load_recognizer(args.recognizer, model_dir=args.model_dir)
    inventory = recognizer.inventory()

    results, failures = [], []
    removed: Counter = Counter()
    unproducible: Counter = Counter()
    for index, entry in enumerate(entries):
        if not entry.get("wav"):
            failures.append({"index": index, "wav": None, "error": "not synthesized"})
            continue
        try:
            wav = args.manifest.parent / entry["wav"]
            ref = phones(entry["ipa"], norm)
            span = entry.get("target_span")
            target = None if span is None else target_phone_span(entry["ipa"], span, norm)
            heard = recognizer.recognize(wav)
        except Exception as error:  # one bad item must not lose the run (ONNX errors included)
            failures.append({"index": index, "wav": entry.get("wav"), "error": str(error)})
            continue
        hyp = phones("".join(heard), norm)
        removed.update(removed_characters_in(entry["ipa"], norm))
        # Reference phones the recognizer cannot spell are guaranteed errors.
        unproducible.update(p for p in ref if not _spellable(p, inventory))
        result = {"index": index, "wav": entry["wav"], "ipa": entry["ipa"], "raw_hyp": heard, **score(ref, hyp)}
        if target is not None:
            result["target"] = score_target(ref, hyp, *target)
        results.append(result)

    summary = aggregate(results, top=args.top)
    summary["failed"] = len(failures)
    target_summary = None
    if any("target" in item for item in results):
        # An entry with no span is all target.
        target_summary = aggregate([item.get("target", item) for item in results], top=args.top)
        target_summary["edge_insertions"] = sum(
            item.get("target", {}).get("edge_insertions", 0) for item in results
        )
    report = {
        "manifest": str(args.manifest),
        "recognizer": recognizer.name,
        "normalization": norm.as_dict(),
        "removed_from_reference": dict(removed),
        "unproducible_reference_phones": dict(unproducible),
        "summary": summary,
        "target_summary": target_summary,
        "items": results,
        "failures": failures,
    }
    output = args.output or args.manifest.parent / "per.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print_report(report)
    print(f"\nresults: {output}")
    return 1 if failures or not results else 0


def _print_totals(label: str, s: dict) -> None:
    failed = f", {s['failed']} failed" if "failed" in s else ""
    print(
        f"\n{label}: PER {s['per']:.1%}  weighted PER {s['weighted_per']:.1%}  "
        f"(S={s['substitutions']} I={s['insertions']} D={s['deletions']} N={s['ref_length']}, "
        f"{s['items']} items{failed})"
    )
    if s["top_substitutions"]:
        print("substitutions (ref→hyp): " + ", ".join(f"{r}→{h} ×{c}" for r, h, c in s["top_substitutions"]))
    for name, key in (("insertions", "top_insertions"), ("deletions", "top_deletions")):
        if s[key]:
            print(f"{name}: " + ", ".join(f"{p} ×{c}" for p, c in s[key]))


def _spellable(phone: str, inventory: set[str]) -> bool:
    import unicodedata

    return all(c in inventory for c in unicodedata.normalize("NFD", phone))


def print_report(report: dict) -> None:
    on = [k.removeprefix("strip_") for k, v in report["normalization"].items() if v]
    print(f"recognizer: {report['recognizer']}")
    print(f"stripped:   {', '.join(on) or 'nothing'} (plus stress, boundaries, punctuation, tie bars)")
    if report["removed_from_reference"]:
        counts = ", ".join(f"U+{ord(c):04X}×{n}" for c, n in report["removed_from_reference"].items())
        print(f"removed from reference: {counts}")

    print(f"\n{'#':>3}  {'PER':>6}  {'wPER':>6}  {'S':>3} {'I':>3} {'D':>3} {'N':>4}  wav")
    for item in report["items"]:
        print(
            f"{item['index']:>3}  {item['per']:>6.1%}  {item['weighted_per']:>6.1%}  "
            f"{item['substitutions']:>3} {item['insertions']:>3} {item['deletions']:>3} "
            f"{item['ref_length']:>4}  {item['wav']}"
        )
        print(f"       ref: {' '.join(item['ref_phones'])}")
        print(f"       hyp: {' '.join(item['hyp_phones'])}")
        if "target" in item:
            t = item["target"]
            print(
                f"       target: PER {t['per']:.1%}  wPER {t['weighted_per']:.1%}  "
                f"ref: {' '.join(t['ref_phones'])}  hyp: {' '.join(t['hyp_phones'])}"
            )
    for failure in report["failures"]:
        print(f"{failure['index']:>3}  FAILED  {failure['wav']}: {failure['error']}")

    s = report["summary"]
    _print_totals("total", s)
    if report["target_summary"]:
        t = report["target_summary"]
        print()
        _print_totals("target only", t)
        print(f"insertions on a target/context boundary, counted as target: {t['edge_insertions']}")
    if report["unproducible_reference_phones"]:
        counts = ", ".join(f"{p} ×{c}" for p, c in report["unproducible_reference_phones"].items())
        print(f"reference phones the recognizer cannot emit: {counts}")
    if s["unknown_to_encoder"]:
        print("unknown to feature encoder (cost 1): " + " ".join(s["unknown_to_encoder"]))


if __name__ == "__main__":
    sys.exit(main())
