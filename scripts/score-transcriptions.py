#!/usr/bin/env python3
"""Score transcript.json files against a fixed manifest; no inference, downloads or text rewriting.

Usage: python3 scripts/score-transcriptions.py manifest.json results-directory --output report.json
Manifest: [{"label": "te-0", "language": "te", "reference": "...", ...}, ...]. Results must contain
<label>.transcript.json. Normalized scoring uses NFC, case folding and punctuation/whitespace removal
only. Digits, words and script differences are retained. Source/chunk quality remains unreviewed.
"""
import argparse
import json
from pathlib import Path
import unicodedata


def normalize(text):
    text = unicodedata.normalize("NFC", text).casefold()
    return " ".join("".join(ch for ch in text if not unicodedata.category(ch).startswith("P")).split())


def edits(reference, hypothesis):
    """Levenshtein counts with linear memory. Tie order: substitution, deletion, insertion."""
    previous = [(i, 0, 0, i) for i in range(len(hypothesis) + 1)]
    for i, ref in enumerate(reference, 1):
        row = [(i, 0, i, 0)]
        for j, hyp in enumerate(hypothesis, 1):
            if ref == hyp:
                row.append(previous[j - 1])
            else:
                c, s, d, ins = previous[j - 1]
                options = [(c + 1, s + 1, d, ins)]
                c, s, d, ins = previous[j]
                options.append((c + 1, s, d + 1, ins))
                c, s, d, ins = row[j - 1]
                options.append((c + 1, s, d, ins + 1))
                row.append(min(options, key=lambda x: x[0]))
        previous = row
    cost, substitutions, deletions, insertions = previous[-1]
    return {"errors": cost, "substitutions": substitutions, "deletions": deletions,
            "insertions": insertions, "reference_units": len(reference),
            "error_rate": cost / len(reference) if reference else (0 if not hypothesis else None)}


def score(reference, hypothesis):
    return {"wer": edits(reference.split(), hypothesis.split()), "cer": edits(reference, hypothesis)}


def report(manifest, directory):
    rows = []
    for item in manifest:
        transcript = json.loads((directory / (item["label"] + ".transcript.json")).read_text())
        ref, hyp = item["reference"], transcript["text"]
        rows.append({**{k: v for k, v in item.items() if k != "audio"}, "hypothesis": hyp,
                     "model_revision": transcript["model_revision"], "quality": transcript["quality"],
                     "raw": score(ref, hyp), "normalized": score(normalize(ref), normalize(hyp))})
    groups = {}
    for key in sorted({item.get("source", "custom") + ":" + item["language"] for item in rows}):
        members = [r for r in rows if r.get("source", "custom") + ":" + r["language"] == key]
        group = {"clips": len(members), "audio_seconds": sum(r.get("duration_s", 0) for r in members)}
        for kind in ("raw", "normalized"):
            group[kind] = {}
            for unit in ("wer", "cer"):
                counts = {field: sum(r[kind][unit][field] for r in members) for field in
                          ("errors", "substitutions", "deletions", "insertions", "reference_units")}
                counts["error_rate"] = counts["errors"] / counts["reference_units"] if counts["reference_units"] else None
                group[kind][unit] = counts
        groups[key] = group
    return {"scoring": {"normalization": "NFC + casefold + punctuation removal + whitespace collapse; numbers/scripts unchanged",
                        "cer_units": "Unicode code points including spaces; not grapheme clusters",
                        "selection": "See each row's source/split/index; this is a subset, not a full benchmark run",
                        "mixed_script": "Latin English references versus Telugu-script output count as errors; no transliteration adjustment"},
            "groups": groups, "clips": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = report(json.loads(args.manifest.read_text()), args.directory)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result["groups"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
