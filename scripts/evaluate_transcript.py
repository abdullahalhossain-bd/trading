from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(char if char.isalnum() else " " for char in text)
    return " ".join(text.split())


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for row, ref_token in enumerate(reference, start=1):
        current = [row]
        for column, hyp_token in enumerate(hypothesis, start=1):
            current.append(
                min(
                    current[column - 1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (ref_token != hyp_token),
                )
            )
        previous = current
    return previous[-1]


def error_rate(reference: str, hypothesis: str, *, characters: bool = False) -> dict:
    ref = normalize(reference)
    hyp = normalize(hypothesis)
    ref_tokens = list(ref) if characters else ref.split()
    hyp_tokens = list(hyp) if characters else hyp.split()
    errors = edit_distance(ref_tokens, hyp_tokens)
    denominator = len(ref_tokens)
    return {
        "errors": errors,
        "reference_units": denominator,
        "hypothesis_units": len(hyp_tokens),
        "rate": errors / denominator if denominator else (0.0 if not hyp_tokens else 1.0),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Calculate normalized WER and CER against a human-reviewed reference."
    )
    parser.add_argument("reference", type=Path)
    parser.add_argument("hypothesis", type=Path)
    parser.add_argument("--language", default="und")
    args = parser.parse_args()
    reference = args.reference.read_text(encoding="utf-8")
    hypothesis = args.hypothesis.read_text(encoding="utf-8")
    report = {
        "language": args.language,
        "normalization": "Unicode NFKC, casefold, punctuation-to-space, whitespace collapse",
        "wer": error_rate(reference, hypothesis),
        "cer": error_rate(reference, hypothesis, characters=True),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
