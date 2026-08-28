#!/usr/bin/env python3
"""Fail fast if a CPRB-15 release has unexpected dimensions or values."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def main():
    items = pd.read_csv(DATA / "benchmark_items.csv")
    ratings = pd.read_csv(DATA / "benchmark_ratings.csv")
    blinding = pd.read_csv(DATA / "benchmark_blinding.csv")
    response_levels = ratings[["question_id", "source", "rater"]].drop_duplicates()
    primary = response_levels[response_levels["source"].ne("DeepSeek")]

    expected = {
        "items": (len(items), 75),
        "questions": (items["question_id"].nunique(), 15),
        "sources": (items["source"].nunique(), 5),
        "metric ratings": (len(ratings), 1260),
        "response evaluations": (len(response_levels), 420),
        "primary response evaluations": (len(primary), 399),
        "blinding judgments": (len(blinding), 105),
    }
    failures = []
    for label, (observed, wanted) in expected.items():
        print(f"{label:30s} observed={observed:4d} expected={wanted:4d}")
        if observed != wanted:
            failures.append(label)
    if not ratings["score"].between(1, 5).all():
        failures.append("rating range")
    if not blinding["correctly_identified_physician"].isin([0, 1]).all():
        failures.append("blinding values")
    if failures:
        raise SystemExit("Validation failed: " + ", ".join(failures))
    print("PASS: CPRB-15 release dimensions and value ranges are valid.")


if __name__ == "__main__":
    main()
