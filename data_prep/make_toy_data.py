"""
Generate a tiny synthetic arithmetic dataset for local smoke-testing.

Each sample is a simple 2-number arithmetic problem with a short CoT trace:
    Question: "What is 3 + 7?"
    CoT:      "We need to add 3 and 7. 3 + 7 = 10."
    Answer:   "10"

Usage:
    python -m data_prep.make_toy_data --output_dir data/toy --n_train 200 --n_val 20
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


OPERATORS = ["+", "-", "*"]


def _make_sample(idx: int, rng: random.Random) -> dict:
    op  = rng.choice(OPERATORS)
    a   = rng.randint(1, 20)
    b   = rng.randint(1, 20)

    if op == "+":
        result = a + b
        cot = f"We need to add {a} and {b}. {a} + {b} = {result}."
        question = f"What is {a} + {b}?"
    elif op == "-":
        a, b = max(a, b), min(a, b)   # keep non-negative
        result = a - b
        cot = f"We need to subtract {b} from {a}. {a} - {b} = {result}."
        question = f"What is {a} - {b}?"
    else:
        result = a * b
        cot = f"We need to multiply {a} by {b}. {a} × {b} = {result}."
        question = f"What is {a} * {b}?"

    return {
        "id":       str(idx).zfill(6),
        "question": question,
        "cot":      cot,
        "answer":   str(result),
    }


def generate(
    output_dir: str | Path,
    n_train:    int = 200,
    n_val:      int = 20,
    n_test:     int = 50,
    seed:       int = 42,
) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    splits = {"train": n_train, "val": n_val, "test": n_test}
    idx = 0
    for split, n in splits.items():
        records = [_make_sample(idx + i, rng) for i in range(n)]
        idx += n
        path = out / f"{split}.jsonl"
        with open(path, "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        print(f"Wrote {n:4d} records → {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="data/toy")
    parser.add_argument("--n_train",    type=int, default=200)
    parser.add_argument("--n_val",      type=int, default=20)
    parser.add_argument("--n_test",     type=int, default=50)
    parser.add_argument("--seed",       type=int, default=42)
    a = parser.parse_args()
    generate(a.output_dir, a.n_train, a.n_val, a.n_test, a.seed)
