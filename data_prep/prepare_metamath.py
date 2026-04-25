"""
Prepare meta-math/MetaMathQA for OneLatent training.

MetaMathQA is a 395k-sample augmented math dataset derived from GSM8K and MATH.
We filter for GSM-origin samples (type contains "GSM"), which gives ~100k samples
with explicit CoT traces — the closest open-source equivalent to the paper's
GSM8K-AugNL training set.

Each output record:
    {"id": "000000", "question": "...", "cot": "...", "answer": "..."}

Usage:
    python -m data_prep.prepare_metamath \
        --output_dir  data/metamath \
        --max_train   100000 \
        --canvas_size 1024 \
        --device      cuda

Full pipeline (render + extract targets):
    python -m data_prep.prepare_metamath \
        --output_dir  data/metamath \
        --llm_hidden_dim 1536 \
        --device      cuda
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


# ---------------------------------------------------------------------------
# MetaMathQA parsing
# ---------------------------------------------------------------------------

def _parse_response(response: str) -> tuple[str, str]:
    """
    Split MetaMathQA 'response' field into (cot, answer).

    The response ends with  '... The answer is: <NUMBER>'
    or                      '... #### <NUMBER>'
    """
    # Try 'The answer is: X'
    m = re.search(r"[Tt]he answer is[:\s]+(-?\d[\d,\.]*)", response)
    if m:
        answer = m.group(1).replace(",", "")
        cot    = response[: m.start()].strip()
        return cot, answer

    # Try GSM8K-style '#### X'
    if "####" in response:
        parts  = response.split("####")
        answer = parts[-1].strip().replace(",", "")
        cot    = parts[0].strip()
        return cot, answer

    # Fallback: whole response is CoT, last number is answer
    nums   = re.findall(r"-?\d[\d,\.]*", response)
    answer = nums[-1].replace(",", "") if nums else ""
    return response.strip(), answer


def load_metamath_gsm(
    max_train: int = 100_000,
    val_fraction: float = 0.01,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Download MetaMathQA and return (train, val, test) record lists.

    Filters to GSM-origin samples only (type field contains 'GSM').
    """
    from datasets import load_dataset
    import random

    print("Downloading meta-math/MetaMathQA …")
    ds = load_dataset("meta-math/MetaMathQA", split="train")

    # Filter GSM-origin samples
    gsm_rows = [row for row in ds if "GSM" in row.get("type", "")]
    print(f"GSM-origin rows: {len(gsm_rows)}")

    rng = random.Random(seed)
    rng.shuffle(gsm_rows)

    # Cap training set
    gsm_rows = gsm_rows[: max_train]

    # Build records
    records: list[dict] = []
    for i, row in enumerate(gsm_rows):
        cot, answer = _parse_response(row["response"])
        records.append({
            "id":       str(i).zfill(8),
            "question": row["query"].strip(),
            "cot":      cot,
            "answer":   answer,
        })

    n_val   = max(1, int(len(records) * val_fraction))
    n_test  = max(1, int(len(records) * val_fraction))
    train   = records[: -(n_val + n_test)]
    val     = records[-(n_val + n_test) : -n_test]
    test    = records[-n_test :]
    return train, val, test


def load_gsm8k_test() -> list[dict]:
    """Load the standard GSM8K test set for final evaluation."""
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    records = []
    for i, row in enumerate(ds):
        sol    = row["answer"]
        answer = sol.split("####")[-1].strip().replace(",", "") if "####" in sol else ""
        cot    = sol.split("####")[0].strip() if "####" in sol else sol
        records.append({
            "id":       str(i).zfill(8),
            "question": row["question"].strip(),
            "cot":      cot,
            "answer":   answer,
        })
    return records


# ---------------------------------------------------------------------------
# Write helpers
# ---------------------------------------------------------------------------

def _write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    print(f"  Wrote {len(records):>7,} records → {path}")


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def prepare(
    output_dir:     str,
    max_train:      int   = 100_000,
    canvas_size:    int   = 1024,
    padding:        int   = 20,
    render_only:    bool  = False,
    llm_hidden_dim: int   = 1536,   # Qwen2-1.5B default
    encoder_type:   str   = "clip_l",
    batch_size:     int   = 64,
    device:         str   = "cuda",
    overwrite:      bool  = False,
) -> None:
    out = Path(output_dir)

    # ---- 1. Download & split ----
    print("\n=== Step 1: Download MetaMathQA ===")
    train, val, test = load_metamath_gsm(max_train=max_train)
    gsm_test = load_gsm8k_test()

    _write_jsonl(train,    out / "train.jsonl")
    _write_jsonl(val,      out / "val.jsonl")
    _write_jsonl(test,     out / "test.jsonl")
    _write_jsonl(gsm_test, out / "gsm8k_test.jsonl")

    # ---- 2. Render CoT images ----
    print("\n=== Step 2: Render CoT images ===")
    from data_prep.render_cot import render_dataset

    img_dir = out / "images"
    # Render train + val (test doesn't need images — no Stage 2 target needed)
    render_dataset(
        train + val,
        output_dir=img_dir,
        canvas_size=canvas_size,
        padding=padding,
        overwrite=overwrite,
    )
    print(f"  Images → {img_dir}")

    if render_only:
        print("\nSkipping target extraction (--render_only).")
        return

    # ---- 3. Extract vision targets ----
    print("\n=== Step 3: Extract vision targets ===")
    from data_prep.extract_targets import extract_targets, build_index

    tgt_dir = out / "targets"
    extract_targets(
        image_dir=img_dir,
        output_dir=tgt_dir,
        llm_hidden_dim=llm_hidden_dim,
        encoder_type=encoder_type,
        batch_size=batch_size,
        device=device,
        overwrite=overwrite,
    )
    build_index(img_dir, tgt_dir, out / "index.jsonl")

    print(f"\nData preparation complete → {out}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir",     required=True)
    parser.add_argument("--max_train",      type=int,   default=100_000)
    parser.add_argument("--canvas_size",    type=int,   default=1024)
    parser.add_argument("--padding",        type=int,   default=20)
    parser.add_argument("--render_only",    action="store_true")
    parser.add_argument("--llm_hidden_dim", type=int,   default=1536,
                        help="Hidden dim of your LLM (Qwen2-1.5B=1536, 7B=3584)")
    parser.add_argument("--encoder_type",   default="clip_l",
                        choices=["clip_l", "dual"])
    parser.add_argument("--batch_size",     type=int,   default=64)
    parser.add_argument("--device",         default="cuda")
    parser.add_argument("--overwrite",      action="store_true")
    a = parser.parse_args()

    prepare(
        output_dir=a.output_dir,
        max_train=a.max_train,
        canvas_size=a.canvas_size,
        padding=a.padding,
        render_only=a.render_only,
        llm_hidden_dim=a.llm_hidden_dim,
        encoder_type=a.encoder_type,
        batch_size=a.batch_size,
        device=a.device,
        overwrite=a.overwrite,
    )
