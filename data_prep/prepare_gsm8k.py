"""
Download and preprocess GSM8K / GSM8K-Aug-NL for OneLatent training.

Produces three artifacts in --output_dir:
  train.jsonl   – training records (question / cot / answer)
  val.jsonl     – validation records  (last 1 % of train split)
  images/       – rendered CoT PNG images  (1024×1024)
  targets/      – pre-extracted visual hidden-state .pt vectors
  index.jsonl   – stem → image/target mapping for the dataloader

Usage (minimal – skip target extraction, render images only):
    python -m data_prep.prepare_gsm8k \
        --output_dir data/gsm8k_aug \
        --render_only

Full pipeline:
    python -m data_prep.prepare_gsm8k \
        --output_dir data/gsm8k_aug \
        --llm_hidden_dim 2048 \
        --device cuda
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from datasets import load_dataset  # HuggingFace datasets


# ---------------------------------------------------------------------------
# GSM8K answer extraction
# ---------------------------------------------------------------------------

def _extract_answer(solution: str) -> str:
    """Pull the numeric answer after '####'."""
    if "####" in solution:
        return solution.split("####")[-1].strip()
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", solution)
    return nums[-1].replace(",", "") if nums else ""


def _extract_cot(solution: str) -> str:
    """Remove the final '#### ...' line to get the CoT text."""
    parts = solution.split("####")
    return parts[0].strip() if len(parts) > 1 else solution.strip()


# ---------------------------------------------------------------------------
# GSM8K-Aug-NL loader
# ---------------------------------------------------------------------------

def load_gsm8k_aug(split: str = "train") -> list[dict]:
    """
    Load GSM8K-AugNL (Deng et al., 2023) from HuggingFace.
    Falls back to standard GSM8K if the augmented version is unavailable.
    """
    try:
        ds = load_dataset("Vivacem/gsm8k_aug_nl", split=split)
        records = []
        for i, row in enumerate(ds):
            records.append({
                "id":       str(i).zfill(8),
                "question": row["question"],
                "cot":      row.get("cot") or row.get("solution", ""),
                "answer":   row.get("answer") or _extract_answer(
                    row.get("solution", "")
                ),
            })
        return records
    except Exception:
        pass

    # Fallback: standard GSM8K
    ds = load_dataset("openai/gsm8k", "main", split=split)
    records = []
    for i, row in enumerate(ds):
        sol = row["answer"]
        records.append({
            "id":       str(i).zfill(8),
            "question": row["question"],
            "cot":      _extract_cot(sol),
            "answer":   _extract_answer(sol),
        })
    return records


# ---------------------------------------------------------------------------
# Write JSONL
# ---------------------------------------------------------------------------

def write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    print(f"Wrote {len(records)} records → {path}")


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def prepare(
    output_dir:     str,
    val_fraction:   float = 0.01,
    canvas_size:    int   = 1024,
    padding:        int   = 20,
    render_only:    bool  = False,
    llm_hidden_dim: int   = 2048,
    encoder_type:   str   = "clip_l",
    batch_size:     int   = 64,
    device:         str   = "cuda",
    overwrite:      bool  = False,
) -> None:
    out = Path(output_dir)

    # ---- 1. Load & split ----
    print("Loading GSM8K-AugNL (or fallback to GSM8K) …")
    train_all = load_gsm8k_aug("train")
    test_recs  = load_gsm8k_aug("test")

    n_val = max(1, int(len(train_all) * val_fraction))
    val_recs   = train_all[-n_val:]
    train_recs = train_all[:-n_val]

    write_jsonl(train_recs, out / "train.jsonl")
    write_jsonl(val_recs,   out / "val.jsonl")
    write_jsonl(test_recs,  out / "test.jsonl")

    # ---- 2. Render CoT images ----
    print("\nRendering CoT images …")
    from data_prep.render_cot import render_dataset

    img_dir = out / "images"
    render_dataset(
        train_recs + val_recs,
        output_dir=img_dir,
        canvas_size=canvas_size,
        padding=padding,
        overwrite=overwrite,
    )

    if render_only:
        print("Skipping target extraction (--render_only).")
        return

    # ---- 3. Extract hidden-state targets ----
    print("\nExtracting visual hidden-state targets …")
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
    print("\nData preparation complete.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir",     required=True)
    parser.add_argument("--val_fraction",   type=float, default=0.01)
    parser.add_argument("--canvas_size",    type=int,   default=1024)
    parser.add_argument("--padding",        type=int,   default=20)
    parser.add_argument("--render_only",    action="store_true")
    parser.add_argument("--llm_hidden_dim", type=int,   default=2048)
    parser.add_argument("--encoder_type",   default="clip_l",
                        choices=["clip_l", "dual"])
    parser.add_argument("--batch_size",     type=int,   default=64)
    parser.add_argument("--device",         default="cuda")
    parser.add_argument("--overwrite",      action="store_true")
    a = parser.parse_args()

    prepare(
        output_dir=a.output_dir,
        val_fraction=a.val_fraction,
        canvas_size=a.canvas_size,
        padding=a.padding,
        render_only=a.render_only,
        llm_hidden_dim=a.llm_hidden_dim,
        encoder_type=a.encoder_type,
        batch_size=a.batch_size,
        device=a.device,
        overwrite=a.overwrite,
    )
