"""
Dataset classes for the three training stages of OneLatent.

Each stage has a different input format:

Stage 1 – CoT Cold Start
    Input:  [q, <|begin-latent|>, <|end-latent|>, r, a]
    Supervised positions: CoT tokens (r) + answer tokens (a)
    No latent token, no visual target.

Stage 2 – OneLatent Alignment
    Input:  [q, <|begin-latent|>, <|latent|>, <|end-latent|>, a]
    Supervised positions: answer tokens (a)
    Visual target: pre-extracted v ∈ R^d loaded from a .pt file.

Stage 3 – Focus Fine-tuning
    Input:  [q, <|begin-latent|>, <|latent|>, <|end-latent|>, a]
    Supervised positions: answer tokens (a)
    No visual target (MSE disabled).

All stages share the same on-disk data format (JSONL):
    {"id": "...", "question": "...", "cot": "...", "answer": "..."}

For Stage 2, an additional "target_path" field (path to the .pt file) or a
"stem" field (used to look up the target from a target_dir) must be present.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

from models.latent_lm import BEGIN_LATENT, LATENT_TOKEN, END_LATENT


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

def _build_stage1_sequence(question: str, cot: str, answer: str) -> str:
    """
    Stage 1: question + explicit CoT between latent markers + answer.
    The <|begin-latent|><|end-latent|> bracket is present but empty.
    """
    return (
        f"{question} "
        f"{BEGIN_LATENT}{END_LATENT} "
        f"{cot} "
        f"{answer}"
    )


def _build_stage23_sequence(question: str, answer: str) -> str:
    """
    Stages 2 & 3: question + one latent token + answer.
    """
    return (
        f"{question} "
        f"{BEGIN_LATENT}{LATENT_TOKEN}{END_LATENT} "
        f"{answer}"
    )


def _build_inference_prompt(question: str) -> str:
    """Inference prompt (no answer)."""
    return (
        f"{question} "
        f"{BEGIN_LATENT}{LATENT_TOKEN}{END_LATENT} "
    )


# ---------------------------------------------------------------------------
# Label masking helper
# ---------------------------------------------------------------------------

IGNORE_INDEX = -100


def _mask_labels(
    input_ids: list[int],
    tokenizer: PreTrainedTokenizer,
    mask_until_token_id: Optional[int] = None,
) -> list[int]:
    """
    Build a labels list where:
      - Positions before (and including) the first occurrence of
        *mask_until_token_id* are set to IGNORE_INDEX.
      - All other positions copy the input_id (supervised).

    If *mask_until_token_id* is None, all positions are supervised.
    """
    if mask_until_token_id is None:
        return list(input_ids)

    labels = list(input_ids)
    found = False
    for i, tid in enumerate(input_ids):
        if not found:
            labels[i] = IGNORE_INDEX
            if tid == mask_until_token_id:
                found = True
    return labels


# ---------------------------------------------------------------------------
# Stage 1 dataset
# ---------------------------------------------------------------------------

class Stage1Dataset(Dataset):
    """
    CoT Cold Start dataset.

    The model is trained to generate explicit CoT + answer.
    The <|begin-latent|><|end-latent|> markers are present but empty,
    so the model learns the latent interface before we fill it.

    Args:
        records:    List of dicts with keys: question, cot, answer.
        tokenizer:  Extended tokenizer.
        max_length: Maximum tokenized sequence length.
    """

    def __init__(
        self,
        records: list[dict],
        tokenizer: PreTrainedTokenizer,
        max_length: int = 512,
    ):
        self.records   = records
        self.tokenizer = tokenizer
        self.max_length = max_length

        self.end_latent_id = tokenizer.convert_tokens_to_ids(END_LATENT)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.records[idx]
        text = _build_stage1_sequence(
            rec["question"], rec.get("cot", ""), rec["answer"]
        )
        enc = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding=False,
            return_tensors=None,
        )
        input_ids = enc["input_ids"]

        # Mask everything up to and including <|end-latent|>
        labels = _mask_labels(input_ids, self.tokenizer, self.end_latent_id)

        return {
            "input_ids":      torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
            "labels":         torch.tensor(labels, dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Stage 2 dataset
# ---------------------------------------------------------------------------

class Stage2Dataset(Dataset):
    """
    OneLatent Alignment dataset.

    Each sample has a pre-extracted visual target vector (loaded from a .pt
    file) used for MSE supervision.

    Records must include either:
      - ``"target_path"``: absolute path to the .pt file, or
      - ``"stem"`` + a *target_dir* argument to locate the .pt file.

    Args:
        records:    List of dicts with keys: question, answer, and
                    (target_path | stem).
        tokenizer:  Extended tokenizer.
        target_dir: Directory containing .pt target files (used with "stem").
        max_length: Maximum tokenized sequence length.
    """

    def __init__(
        self,
        records: list[dict],
        tokenizer: PreTrainedTokenizer,
        target_dir: Optional[str | Path] = None,
        max_length: int = 512,
    ):
        self.records    = records
        self.tokenizer  = tokenizer
        self.target_dir = Path(target_dir) if target_dir else None
        self.max_length = max_length

        self.end_latent_id = tokenizer.convert_tokens_to_ids(END_LATENT)

    def __len__(self) -> int:
        return len(self.records)

    def _load_target(self, rec: dict) -> torch.Tensor:
        if "target_path" in rec:
            path = Path(rec["target_path"])
        elif "stem" in rec and self.target_dir is not None:
            path = self.target_dir / (str(rec["stem"]) + ".pt")
        elif "id" in rec and self.target_dir is not None:
            path = self.target_dir / (str(rec["id"]).zfill(8) + ".pt")
        else:
            raise KeyError(
                "Record must have 'target_path' or 'stem' (with target_dir)."
            )
        return torch.load(path, weights_only=True)  # (D,)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.records[idx]
        text = _build_stage23_sequence(rec["question"], rec["answer"])
        enc = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding=False,
            return_tensors=None,
        )
        input_ids = enc["input_ids"]

        # Supervise only answer tokens
        labels = _mask_labels(input_ids, self.tokenizer, self.end_latent_id)
        target = self._load_target(rec)

        return {
            "input_ids":      torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
            "labels":         torch.tensor(labels, dtype=torch.long),
            "visual_target":  target,  # (D,)
        }


# ---------------------------------------------------------------------------
# Stage 3 dataset  (same structure as Stage 2, no visual target)
# ---------------------------------------------------------------------------

class Stage3Dataset(Dataset):
    """
    Focus Fine-tuning dataset.

    Same input format as Stage 2 but without visual targets (MSE disabled).

    Args:
        records:    List of dicts with keys: question, answer.
        tokenizer:  Extended tokenizer.
        max_length: Maximum tokenized sequence length.
    """

    def __init__(
        self,
        records: list[dict],
        tokenizer: PreTrainedTokenizer,
        max_length: int = 512,
    ):
        self.records    = records
        self.tokenizer  = tokenizer
        self.max_length = max_length

        self.end_latent_id = tokenizer.convert_tokens_to_ids(END_LATENT)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.records[idx]
        text = _build_stage23_sequence(rec["question"], rec["answer"])
        enc = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding=False,
            return_tensors=None,
        )
        input_ids = enc["input_ids"]
        labels = _mask_labels(input_ids, self.tokenizer, self.end_latent_id)

        return {
            "input_ids":      torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
            "labels":         torch.tensor(labels, dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Inference dataset
# ---------------------------------------------------------------------------

class InferenceDataset(Dataset):
    """
    Inference / evaluation dataset.

    Builds the prompt with the latent slot but no answer.

    Args:
        records:    List of dicts with at least a "question" key.
        tokenizer:  Extended tokenizer.
        max_length: Maximum prompt length.
    """

    def __init__(
        self,
        records: list[dict],
        tokenizer: PreTrainedTokenizer,
        max_length: int = 256,
    ):
        self.records    = records
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        prompt = _build_inference_prompt(rec["question"])
        enc = self.tokenizer(
            prompt,
            max_length=self.max_length,
            truncation=True,
            padding=False,
            return_tensors=None,
        )
        return {
            "input_ids":      torch.tensor(enc["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
            "gold_answer":    rec.get("answer", ""),
            "question":       rec["question"],
        }


# ---------------------------------------------------------------------------
# Collation helpers
# ---------------------------------------------------------------------------

def pad_sequence_left(
    sequences: list[torch.Tensor],
    padding_value: int,
) -> torch.Tensor:
    """Left-pad a list of 1-D tensors to the same length."""
    max_len = max(s.size(0) for s in sequences)
    padded = torch.full((len(sequences), max_len), padding_value, dtype=torch.long)
    for i, s in enumerate(sequences):
        padded[i, max_len - s.size(0) :] = s
    return padded


def collate_fn(batch: list[dict], pad_token_id: int = 0) -> dict[str, torch.Tensor]:
    """
    Dynamic padding collator compatible with all stage datasets.

    Pads ``input_ids``, ``attention_mask``, and ``labels`` (right-padding).
    Stacks ``visual_target`` if present.
    """
    keys = batch[0].keys()
    out: dict[str, torch.Tensor] = {}

    for key in keys:
        if key in ("input_ids", "attention_mask", "labels"):
            tensors = [item[key] for item in batch]
            pad_val = IGNORE_INDEX if key == "labels" else (
                0 if key == "attention_mask" else pad_token_id
            )
            max_len = max(t.size(0) for t in tensors)
            padded = torch.full(
                (len(tensors), max_len), pad_val, dtype=torch.long
            )
            for i, t in enumerate(tensors):
                padded[i, : t.size(0)] = t
            out[key] = padded

        elif key == "visual_target":
            out["visual_targets"] = torch.stack(
                [item["visual_target"] for item in batch]
            )

        elif key in ("gold_answer", "question"):
            out[key] = [item[key] for item in batch]

    return out


# ---------------------------------------------------------------------------
# JSONL loading utilities
# ---------------------------------------------------------------------------

def load_jsonl(path: str | Path) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def make_dataset(
    jsonl_path: str | Path,
    tokenizer: PreTrainedTokenizer,
    stage: int,
    target_dir: Optional[str | Path] = None,
    max_length: int = 512,
) -> Dataset:
    """
    Factory that returns the appropriate :class:`Dataset` for *stage*.

    Args:
        jsonl_path:  Path to the JSONL data file.
        tokenizer:   Extended tokenizer.
        stage:       1, 2, or 3.
        target_dir:  Only required for Stage 2 (pre-extracted .pt targets).
        max_length:  Maximum sequence length.
    """
    records = load_jsonl(jsonl_path)
    if stage == 1:
        return Stage1Dataset(records, tokenizer, max_length)
    elif stage == 2:
        return Stage2Dataset(records, tokenizer, target_dir, max_length)
    elif stage == 3:
        return Stage3Dataset(records, tokenizer, max_length)
    else:
        raise ValueError(f"Invalid stage: {stage}. Must be 1, 2, or 3.")
