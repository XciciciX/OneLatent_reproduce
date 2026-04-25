"""
Evaluation for OneLatent.

Metrics (Section 4.1.4 of the paper):
  - Accuracy (%): exact-match after answer normalisation.
  - AvgOut:       average number of generated output tokens.
  - OTC:          Output Token Contribution = Acc / AvgOut  (Eq. 9).

Supported benchmarks:
  - GSM8K / GSM8K-Hard  – extract answer after "###"
  - SVAMP               – numeric answer
  - ProntoQA / ProsQA  – normalised final sentence (True/False or choice)

Example:
    python -m eval.evaluate \
        --model_dir checkpoints/stage3_epoch015 \
        --data     data/gsm8k_test.jsonl \
        --benchmark gsm8k \
        --device cuda \
        --batch_size 8
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Callable, Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

from datasets.reasoning_dataset import InferenceDataset, collate_fn
from models.latent_lm import (
    OneLatentModel,
    add_special_tokens_to_tokenizer,
    build_onelatent_model,
    resize_and_init_embeddings,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Answer extraction / normalisation
# ---------------------------------------------------------------------------

def _normalise(text: str) -> str:
    return " ".join(text.strip().lower().split())


def extract_gsm8k(generated: str) -> str:
    """Extract numeric answer after '###' (standard GSM8K protocol)."""
    # Collapse comma-separated digit groups first: $3,500 → $3500
    cleaned = re.sub(r"(\d),(\d)", r"\1\2", generated)
    cleaned = re.sub(r"[,\$]", "", cleaned)

    if "###" in cleaned:
        ans = cleaned.split("###")[-1].strip()
    else:
        nums = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
        ans = nums[-1] if nums else ""
    return _normalise(ans)


def extract_svamp(generated: str) -> str:
    nums = re.findall(r"-?\d+(?:\.\d+)?", generated)
    return _normalise(nums[-1]) if nums else ""


def extract_prontoqa(generated: str) -> str:
    """Normalised final sentence (typically 'True' or 'False')."""
    sentences = re.split(r"[.!?]", generated.strip())
    last = sentences[-1] if sentences[-1].strip() else (
        sentences[-2] if len(sentences) > 1 else sentences[0]
    )
    return _normalise(last)


def extract_prosqa(generated: str) -> str:
    return extract_prontoqa(generated)


EXTRACTORS: dict[str, Callable[[str], str]] = {
    "gsm8k":       extract_gsm8k,
    "gsm8k_hard":  extract_gsm8k,
    "gsm8k-hard":  extract_gsm8k,
    "svamp":       extract_svamp,
    "prontoqa":    extract_prontoqa,
    "prosqa":      extract_prosqa,
}


def get_extractor(benchmark: str) -> Callable[[str], str]:
    key = benchmark.lower().replace(" ", "_")
    return EXTRACTORS.get(key, _normalise)


# ---------------------------------------------------------------------------
# OTC metric
# ---------------------------------------------------------------------------

def compute_otc(acc: float, avg_out: float) -> float:
    """OTC = Acc / AvgOut (Eq. 9).  Returns 0 if avg_out is 0."""
    if avg_out < 1e-9:
        return 0.0
    return acc / avg_out


# ---------------------------------------------------------------------------
# Main evaluation function
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(
    model:          OneLatentModel,
    tokenizer,
    records:        list[dict],
    benchmark:      str,
    device:         str | torch.device = "cuda",
    batch_size:     int = 8,
    max_new_tokens: int = 64,
    gen_kwargs:     Optional[dict] = None,
) -> dict[str, float]:
    """
    Run greedy decoding on *records* and compute Acc, AvgOut, OTC.

    Args:
        model:          Loaded ``OneLatentModel``.
        tokenizer:      Matching tokenizer.
        records:        List of dicts with ``question`` and ``answer`` keys.
        benchmark:      Name used to select the answer extractor.
        device:         Torch device.
        batch_size:     Inference batch size.
        max_new_tokens: Maximum tokens to generate per sample.
        gen_kwargs:     Extra kwargs forwarded to ``model.generate()``.

    Returns:
        Dict with keys: ``acc``, ``avg_out``, ``otc``.
    """
    device = torch.device(device)
    gen_kwargs = gen_kwargs or {}
    extractor = get_extractor(benchmark)

    dataset = InferenceDataset(records, tokenizer)
    loader  = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, pad_token_id=tokenizer.pad_token_id or 0),
    )

    model.eval()
    correct  = 0
    total    = 0
    total_out_tokens = 0

    all_preds:  list[str] = []
    all_golds:  list[str] = []

    for batch in tqdm(loader, desc=f"Evaluating [{benchmark}]"):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        gold_answers   = batch["gold_answer"]

        # Generate
        generated_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            **gen_kwargs,
        )

        # When generate() receives inputs_embeds (not input_ids), HuggingFace
        # returns ONLY the newly generated tokens — no prompt prefix is
        # prepended.  Use the output as-is.
        new_ids = generated_ids

        for i, new_tok in enumerate(new_ids):
            # Count non-padding output tokens
            n_out = int((new_tok != tokenizer.pad_token_id).sum().item())
            total_out_tokens += n_out

            decoded = tokenizer.decode(new_tok, skip_special_tokens=True)
            pred    = extractor(decoded)
            gold    = _normalise(gold_answers[i])

            all_preds.append(pred)
            all_golds.append(gold)

            if pred == gold:
                correct += 1
            total += 1

    acc     = 100.0 * correct / max(total, 1)
    avg_out = total_out_tokens / max(total, 1)
    otc     = compute_otc(acc, avg_out)

    results = {
        "benchmark": benchmark,
        "acc":       round(acc, 4),
        "avg_out":   round(avg_out, 4),
        "otc":       round(otc, 4),
        "n_correct": correct,
        "n_total":   total,
    }
    logger.info(json.dumps(results))
    return results


# ---------------------------------------------------------------------------
# Multi-benchmark evaluation
# ---------------------------------------------------------------------------

def evaluate_all(
    model:          OneLatentModel,
    tokenizer,
    benchmark_files: dict[str, str],   # {benchmark_name: jsonl_path}
    device:         str = "cuda",
    batch_size:     int = 8,
    max_new_tokens: int = 64,
) -> dict[str, dict]:
    """
    Evaluate on multiple benchmarks and also compute macro-averaged OTC.

    Args:
        benchmark_files: Mapping from benchmark name to JSONL file path.

    Returns:
        Dict mapping benchmark name → metrics dict, plus an "AVG" entry.
    """
    all_results: dict[str, dict] = {}
    accs, otcs = [], []

    for name, path in benchmark_files.items():
        records = [json.loads(l) for l in open(path)]
        res = evaluate(
            model, tokenizer, records, name,
            device=device, batch_size=batch_size,
            max_new_tokens=max_new_tokens,
        )
        all_results[name] = res
        accs.append(res["acc"])
        otcs.append(res["otc"])

    if accs:
        avg_acc = sum(accs) / len(accs)
        avg_otc = sum(otcs) / len(otcs)
        all_results["AVG"] = {
            "acc": round(avg_acc, 4),
            "otc": round(avg_otc, 4),
        }

    return all_results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a OneLatent checkpoint.")
    parser.add_argument("--model_dir",      required=True,
                        help="Path to HF model checkpoint directory.")
    parser.add_argument("--data",           required=True,
                        help="JSONL evaluation file (or comma-separated list "
                             "of name:path pairs for multi-benchmark eval).")
    parser.add_argument("--benchmark",      default="gsm8k",
                        help="Benchmark name for answer extraction.")
    parser.add_argument("--device",         default="cuda")
    parser.add_argument("--batch_size",     type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--output",         default=None,
                        help="Optional path to save results JSON.")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = _parse_args()

    model, tokenizer = build_onelatent_model(args.model_dir)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Multi-benchmark: "name1:path1,name2:path2"
    if ":" in args.data and "," in args.data:
        pairs = [p.split(":") for p in args.data.split(",")]
        benchmark_files = {p[0]: p[1] for p in pairs}
        results = evaluate_all(
            model, tokenizer, benchmark_files,
            device=str(device),
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
        )
    else:
        records = [json.loads(l) for l in open(args.data)]
        results = {
            args.benchmark: evaluate(
                model, tokenizer, records, args.benchmark,
                device=device,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
            )
        }

    print(json.dumps(results, indent=2))
    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results saved → {args.output}")
