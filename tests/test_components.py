"""
Smoke tests for all OneLatent components.

Runs entirely on CPU with a tiny randomly-initialised GPT-2 config —
no model download required.

Run:
    python -m pytest tests/test_components.py -v
  or directly:
    python tests/test_components.py
"""

from __future__ import annotations

import sys
import os
import json
import tempfile
from pathlib import Path

# Make sure project root is on the path when running directly
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import pytest
from transformers import GPT2Config, GPT2LMHeadModel, GPT2Tokenizer


# ---------------------------------------------------------------------------
# Shared fixture: tiny GPT-2 + extended tokenizer
# ---------------------------------------------------------------------------

def _make_tiny_model():
    """
    Build a randomly-initialised GPT-2 with 2 layers, 4 heads, hidden=64.
    No downloads needed.
    """
    from models.latent_lm import (
        add_special_tokens_to_tokenizer,
        resize_and_init_embeddings,
        OneLatentModel,
    )

    cfg = GPT2Config(
        n_layer=2, n_head=4, n_embd=64,
        vocab_size=50257,
    )
    base  = GPT2LMHeadModel(cfg)
    # GPT-2 tokenizer is bundled with transformers (no network call)
    tok   = GPT2Tokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token

    add_special_tokens_to_tokenizer(tok)
    resize_and_init_embeddings(base, tok)

    model = OneLatentModel(base, tok, lambda_mse=1.0)
    model.eval()
    return model, tok


# ===========================================================================
# 1. CoT rendering
# ===========================================================================

class TestRenderCot:
    def test_short_text(self):
        from data_prep.render_cot import render_cot_image
        img = render_cot_image("Hello world.", canvas_size=128, padding=4)
        assert img.size == (128, 128)
        assert img.mode == "RGB"

    def test_long_text_fits(self):
        """Long CoT must fit without truncation (no assertion error from PIL)."""
        from data_prep.render_cot import render_cot_image
        long_cot = ("Step " + "x " * 200) * 3
        img = render_cot_image(long_cot, canvas_size=256, padding=10)
        assert img.size == (256, 256)

    def test_normalise_latex(self):
        from data_prep.render_cot import normalise_cot
        out = normalise_cot(r"3 \times 4 \leq 20")
        assert "×" in out
        assert "≤" in out
        assert r"\times" not in out

    def test_batch_render(self, tmp_path):
        from data_prep.render_cot import render_dataset
        records = [
            {"id": "000001", "cot": "Step one: add."},
            {"id": "000002", "cot": "Step one: subtract."},
        ]
        paths = render_dataset(records, tmp_path, canvas_size=128)
        assert len(paths) == 2
        for p in paths:
            assert p.exists()


# ===========================================================================
# 2. Special-token management
# ===========================================================================

class TestSpecialTokens:
    def test_tokens_added(self):
        from models.latent_lm import (
            add_special_tokens_to_tokenizer,
            BEGIN_LATENT, LATENT_TOKEN, END_LATENT,
        )
        tok = GPT2Tokenizer.from_pretrained("gpt2")
        tok.pad_token = tok.eos_token
        add_special_tokens_to_tokenizer(tok)

        for t in (BEGIN_LATENT, LATENT_TOKEN, END_LATENT):
            tid = tok.convert_tokens_to_ids(t)
            assert tid != tok.unk_token_id, f"{t} not in vocab"

    def test_roundtrip(self):
        from models.latent_lm import (
            add_special_tokens_to_tokenizer,
            BEGIN_LATENT, LATENT_TOKEN, END_LATENT,
        )
        tok = GPT2Tokenizer.from_pretrained("gpt2")
        tok.pad_token = tok.eos_token
        add_special_tokens_to_tokenizer(tok)

        text = f"Hello {BEGIN_LATENT}{LATENT_TOKEN}{END_LATENT} world"
        ids  = tok.encode(text)
        back = tok.decode(ids)
        for t in (BEGIN_LATENT, LATENT_TOKEN, END_LATENT):
            assert t in back


# ===========================================================================
# 3. Dataset construction
# ===========================================================================

class TestDatasets:
    def _records(self):
        return [
            {"id": "0", "question": "What is 2+2?",  "cot": "2+2=4.", "answer": "4"},
            {"id": "1", "question": "What is 3*5?",  "cot": "3*5=15.", "answer": "15"},
            {"id": "2", "question": "What is 10-3?", "cot": "10-3=7.", "answer": "7"},
        ]

    def _tok(self):
        from models.latent_lm import add_special_tokens_to_tokenizer
        tok = GPT2Tokenizer.from_pretrained("gpt2")
        tok.pad_token = tok.eos_token
        add_special_tokens_to_tokenizer(tok)
        return tok

    def test_stage1_item_keys(self):
        from datasets.reasoning_dataset import Stage1Dataset
        tok = self._tok()
        ds  = Stage1Dataset(self._records(), tok, max_length=64)
        item = ds[0]
        assert set(item.keys()) == {"input_ids", "attention_mask", "labels"}

    def test_stage1_labels_masked(self):
        """Positions before <|end-latent|> must be -100."""
        from datasets.reasoning_dataset import Stage1Dataset, IGNORE_INDEX
        from models.latent_lm import END_LATENT
        tok = self._tok()
        ds  = Stage1Dataset(self._records(), tok, max_length=64)
        item = ds[0]
        end_id = tok.convert_tokens_to_ids(END_LATENT)
        ids    = item["input_ids"].tolist()
        labels = item["labels"].tolist()
        end_pos = ids.index(end_id)
        # Everything up to and including end_latent should be masked
        for lab in labels[: end_pos + 1]:
            assert lab == IGNORE_INDEX

    def test_stage3_no_visual_target(self):
        from datasets.reasoning_dataset import Stage3Dataset
        tok = self._tok()
        ds  = Stage3Dataset(self._records(), tok, max_length=64)
        item = ds[0]
        assert "visual_target" not in item

    def test_stage2_loads_target(self, tmp_path):
        from datasets.reasoning_dataset import Stage2Dataset
        tok = self._tok()
        # Create dummy .pt target files
        for rec in self._records():
            torch.save(torch.randn(64), tmp_path / f"{rec['id'].zfill(8)}.pt")

        recs = [dict(r, stem=r["id"].zfill(8)) for r in self._records()]
        ds   = Stage2Dataset(recs, tok, target_dir=tmp_path, max_length=64)
        item = ds[0]
        assert "visual_target" in item
        assert item["visual_target"].shape == (64,)

    def test_collate_pads(self):
        from datasets.reasoning_dataset import Stage3Dataset, collate_fn
        tok  = self._tok()
        ds   = Stage3Dataset(self._records(), tok, max_length=64)
        batch = collate_fn([ds[0], ds[1]], pad_token_id=tok.pad_token_id)
        B, T = batch["input_ids"].shape
        assert B == 2
        # Both sequences padded to same length
        assert batch["attention_mask"].shape == (B, T)
        assert batch["labels"].shape == (B, T)


# ===========================================================================
# 4. OneLatentModel forward — all three stages
# ===========================================================================

class TestOneLatentModel:
    def _batch(self, tok, stage: int, B: int = 2):
        from datasets.reasoning_dataset import Stage1Dataset, Stage3Dataset, collate_fn
        records = [
            {"id": str(i), "question": f"What is {i}+{i}?",
             "cot": f"{i}+{i}={2*i}.", "answer": str(2 * i)}
            for i in range(1, B + 1)
        ]
        if stage == 1:
            ds = Stage1Dataset(records, tok, max_length=64)
        else:
            ds = Stage3Dataset(records, tok, max_length=64)
        return collate_fn([ds[i] for i in range(B)], pad_token_id=tok.pad_token_id)

    def test_stage1_forward(self):
        model, tok = _make_tiny_model()
        batch = self._batch(tok, stage=1)
        out = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            stage=1,
        )
        assert out.loss is not None
        assert out.loss_mse is None
        assert out.logits.ndim == 3

    def test_stage2_forward_with_mse(self):
        model, tok = _make_tiny_model()
        batch = self._batch(tok, stage=2)
        D     = model.model.config.n_embd
        targets = torch.randn(batch["input_ids"].shape[0], D)

        out = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            visual_targets=targets,
            stage=2,
        )
        assert out.loss is not None
        assert out.loss_mse is not None
        assert out.loss_ntp is not None
        # Total loss = NTP + lambda * MSE
        expected = out.loss_ntp + model.lambda_mse * out.loss_mse
        assert torch.allclose(out.loss, expected, atol=1e-5)

    def test_stage2_forward_without_targets(self):
        """Stage 2 without visual_targets should still run (MSE = None)."""
        model, tok = _make_tiny_model()
        batch = self._batch(tok, stage=2)
        out = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            visual_targets=None,
            stage=2,
        )
        assert out.loss_mse is None

    def test_stage3_forward(self):
        model, tok = _make_tiny_model()
        batch = self._batch(tok, stage=3)
        out = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            stage=3,
        )
        assert out.loss is not None
        assert out.loss_mse is None

    def test_backward_stage2(self):
        """Gradients must flow through the full Stage 2 loss."""
        model, tok = _make_tiny_model()
        model.train()
        batch = self._batch(tok, stage=2)
        D       = model.model.config.n_embd
        targets = torch.randn(batch["input_ids"].shape[0], D)

        out = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            visual_targets=targets,
            stage=2,
        )
        out.loss.backward()

        # At least one parameter should have a non-None gradient
        grad_found = any(
            p.grad is not None
            for p in model.model.parameters()
            if p.requires_grad
        )
        assert grad_found, "No gradients found after backward()"


# ===========================================================================
# 5. Generation (inference)
# ===========================================================================

class TestGeneration:
    def test_generate_returns_tokens(self):
        from datasets.reasoning_dataset import InferenceDataset, collate_fn
        model, tok = _make_tiny_model()
        records = [{"question": "What is 2+2?", "answer": "4"}]
        ds   = InferenceDataset(records, tok, max_length=32)
        batch = collate_fn([ds[0]], pad_token_id=tok.pad_token_id)

        with torch.no_grad():
            out = model.generate(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                max_new_tokens=8,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        # Should return a tensor of generated token ids
        assert isinstance(out, torch.Tensor)
        assert out.ndim == 2
        assert out.shape[1] <= 8


# ===========================================================================
# 6. OTC metric
# ===========================================================================

class TestOTC:
    def test_basic(self):
        from eval.evaluate import compute_otc
        assert compute_otc(80.0, 10.0) == pytest.approx(8.0)

    def test_zero_denom(self):
        from eval.evaluate import compute_otc
        assert compute_otc(80.0, 0.0) == 0.0

    def test_answer_extraction_gsm8k(self):
        from eval.evaluate import extract_gsm8k
        assert extract_gsm8k("So the answer is ### 42") == "42"
        assert extract_gsm8k("The total cost is $3,500") == "3500"

    def test_answer_extraction_prontoqa(self):
        from eval.evaluate import extract_prontoqa
        result = extract_prontoqa("We know that cats are mammals. True.")
        assert result == "true"


# ===========================================================================
# 7. Toy data generation
# ===========================================================================

class TestToyData:
    def test_generates_jsonl(self, tmp_path):
        from data_prep.make_toy_data import generate
        generate(tmp_path, n_train=10, n_val=5, n_test=5)
        for split in ("train", "val", "test"):
            path = tmp_path / f"{split}.jsonl"
            assert path.exists()
            records = [json.loads(l) for l in path.read_text().splitlines()]
            assert len(records) > 0
            for rec in records:
                for key in ("id", "question", "cot", "answer"):
                    assert key in rec

    def test_answer_is_correct(self):
        """The generated answer must match the arithmetic result."""
        from data_prep.make_toy_data import generate
        import tempfile, re
        with tempfile.TemporaryDirectory() as d:
            generate(d, n_train=50, n_val=0, n_test=0)
            records = [
                json.loads(l)
                for l in Path(d, "train.jsonl").read_text().splitlines()
            ]
        for rec in records:
            q = rec["question"]
            a = int(rec["answer"])
            nums = list(map(int, re.findall(r"\d+", q)))
            if "+" in q:   assert nums[0] + nums[1] == a
            elif "-" in q: assert nums[0] - nums[1] == a
            elif "*" in q: assert nums[0] * nums[1] == a


# ===========================================================================
# Entry point for direct execution
# ===========================================================================

if __name__ == "__main__":
    import pytest as _pytest
    _pytest.main([__file__, "-v", "--tb=short"])
