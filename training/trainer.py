"""
Three-stage trainer for OneLatent (Section 3.5 of the paper).

Supports:
  - Single-GPU and multi-GPU (DDP via torchrun)
  - Gradient accumulation
  - Checkpointing after each epoch
  - TensorBoard / stdout logging
  - Resuming from a checkpoint

Usage:
    from training.trainer import Trainer, TrainerConfig
    cfg = TrainerConfig(stage=2, epochs=15, lr=2e-5, ...)
    trainer = Trainer(model, train_dataset, val_dataset, cfg)
    trainer.train()
"""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW

from torch.utils.data import DataLoader, Dataset, DistributedSampler
try:
    from torch.utils.tensorboard import SummaryWriter
except ModuleNotFoundError:
    SummaryWriter = None  # type: ignore[assignment,misc]

from datasets.reasoning_dataset import collate_fn
from models.latent_lm import OneLatentModel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class TrainerConfig:
    # Training stage (1 | 2 | 3)
    stage: int = 1

    # Optimisation
    epochs:              int   = 15
    lr:                  float = 2e-5
    weight_decay:        float = 0.01
    warmup_ratio:        float = 0.05
    grad_clip:           float = 1.0
    grad_accumulation:   int   = 1

    # Data
    batch_size:          int   = 1        # per GPU (paper uses 1)
    max_length:          int   = 512
    num_workers:         int   = 4
    pin_memory:          bool  = True

    # I/O
    output_dir:          str   = "checkpoints"
    log_interval:        int   = 50       # steps
    eval_interval:       int   = 1        # epochs
    save_interval:       int   = 1        # epochs
    resume_from:         Optional[str] = None

    # Distributed
    local_rank:          int   = -1
    world_size:          int   = 1

    # Logging
    use_tensorboard:     bool  = True
    run_name:            str   = "onelatent"

    # Lambda for MSE loss (Stage 2)
    lambda_mse:          float = 1.0


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    """
    Three-stage trainer for :class:`~models.latent_lm.OneLatentModel`.

    Args:
        model:          An ``OneLatentModel`` instance (unwrapped, single GPU
                        or pre-placed on the primary device).
        train_dataset:  Dataset for training.
        val_dataset:    Dataset for validation (may be None).
        config:         :class:`TrainerConfig`.
    """

    def __init__(
        self,
        model:          OneLatentModel,
        train_dataset:  Dataset,
        val_dataset:    Optional[Dataset],
        config:         TrainerConfig,
    ):
        self.cfg     = config
        self.stage   = config.stage
        self.is_ddp  = config.world_size > 1

        # Device
        if config.local_rank >= 0:
            self.device = torch.device(f"cuda:{config.local_rank}")
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Model
        self.raw_model = model.to(self.device)
        if self.is_ddp:
            self.model = DDP(
                self.raw_model,
                device_ids=[config.local_rank],
                find_unused_parameters=True,
            )
        else:
            self.model = self.raw_model

        pad_id = model.tokenizer.pad_token_id or 0

        # Data loaders
        train_sampler = (
            DistributedSampler(train_dataset, shuffle=True)
            if self.is_ddp else None
        )
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=config.num_workers,
            pin_memory=config.pin_memory,
            collate_fn=lambda b: collate_fn(b, pad_token_id=pad_id),
        )
        self.val_loader = None
        if val_dataset is not None:
            self.val_loader = DataLoader(
                val_dataset,
                batch_size=config.batch_size * 2,
                shuffle=False,
                num_workers=config.num_workers,
                pin_memory=config.pin_memory,
                collate_fn=lambda b: collate_fn(b, pad_token_id=pad_id),
            )

        # Optimiser & scheduler
        total_steps = (
            len(self.train_loader) * config.epochs
            // config.grad_accumulation
        )
        warmup_steps = int(total_steps * config.warmup_ratio)

        self.optimizer = AdamW(
            [p for p in self.raw_model.parameters() if p.requires_grad],
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
        self.scheduler = _get_cosine_schedule_with_warmup(
            self.optimizer, warmup_steps, total_steps
        )

        # Output dir & logging
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.writer = None
        if config.use_tensorboard and self._is_main() and SummaryWriter is not None:
            self.writer = SummaryWriter(
                log_dir=str(self.output_dir / "tb" / config.run_name)
            )

        self.global_step = 0
        self.start_epoch = 0
        if config.resume_from:
            self._load_checkpoint(config.resume_from)

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def train(self) -> None:
        logger.info(
            f"Starting Stage {self.stage} training  |  "
            f"epochs={self.cfg.epochs}  lr={self.cfg.lr}"
        )
        for epoch in range(self.start_epoch, self.cfg.epochs):
            if self.is_ddp:
                self.train_loader.sampler.set_epoch(epoch)

            train_metrics = self._train_epoch(epoch)

            val_metrics: dict = {}
            if self.val_loader and (epoch + 1) % self.cfg.eval_interval == 0:
                val_metrics = self._eval_epoch(epoch)

            if self._is_main() and (epoch + 1) % self.cfg.save_interval == 0:
                self._save_checkpoint(epoch, {**train_metrics, **val_metrics})

            if self._is_main():
                info = {
                    "epoch": epoch + 1,
                    **train_metrics,
                    **{f"val_{k}": v for k, v in val_metrics.items()},
                }
                logger.info(json.dumps(info))

        if self.writer:
            self.writer.close()

    # ------------------------------------------------------------------
    # Single epoch
    # ------------------------------------------------------------------

    def _train_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        total_loss = total_ntp = total_mse = 0.0
        n_steps = 0

        self.optimizer.zero_grad()

        for step, batch in enumerate(self.train_loader):
            batch = {
                k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }

            out = self.raw_model.forward(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                visual_targets=batch.get("visual_targets"),
                stage=self.stage,
            )

            loss = out.loss / self.cfg.grad_accumulation
            loss.backward()

            # Accumulate metrics
            total_loss += out.loss.item()
            if out.loss_ntp is not None:
                total_ntp += out.loss_ntp.item()
            if out.loss_mse is not None:
                total_mse += out.loss_mse.item()
            n_steps += 1

            if (step + 1) % self.cfg.grad_accumulation == 0:
                torch.nn.utils.clip_grad_norm_(
                    self.raw_model.parameters(), self.cfg.grad_clip
                )
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                self.global_step += 1

                if self._is_main() and self.global_step % self.cfg.log_interval == 0:
                    avg_loss = total_loss / n_steps
                    lr_now = self.scheduler.get_last_lr()[0]
                    log_msg = (
                        f"[epoch {epoch+1}  step {self.global_step}]  "
                        f"loss={avg_loss:.4f}  "
                        f"ntp={total_ntp/n_steps:.4f}  "
                    )
                    if self.stage == 2:
                        log_msg += f"mse={total_mse/n_steps:.4f}  "
                    log_msg += f"lr={lr_now:.2e}"
                    logger.info(log_msg)

                    if self.writer:
                        self.writer.add_scalar("train/loss",    avg_loss,            self.global_step)
                        self.writer.add_scalar("train/loss_ntp", total_ntp / n_steps, self.global_step)
                        if self.stage == 2:
                            self.writer.add_scalar("train/loss_mse", total_mse / n_steps, self.global_step)
                        self.writer.add_scalar("train/lr", lr_now, self.global_step)

        return {
            "loss":     total_loss / max(n_steps, 1),
            "loss_ntp": total_ntp  / max(n_steps, 1),
            "loss_mse": total_mse  / max(n_steps, 1),
        }

    # ------------------------------------------------------------------
    # Validation pass
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _eval_epoch(self, epoch: int) -> dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        n_steps = 0

        for batch in self.val_loader:
            batch = {
                k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            out = self.raw_model.forward(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                visual_targets=batch.get("visual_targets"),
                stage=self.stage,
            )
            if out.loss is not None:
                total_loss += out.loss.item()
            n_steps += 1

        avg = total_loss / max(n_steps, 1)
        if self.writer:
            self.writer.add_scalar("val/loss", avg, self.global_step)
        return {"loss": avg}

    # ------------------------------------------------------------------
    # Checkpoint helpers
    # ------------------------------------------------------------------

    def _save_checkpoint(self, epoch: int, metrics: dict) -> None:
        ckpt_dir = self.output_dir / f"stage{self.stage}_epoch{epoch+1:03d}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        # Save model weights
        self.raw_model.model.save_pretrained(str(ckpt_dir))
        self.raw_model.tokenizer.save_pretrained(str(ckpt_dir))

        # Save optimiser + scheduler state
        torch.save(
            {
                "epoch":          epoch + 1,
                "global_step":    self.global_step,
                "optimizer":      self.optimizer.state_dict(),
                "scheduler":      self.scheduler.state_dict(),
                "metrics":        metrics,
            },
            ckpt_dir / "trainer_state.pt",
        )
        logger.info(f"Checkpoint saved → {ckpt_dir}")

    def _load_checkpoint(self, path: str) -> None:
        state = torch.load(path, map_location=self.device)
        self.start_epoch  = state["epoch"]
        self.global_step  = state["global_step"]
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        logger.info(
            f"Resumed from {path}  "
            f"(epoch {self.start_epoch}, step {self.global_step})"
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _is_main(self) -> bool:
        return not self.is_ddp or dist.get_rank() == 0


# ---------------------------------------------------------------------------
# Learning-rate schedule: linear warmup + cosine decay
# ---------------------------------------------------------------------------

def _get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps):
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / max(1, warmup_steps)
        progress = float(current_step - warmup_steps) / max(
            1, total_steps - warmup_steps
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    from torch.optim.lr_scheduler import LambdaLR
    return LambdaLR(optimizer, lr_lambda)
