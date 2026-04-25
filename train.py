"""
Main training entry point for OneLatent.

Supports all three stages via the --stage flag.

Single-GPU:
    python train.py --config configs/stage1.yaml

Multi-GPU (8 GPUs, as in the paper):
    torchrun --nproc_per_node=8 train.py --config configs/stage2.yaml
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import torch
import yaml

from datasets.reasoning_dataset import make_dataset
from models.latent_lm import build_onelatent_model
from training.trainer import Trainer, TrainerConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# DDP initialisation
# ---------------------------------------------------------------------------

def setup_ddp() -> tuple[int, int]:
    """Initialise DDP if torchrun is used.  Returns (local_rank, world_size)."""
    local_rank  = int(os.environ.get("LOCAL_RANK", -1))
    world_size  = int(os.environ.get("WORLD_SIZE", 1))
    if world_size > 1:
        torch.distributed.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        logger.info(f"DDP initialised: rank={local_rank}, world_size={world_size}")
    return local_rank, world_size


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train OneLatent (any stage).")
    parser.add_argument("--config", required=True, help="YAML config file.")
    # Optionally override individual config values via CLI
    parser.add_argument("--stage",       type=int, default=None)
    parser.add_argument("--model",       default=None, help="Model name or path.")
    parser.add_argument("--output_dir",  default=None)
    parser.add_argument("--epochs",      type=int, default=None)
    parser.add_argument("--lr",          type=float, default=None)
    parser.add_argument("--batch_size",  type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)

    # CLI overrides
    if args.stage is not None:      cfg["stage"]      = args.stage
    if args.model is not None:      cfg["model"]      = args.model
    if args.output_dir is not None: cfg["output_dir"] = args.output_dir
    if args.epochs is not None:     cfg["epochs"]     = args.epochs
    if args.lr is not None:         cfg["lr"]         = args.lr
    if args.batch_size is not None: cfg["batch_size"] = args.batch_size

    local_rank, world_size = setup_ddp()
    cfg["local_rank"] = local_rank
    cfg["world_size"] = world_size

    stage       = cfg["stage"]
    model_path  = cfg["model"]
    target_dir  = cfg.get("target_dir")

    # ---- Build model & tokenizer ----
    logger.info(f"Loading model: {model_path}")
    model, tokenizer = build_onelatent_model(
        model_name_or_path=model_path,
        lambda_mse=cfg.get("lambda_mse", 1.0),
        torch_dtype=torch.bfloat16,
        device_map=None,    # We handle device placement in Trainer
        attn_implementation=cfg.get("attn_implementation", "eager"),
    )

    # ---- Datasets ----
    logger.info(f"Loading Stage {stage} datasets …")
    train_ds = make_dataset(
        jsonl_path=cfg["train_data"],
        tokenizer=tokenizer,
        stage=stage,
        target_dir=target_dir,
        max_length=cfg.get("max_length", 512),
    )
    val_ds = None
    if cfg.get("val_data"):
        val_ds = make_dataset(
            jsonl_path=cfg["val_data"],
            tokenizer=tokenizer,
            stage=stage,
            target_dir=target_dir,
            max_length=cfg.get("max_length", 512),
        )

    logger.info(f"Train size: {len(train_ds)}" +
                (f"  Val size: {len(val_ds)}" if val_ds else ""))

    # ---- Trainer config ----
    trainer_cfg = TrainerConfig(
        stage=stage,
        epochs=cfg.get("epochs", 15),
        lr=cfg.get("lr", 2e-5),
        weight_decay=cfg.get("weight_decay", 0.01),
        warmup_ratio=cfg.get("warmup_ratio", 0.05),
        grad_clip=cfg.get("grad_clip", 1.0),
        grad_accumulation=cfg.get("grad_accumulation", 1),
        batch_size=cfg.get("batch_size", 1),
        max_length=cfg.get("max_length", 512),
        num_workers=cfg.get("num_workers", 4),
        output_dir=cfg.get("output_dir", "checkpoints"),
        log_interval=cfg.get("log_interval", 50),
        eval_interval=cfg.get("eval_interval", 1),
        save_interval=cfg.get("save_interval", 1),
        resume_from=cfg.get("resume_from"),
        local_rank=local_rank,
        world_size=world_size,
        use_tensorboard=cfg.get("use_tensorboard", True),
        run_name=cfg.get("run_name", f"stage{stage}"),
        lambda_mse=cfg.get("lambda_mse", 1.0),
    )

    trainer = Trainer(model, train_ds, val_ds, trainer_cfg)
    trainer.train()

    if local_rank <= 0:
        logger.info(f"Stage {stage} training complete.")


if __name__ == "__main__":
    main()
