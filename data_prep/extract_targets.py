"""
Offline hidden-state target extraction (Section 3.4 of the OneLatent paper).

For every CoT sample we:
  1. Load the pre-rendered PNG image from disk.
  2. Pass it through the frozen vision encoder + projector to obtain
     ``v ∈ R^d`` (Eq. 5).
  3. Store ``v`` as a ``.pt`` file alongside the PNG.

This script is designed to run once before training Stage 2.

Example:
    python -m data_prep.extract_targets \
        --image_dir  data/gsm8k/images \
        --output_dir data/gsm8k/targets \
        --llm_hidden_dim 2048 \
        --batch_size 64 \
        --device cuda
"""

import argparse
import json
import os
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from models.vision_projector import VisionTargetExtractor


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _collect_images(image_dir: Path) -> list[Path]:
    return sorted(image_dir.glob("*.png"))


def _batch(lst: list, n: int):
    for i in range(0, len(lst), n):
        yield lst[i : i + n]


# ---------------------------------------------------------------------------
# Main extraction logic
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_targets(
    image_dir: str | Path,
    output_dir: str | Path,
    llm_hidden_dim: int = 2048,
    encoder_type: str = "clip_l",
    batch_size: int = 64,
    device: str = "cuda",
    overwrite: bool = False,
    projector_ckpt: str | None = None,
) -> dict[str, Path]:
    """
    Extract and save visual hidden-state targets for all PNG images in
    *image_dir*.

    Args:
        image_dir:        Directory containing ``*.png`` CoT images.
        output_dir:       Directory where ``*.pt`` target files are saved.
        llm_hidden_dim:   Hidden dimension of the target LLM.
        encoder_type:     ``"clip_l"`` or ``"dual"``.
        batch_size:       Number of images per batch.
        device:           Torch device string.
        overwrite:        Re-extract even if ``.pt`` already exists.
        projector_ckpt:   Optional path to a saved projector ``state_dict``.

    Returns:
        Mapping from image stem → saved ``.pt`` path.
    """
    image_dir  = Path(image_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    # Build encoder + projector
    extractor = VisionTargetExtractor(
        llm_hidden_dim=llm_hidden_dim,
        encoder_type=encoder_type,
    ).to(dev)

    if projector_ckpt is not None:
        state = torch.load(projector_ckpt, map_location=dev)
        extractor.projector.load_state_dict(state)
        print(f"[extract_targets] Loaded projector weights from {projector_ckpt}")

    extractor.eval()

    image_paths = _collect_images(image_dir)
    if not image_paths:
        raise FileNotFoundError(f"No PNG images found in {image_dir}")

    stem2path: dict[str, Path] = {}

    for paths_batch in tqdm(
        list(_batch(image_paths, batch_size)),
        desc="Extracting targets",
        unit="batch",
    ):
        to_process = []
        for p in paths_batch:
            out_p = output_dir / (p.stem + ".pt")
            stem2path[p.stem] = out_p
            if not out_p.exists() or overwrite:
                to_process.append(p)

        if not to_process:
            continue

        # Load and preprocess images
        pil_images = [Image.open(p).convert("RGB") for p in to_process]
        pixel_values = extractor.encoder.preprocess(pil_images).to(dev)

        # Extract targets
        if encoder_type == "dual":
            pv_b, pv_l = extractor.encoder.preprocess(pil_images)
            pv_b, pv_l = pv_b.to(dev), pv_l.to(dev)
            targets = extractor(pv_l, pixel_values_b=pv_b)   # (B, D)
        else:
            targets = extractor(pixel_values)                  # (B, D)

        # Save individual .pt files
        for path, vec in zip(to_process, targets.cpu()):
            out_p = output_dir / (path.stem + ".pt")
            torch.save(vec, out_p)

    print(f"[extract_targets] Saved {len(stem2path)} target vectors → {output_dir}")
    return stem2path


# ---------------------------------------------------------------------------
# Build an index JSONL  (stem → relative_path)
# ---------------------------------------------------------------------------

def build_index(
    image_dir: str | Path,
    target_dir: str | Path,
    index_path: str | Path,
) -> None:
    """
    Write a JSONL file mapping each sample stem to its image and target paths.
    Useful for the training dataloader.
    """
    image_dir  = Path(image_dir)
    target_dir = Path(target_dir)
    index_path = Path(index_path)

    records = []
    for img_p in sorted(image_dir.glob("*.png")):
        tgt_p = target_dir / (img_p.stem + ".pt")
        if tgt_p.exists():
            records.append({
                "stem":   img_p.stem,
                "image":  str(img_p),
                "target": str(tgt_p),
            })

    with open(index_path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    print(f"[build_index] Wrote {len(records)} entries → {index_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract visual hidden-state targets from rendered CoT images."
    )
    parser.add_argument("--image_dir",      required=True)
    parser.add_argument("--output_dir",     required=True)
    parser.add_argument("--llm_hidden_dim", type=int, default=2048)
    parser.add_argument("--encoder_type",   default="clip_l",
                        choices=["clip_l", "dual"])
    parser.add_argument("--batch_size",     type=int, default=64)
    parser.add_argument("--device",         default="cuda")
    parser.add_argument("--overwrite",      action="store_true")
    parser.add_argument("--projector_ckpt", default=None)
    parser.add_argument("--build_index",    action="store_true",
                        help="Also write a JSONL index file.")
    parser.add_argument("--index_path",     default=None)
    args = parser.parse_args()

    extract_targets(
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        llm_hidden_dim=args.llm_hidden_dim,
        encoder_type=args.encoder_type,
        batch_size=args.batch_size,
        device=args.device,
        overwrite=args.overwrite,
        projector_ckpt=args.projector_ckpt,
    )

    if args.build_index:
        idx_path = args.index_path or str(Path(args.output_dir) / "index.jsonl")
        build_index(args.image_dir, args.output_dir, idx_path)
