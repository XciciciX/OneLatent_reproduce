"""
Vision encoder + linear projector for OneLatent.

The paper uses a frozen DeepSeek-OCR vision encoder (SAM-ViT-B + CLIP-L
concatenated, projected to the LLM hidden dimension).  Because DeepSeek-OCR
is not publicly available as a stand-alone component, this module provides
two concrete alternatives:

1. ``CLIPVisionEncoder``  – uses openai/clip-vit-large-patch14 via
   HuggingFace transformers (single encoder; close to the CLIP-L component
   of the original).

2. ``DualVisionEncoder``  – concatenates a SAM-style ViT-B encoder with
   CLIP-ViT-L/14, matching the paper's architecture more closely.

Both are frozen at all times (``requires_grad = False``).  Only the
``VisionProjector`` (a 2-layer MLP) is trainable.

Usage (offline target extraction):
    encoder  = CLIPVisionEncoder()
    projector = VisionProjector(encoder.output_dim, llm_hidden_dim)
    ...
    with torch.no_grad():
        visual_emb = encoder(pixel_values)          # (B, D_enc)
        target_vec = projector(visual_emb)           # (B, D_llm)
"""

import torch
import torch.nn as nn
from transformers import CLIPVisionModel, CLIPImageProcessor


# ---------------------------------------------------------------------------
# CLIP-L vision encoder (single)
# ---------------------------------------------------------------------------

class CLIPVisionEncoder(nn.Module):
    """
    Wraps ``openai/clip-vit-large-patch14`` and returns the pooled
    CLS-token embedding.

    The encoder is always frozen.  ``output_dim`` is 1024 for ViT-L/14.
    """

    MODEL_ID = "openai/clip-vit-large-patch14"

    def __init__(self, model_id: str = MODEL_ID):
        super().__init__()
        self.processor = CLIPImageProcessor.from_pretrained(model_id)
        self.model = CLIPVisionModel.from_pretrained(model_id)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @property
    def output_dim(self) -> int:
        return self.model.config.hidden_size  # 1024 for ViT-L/14

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pixel_values: (B, 3, H, W) preprocessed tensor.
        Returns:
            pooled: (B, D_enc)  — CLS token representation.
        """
        out = self.model(pixel_values=pixel_values)
        return out.pooler_output  # (B, D_enc)

    def preprocess(self, images) -> torch.Tensor:
        """Preprocess raw PIL images to pixel_values tensor."""
        return self.processor(images=images, return_tensors="pt").pixel_values


# ---------------------------------------------------------------------------
# Dual encoder: ViT-B (SAM-style) + CLIP-L  →  concat
# ---------------------------------------------------------------------------

class DualVisionEncoder(nn.Module):
    """
    Concatenates a CLIP-ViT-B/16 (SAM-style) and CLIP-ViT-L/14 encoder,
    mirroring the SAM-ViT-B + CLIP-L design described in the paper.

    ``output_dim`` = 768 + 1024 = 1792.
    """

    CLIP_B_ID = "openai/clip-vit-base-patch16"
    CLIP_L_ID = "openai/clip-vit-large-patch14"

    def __init__(
        self,
        clip_b_id: str = CLIP_B_ID,
        clip_l_id: str = CLIP_L_ID,
    ):
        super().__init__()
        self.proc_b = CLIPImageProcessor.from_pretrained(clip_b_id)
        self.enc_b  = CLIPVisionModel.from_pretrained(clip_b_id)
        self.proc_l = CLIPImageProcessor.from_pretrained(clip_l_id)
        self.enc_l  = CLIPVisionModel.from_pretrained(clip_l_id)

        for model in (self.enc_b, self.enc_l):
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)

    @property
    def output_dim(self) -> int:
        return (self.enc_b.config.hidden_size +
                self.enc_l.config.hidden_size)  # 768 + 1024

    @torch.no_grad()
    def forward(
        self,
        pixel_values_b: torch.Tensor,
        pixel_values_l: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            pixel_values_b: (B, 3, 224, 224) for ViT-B/16
            pixel_values_l: (B, 3, 224, 224) for ViT-L/14
        Returns:
            concat: (B, D_b + D_l)
        """
        h_b = self.enc_b(pixel_values=pixel_values_b).pooler_output
        h_l = self.enc_l(pixel_values=pixel_values_l).pooler_output
        return torch.cat([h_b, h_l], dim=-1)

    def preprocess(self, images):
        pv_b = self.proc_b(images=images, return_tensors="pt").pixel_values
        pv_l = self.proc_l(images=images, return_tensors="pt").pixel_values
        return pv_b, pv_l


# ---------------------------------------------------------------------------
# Vision Projector  (trainable)
# ---------------------------------------------------------------------------

class VisionProjector(nn.Module):
    """
    Two-layer MLP that projects the vision encoder output to the LLM hidden
    dimension.  This is the only trainable component of the vision pipeline.

    Architecture:  Linear → GELU → Linear → LayerNorm

    The output vector is used as the MSE supervision target (``v`` in Eq. 5).
    """

    def __init__(self, vision_dim: int, llm_hidden_dim: int):
        super().__init__()
        mid = (vision_dim + llm_hidden_dim) // 2
        self.net = nn.Sequential(
            nn.Linear(vision_dim, mid),
            nn.GELU(),
            nn.Linear(mid, llm_hidden_dim),
            nn.LayerNorm(llm_hidden_dim),
        )

    def forward(self, vision_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            vision_features: (B, vision_dim)
        Returns:
            projected: (B, llm_hidden_dim)
        """
        return self.net(vision_features)


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------

class VisionTargetExtractor(nn.Module):
    """
    End-to-end module that wraps encoder + projector and returns the target
    supervision vector ``v ∈ R^d`` (Eq. 5 of the paper).

    During the offline data-preparation stage, this module is run once per
    CoT sample to pre-compute and cache the target vectors.

    Args:
        llm_hidden_dim: Hidden dimension of the LLM (e.g. 2048 for Qwen2-1.5B).
        encoder_type:   ``"clip_l"`` (default) or ``"dual"``.
    """

    def __init__(
        self,
        llm_hidden_dim: int,
        encoder_type: str = "clip_l",
    ):
        super().__init__()
        if encoder_type == "dual":
            self.encoder = DualVisionEncoder()
        else:
            self.encoder = CLIPVisionEncoder()

        self.projector = VisionProjector(
            vision_dim=self.encoder.output_dim,
            llm_hidden_dim=llm_hidden_dim,
        )
        self.encoder_type = encoder_type

    def forward(self, pixel_values, pixel_values_b=None) -> torch.Tensor:
        """
        For ``"clip_l"``:   ``pixel_values`` is the single CLIP-L input.
        For ``"dual"``:     ``pixel_values`` is CLIP-L and
                            ``pixel_values_b`` is CLIP-B (SAM-style).

        Returns:
            target: (B, llm_hidden_dim)
        """
        if self.encoder_type == "dual":
            assert pixel_values_b is not None, \
                "DualVisionEncoder requires pixel_values_b"
            vision_feat = self.encoder(pixel_values_b, pixel_values)
        else:
            vision_feat = self.encoder(pixel_values)
        return self.projector(vision_feat)
