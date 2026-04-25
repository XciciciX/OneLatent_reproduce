"""
OneLatent model – core implementation.

Architecture (Section 3.2 of the paper)
----------------------------------------
Given the input sequence:

    [BOS, q, <|begin-latent|>, <|latent|>, <|end-latent|>, a, EOS]

the *continuous filling* rule says:

    e_ℓ  ←  h_{ℓ-1}                          (Eq. 2, overwrite embedding)
    h_ℓ   =  f_θ(e_{≤ℓ})                       (standard transformer forward)

where ℓ is the position of <|latent|> and ℓ-1 is <|begin-latent|>.

Concretely, before the full forward pass:
  1. Run a **prefix pass** over [BOS, q, <|begin-latent|>] to obtain
     h_{begin-latent} from the model's last hidden layer.
  2. Replace the word-embedding of <|latent|> with h_{begin-latent}.
  3. Run the **full pass** over the whole sequence with modified embeddings.

Gradients flow through the full pass (Step 3) and through the model weights
shared between both passes.  The prefix pass hidden state is detached to
avoid the expensive second-order gradient graph while still providing a
meaningful supervision target.

Three-stage losses (Section 3.5)
---------------------------------
Stage 1  –  NTP on CoT + answer tokens (standard SFT, no latent).
Stage 2  –  NTP on answer tokens  +  λ·MSE(h_begin_latent, v).
Stage 3  –  NTP on answer tokens  (no MSE, latent token present).

Special tokens added to the tokenizer
---------------------------------------
  <|begin-latent|>   marks the start of the latent window
  <|latent|>         the single latent slot (N = 1)
  <|end-latent|>     marks the end of the latent window
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

# Special token strings (must match the tokenizer additions)
BEGIN_LATENT = "<|begin-latent|>"
LATENT_TOKEN = "<|latent|>"
END_LATENT   = "<|end-latent|>"
SPECIAL_TOKENS = [BEGIN_LATENT, LATENT_TOKEN, END_LATENT]


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------

@dataclass
class OneLatentOutput:
    loss:            Optional[torch.Tensor]  # Total loss (NTP [+ MSE])
    loss_ntp:        Optional[torch.Tensor]  # Cross-entropy loss
    loss_mse:        Optional[torch.Tensor]  # MSE alignment loss
    logits:          torch.Tensor            # (B, T, V) next-token logits
    hidden_begin_latent: Optional[torch.Tensor]  # (B, D) for debugging


# ---------------------------------------------------------------------------
# Helper: locate special token positions in a batch
# ---------------------------------------------------------------------------

def _find_token_pos(
    input_ids: torch.Tensor,
    token_id: int,
) -> torch.Tensor:
    """
    Returns a (B,) tensor with the position of *token_id* in each sequence.
    Raises ValueError if the token is not found in any row.
    """
    mask = (input_ids == token_id)
    if not mask.any():
        raise ValueError(f"Token id {token_id} not found in input_ids.")
    # Take the first occurrence per row
    positions = mask.float().argmax(dim=1)
    return positions  # (B,)


# ---------------------------------------------------------------------------
# OneLatentModel
# ---------------------------------------------------------------------------

class OneLatentModel(nn.Module):
    """
    Wraps any HuggingFace ``CausalLM`` with the OneLatent latent-filling
    mechanism and the three-stage loss functions.

    Args:
        base_model:         A pre-loaded HuggingFace ``AutoModelForCausalLM``.
        tokenizer:          Matching tokenizer (already extended with special
                            tokens via :func:`add_special_tokens_to_tokenizer`).
        lambda_mse:         Weight of the MSE alignment loss in Stage 2.
    """

    def __init__(
        self,
        base_model: PreTrainedModel,
        tokenizer,
        lambda_mse: float = 1.0,
    ):
        super().__init__()
        self.model       = base_model
        self.tokenizer   = tokenizer
        self.lambda_mse  = lambda_mse

        # Cache special token ids
        self.begin_latent_id = tokenizer.convert_tokens_to_ids(BEGIN_LATENT)
        self.latent_id       = tokenizer.convert_tokens_to_ids(LATENT_TOKEN)
        self.end_latent_id   = tokenizer.convert_tokens_to_ids(END_LATENT)

        assert self.begin_latent_id != tokenizer.unk_token_id, \
            f"{BEGIN_LATENT} not in tokenizer vocabulary."
        assert self.latent_id != tokenizer.unk_token_id, \
            f"{LATENT_TOKEN} not in tokenizer vocabulary."
        assert self.end_latent_id != tokenizer.unk_token_id, \
            f"{END_LATENT} not in tokenizer vocabulary."

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_embed_layer(self) -> nn.Embedding:
        """Retrieve the token embedding layer from the base model.

        get_input_embeddings() is defined on every HuggingFace PreTrainedModel
        and works across GPT-2, LLaMA, Qwen2, Mistral, DeepSeek, etc.
        """
        return self.model.get_input_embeddings()

    def _prefix_hidden_state(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        begin_latent_pos: torch.Tensor,
    ) -> torch.Tensor:
        """
        Run a prefix forward pass to get h_{begin-latent} for each sample.

        We pass the full sequence but mask out positions after begin-latent
        using a causal mask so the model only attends to the prefix.

        Returns:
            h: (B, D)  — hidden state at the begin-latent position.
        """
        B = input_ids.shape[0]
        device = input_ids.device

        # Causal attention already guarantees that the hidden state at
        # begin_latent_pos only attends to tokens at positions <=
        # begin_latent_pos.  We can therefore run a plain forward pass over
        # the full sequence and simply extract the relevant position.
        with torch.no_grad():
            out = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
            )

        # Extract hidden state at the begin-latent position for each sample
        last_hidden = out.hidden_states[-1]  # (B, T, D)
        h = last_hidden[
            torch.arange(B, device=device),
            begin_latent_pos,
        ]  # (B, D)
        return h

    # ------------------------------------------------------------------
    # Forward pass  (Stage 1: no latent; Stages 2–3: with latent)
    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids:       torch.Tensor,          # (B, T)
        attention_mask:  torch.Tensor,          # (B, T)
        labels:          Optional[torch.Tensor] = None,  # (B, T)
        visual_targets:  Optional[torch.Tensor] = None,  # (B, D) precomputed v
        stage:           int = 1,               # 1 | 2 | 3
    ) -> OneLatentOutput:
        """
        Unified forward for all three training stages.

        Stage 1 – standard causal LM forward (no latent substitution).
        Stage 2 – latent filling + NTP + MSE(h_begin_latent, v).
        Stage 3 – latent filling + NTP only.

        Args:
            input_ids:      Token ids including latent tokens in Stages 2/3.
            attention_mask: Padding mask (1 = attend, 0 = ignore).
            labels:         Supervised positions (-100 for ignored tokens).
            visual_targets: Precomputed target vectors v (only used in Stage 2).
            stage:          Current training stage.

        Returns:
            :class:`OneLatentOutput` with losses and logits.
        """
        device = input_ids.device

        # ---- Stage 1: plain SFT, no latent manipulation ----
        if stage == 1:
            out = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                use_cache=False,
            )
            return OneLatentOutput(
                loss=out.loss,
                loss_ntp=out.loss,
                loss_mse=None,
                logits=out.logits,
                hidden_begin_latent=None,
            )

        # ---- Stages 2 & 3: latent filling ----
        B, T = input_ids.shape
        embed_layer = self._get_embed_layer()

        # Find special token positions (per sample)
        begin_latent_pos = _find_token_pos(input_ids, self.begin_latent_id)
        latent_pos       = _find_token_pos(input_ids, self.latent_id)

        # Step 1: prefix pass to get h_{begin-latent}  (no gradient)
        h_begin = self._prefix_hidden_state(
            input_ids, attention_mask, begin_latent_pos
        )  # (B, D)

        # Step 2: build modified input embeddings
        #   e_ℓ ← h_{ℓ-1}   (Eq. 2)
        inputs_embeds = embed_layer(input_ids).clone()  # (B, T, D)
        for b in range(B):
            inputs_embeds[b, latent_pos[b]] = h_begin[b].detach()

        # Step 3: full forward pass with modified embeddings
        out = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False,
            output_hidden_states=(stage == 2),
        )

        loss_ntp = out.loss  # may be None if labels is None

        # ---- MSE alignment loss (Stage 2 only) ----
        loss_mse = None
        h_begin_latent = None

        if stage == 2 and visual_targets is not None:
            # Retrieve h_{begin-latent} from the *full* forward pass for MSE
            last_hidden = out.hidden_states[-1]  # (B, T, D)
            h_begin_latent = last_hidden[
                torch.arange(B, device=device),
                begin_latent_pos,
            ]  # (B, D)

            # L_MSE = || h_begin_latent - v ||^2_2   (Eq. 7)
            # Cast target to the same device AND dtype as the model's hidden state
            # (visual targets are saved as float32; the model may run in bfloat16).
            v = visual_targets.to(device=device, dtype=h_begin_latent.dtype)
            loss_mse = F.mse_loss(h_begin_latent, v)

        # ---- Total loss (Eq. 8) ----
        if loss_ntp is not None and loss_mse is not None:
            total_loss = loss_ntp + self.lambda_mse * loss_mse
        elif loss_ntp is not None:
            total_loss = loss_ntp
        else:
            total_loss = None

        return OneLatentOutput(
            loss=total_loss,
            loss_ntp=loss_ntp,
            loss_mse=loss_mse,
            logits=out.logits,
            hidden_begin_latent=h_begin_latent,
        )

    # ------------------------------------------------------------------
    # Generation (inference)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor,
        max_new_tokens: int = 64,
        **gen_kwargs,
    ) -> torch.Tensor:
        """
        Autoregressive generation with latent filling.

        The input must already contain the latent segment:
            [q, begin_latent, latent, end_latent]

        The latent token's embedding is replaced with h_{begin-latent}
        before generation proceeds from <|end-latent|>.

        Returns:
            Generated token ids (B, T_new).
        """
        B, T = input_ids.shape
        device = input_ids.device
        embed_layer = self._get_embed_layer()

        begin_latent_pos = _find_token_pos(input_ids, self.begin_latent_id)
        latent_pos       = _find_token_pos(input_ids, self.latent_id)

        # Prefix pass
        h_begin = self._prefix_hidden_state(
            input_ids, attention_mask, begin_latent_pos
        )

        # Build modified embeddings for the prompt
        inputs_embeds = embed_layer(input_ids).clone()
        for b in range(B):
            inputs_embeds[b, latent_pos[b]] = h_begin[b]

        # Use inputs_embeds-based generation
        generated = self.model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            **gen_kwargs,
        )
        return generated


# ---------------------------------------------------------------------------
# Tokenizer setup
# ---------------------------------------------------------------------------

def add_special_tokens_to_tokenizer(tokenizer) -> None:
    """
    Add the three OneLatent special tokens to *tokenizer* in-place and
    initialise their embeddings to the mean of all existing token embeddings.

    Must be called *before* loading the model so that the embedding matrix
    is resized correctly, or after resizing manually.
    """
    new_tokens = [t for t in SPECIAL_TOKENS
                  if t not in tokenizer.get_vocab()]
    if new_tokens:
        tokenizer.add_special_tokens({"additional_special_tokens": new_tokens})


def resize_and_init_embeddings(model: PreTrainedModel, tokenizer) -> None:
    """
    Resize the model's token embedding matrix to match the (enlarged)
    tokenizer vocabulary and initialise any new embeddings to the mean of
    the existing ones.
    """
    old_vocab_size = model.get_input_embeddings().weight.shape[0]
    model.resize_token_embeddings(len(tokenizer))
    new_vocab_size = model.get_input_embeddings().weight.shape[0]

    if new_vocab_size > old_vocab_size:
        embed_weight = model.get_input_embeddings().weight.data
        mean_emb = embed_weight[:old_vocab_size].mean(dim=0)
        embed_weight[old_vocab_size:] = mean_emb
        # Also initialise the LM head if it has its own weight matrix
        lm_head = model.get_output_embeddings()
        if lm_head is not None and lm_head.weight.shape[0] == new_vocab_size:
            lm_head.weight.data[old_vocab_size:] = mean_emb


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_onelatent_model(
    model_name_or_path: str,
    lambda_mse: float = 1.0,
    torch_dtype=torch.bfloat16,
    device_map: str | None = "auto",
    attn_implementation: str = "flash_attention_2",
) -> tuple[OneLatentModel, AutoTokenizer]:
    """
    Convenience factory: load tokenizer + base model, add special tokens,
    resize embeddings, and wrap in ``OneLatentModel``.

    Args:
        model_name_or_path:  HuggingFace model id or local path.
        lambda_mse:          MSE loss weight for Stage 2.
        torch_dtype:         Weight dtype (bfloat16 recommended for training).
        device_map:          HuggingFace device_map for multi-GPU loading.
        attn_implementation: ``"flash_attention_2"`` if available, else
                             ``"eager"`` or ``"sdpa"``.

    Returns:
        ``(wrapped_model, tokenizer)``
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path, trust_remote_code=True
    )
    add_special_tokens_to_tokenizer(tokenizer)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        base = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=torch_dtype,
            device_map=device_map,
            attn_implementation=attn_implementation,
            trust_remote_code=True,
        )
    except Exception:
        # Fall back if flash-attn is not installed
        base = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=torch_dtype,
            device_map=device_map,
            trust_remote_code=True,
        )

    resize_and_init_embeddings(base, tokenizer)
    return OneLatentModel(base, tokenizer, lambda_mse=lambda_mse), tokenizer
