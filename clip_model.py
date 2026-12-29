"""Synthetic CLIP backbone (6-layer ViT + 6-layer Text Transformer, embed_dim=18)."""

from __future__ import annotations

import math
from typing import Callable, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from mad_dataset import ATTR_NAMES, ATTR_SLICES, MADTokenizer


def _safe_l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.normalize(x.float(), p=2, dim=-1, eps=eps).to(x.dtype)


class ViTVisionEncoder(nn.Module):
    """6-layer Vision Transformer with [CLS] pooling and linear projection."""

    def __init__(
        self,
        img_size: int = 28,
        patch_size: int = 4,
        in_chans: int = 3,
        width: int = 192,
        layers: int = 6,
        heads: int = 6,
        embed_dim: int = 18,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(
                f"img_size ({img_size}) must be divisible by patch_size ({patch_size})"
            )

        num_patches = (img_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(
            in_chans, width, kernel_size=patch_size, stride=patch_size
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, width) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=width * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.ln_post = nn.LayerNorm(width)
        self.proj = nn.Linear(width, embed_dim, bias=False)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        bsz = images.shape[0]
        x = self.patch_embed(images).flatten(2).transpose(1, 2)  # [B, N, W]
        cls = self.cls_token.expand(bsz, -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        x = self.transformer(x)
        x = self.ln_post(x[:, 0])
        return self.proj(x)


class TransformerTextEncoder(nn.Module):
    """6-layer causal Text Transformer pooling at the first <EOS> token."""

    def __init__(
        self,
        vocab_size: int = 28,
        max_len: int = 6,
        width: int = 192,
        layers: int = 6,
        heads: int = 6,
        embed_dim: int = 18,
        eos_id: int = 27,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.max_len = max_len
        self.eos_id = eos_id
        self.token_embed = nn.Embedding(vocab_size, width)
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, width) * 0.02)

        causal_mask = torch.triu(
            torch.ones(max_len, max_len, dtype=torch.bool), diagonal=1
        )
        self.register_buffer("causal_mask", causal_mask, persistent=False)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=width * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.ln_post = nn.LayerNorm(width)
        self.proj = nn.Linear(width, embed_dim, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = tokens.shape
        x = self.token_embed(tokens) + self.pos_embed[:, :seq_len, :]
        mask = self.causal_mask[:seq_len, :seq_len]
        x = self.transformer(x, mask=mask)
        x = self.ln_post(x)

        # Pool at the first <EOS> token per sequence (fallback: last position)
        is_eos = tokens == self.eos_id
        has_eos = is_eos.any(dim=1)
        first_eos = is_eos.float().argmax(dim=1)
        eos_idx = torch.where(
            has_eos, first_eos, torch.full_like(first_eos, seq_len - 1)
        )
        pooled = x[torch.arange(bsz, device=tokens.device), eos_idx]
        return self.proj(pooled)


class SyntheticCLIP(nn.Module):
    """Dual-encoder CLIP model with L2-normalized embeddings in R^{embed_dim}."""

    def __init__(
        self,
        img_size: int = 28,
        patch_size: int = 4,
        in_chans: int = 3,
        width: int = 192,
        layers: int = 6,
        heads: int = 6,
        embed_dim: int = 18,
        vocab_size: int = 28,
        max_len: int = 6,
        eos_id: int = 27,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.vision_encoder = ViTVisionEncoder(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            width=width,
            layers=layers,
            heads=heads,
            embed_dim=embed_dim,
            dropout=dropout,
        )
        self.text_encoder = TransformerTextEncoder(
            vocab_size=vocab_size,
            max_len=max_len,
            width=width,
            layers=layers,
            heads=heads,
            embed_dim=embed_dim,
            eos_id=eos_id,
            dropout=dropout,
        )
        self.logit_scale = nn.Parameter(torch.ones([]) * math.log(1.0 / 0.07))

    def encode_image(self, images: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        v = self.vision_encoder(images)
        return _safe_l2_normalize(v) if normalize else v

    def encode_text(self, tokens: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        t = self.text_encoder(tokens)
        return _safe_l2_normalize(t) if normalize else t

    def forward(self, images: torch.Tensor, tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
        v = self.encode_image(images, normalize=True)
        t = self.encode_text(tokens, normalize=True)
        scale = self.logit_scale.exp().clamp(max=100.0)
        logits_v2t = scale * (v @ t.T)
        logits_t2v = logits_v2t.T
        return {
            "v": v,
            "t": t,
            "logits_v2t": logits_v2t,
            "logits_t2v": logits_t2v,
            "logit_scale": scale,
        }


def info_nce_loss(logits_v2t: torch.Tensor, logits_t2v: torch.Tensor) -> torch.Tensor:
    """Symmetric CLIP InfoNCE loss computed in FP32 for numerical stability."""
    bsz = logits_v2t.shape[0]
    labels = torch.arange(bsz, device=logits_v2t.device)
    loss_v2t = F.cross_entropy(logits_v2t.float(), labels)
    loss_t2v = F.cross_entropy(logits_t2v.float(), labels)
    return 0.5 * (loss_v2t + loss_t2v)


def build_clip_from_config(model_cfg: dict) -> SyntheticCLIP:
    """Construct SyntheticCLIP from a YAML model config dict."""
    return SyntheticCLIP(
        img_size=int(model_cfg.get("img_size", 28)),
        patch_size=int(model_cfg.get("patch_size", 4)),
        in_chans=int(model_cfg.get("in_chans", 3)),
        width=int(model_cfg.get("width", 192)),
        layers=int(model_cfg.get("layers", 6)),
        heads=int(model_cfg.get("heads", 6)),
        embed_dim=int(model_cfg.get("embed_dim", 18)),
        vocab_size=int(model_cfg.get("vocab_size", 28)),
        max_len=int(model_cfg.get("max_len", 6)),
        eos_id=int(model_cfg.get("eos_id", 27)),
        dropout=float(model_cfg.get("dropout", 0.0)),
    )


@torch.no_grad()
def evaluate_zeroshot_accuracy(
    clip_model: SyntheticCLIP,
    loader: DataLoader,
    tokenizer: MADTokenizer,
    device: torch.device,
    image_embed_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    use_bf16: bool = True,
) -> Dict[str, float]:
    """Evaluate zero-shot classification accuracy across all 6 attributes + macro mean."""
    was_training = clip_model.training
    clip_model.eval()

    concept_tokens = tokenizer.encode_all_concepts().to(device)
    amp_enabled = use_bf16 and device.type == "cuda"
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
        concept_embeds = clip_model.encode_text(concept_tokens, normalize=True).float()

    correct = {attr: 0 for attr in ATTR_NAMES}
    total = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        gt_class_ids = batch["gt_class_ids"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            if image_embed_fn is None:
                v = clip_model.encode_image(images, normalize=True)
            else:
                v = image_embed_fn(images)
            v = _safe_l2_normalize(v).float()

        sims = v @ concept_embeds.T  # [B, 26]
        total += images.shape[0]
        for col, attr_name in enumerate(ATTR_NAMES):
            start, end = ATTR_SLICES[attr_name]
            preds = sims[:, start:end].argmax(dim=-1)
            correct[attr_name] += int((preds == gt_class_ids[:, col]).sum().item())

    if was_training:
        clip_model.train()

    results = {attr: correct[attr] / max(total, 1) for attr in ATTR_NAMES}
    results["mean"] = sum(results[attr] for attr in ATTR_NAMES) / len(ATTR_NAMES)
    return results
