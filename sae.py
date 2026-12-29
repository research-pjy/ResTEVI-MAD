"""Unsupervised Learned-Decoder Top-K Sparse Autoencoder with AuxK dead-latent loss.

`W_D` is a trainable `nn.Parameter` initialized randomly with unit-norm rows and
projected back to unit L2 row norm after every optimizer step. Ground-truth
concept labels or embeddings are NEVER used to initialize, supervise, or freeze `W_D`.
"""

from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnedTopKSAE(nn.Module):
    """Top-K Sparse Autoencoder with trainable unit-norm decoder rows and AuxK loss."""

    def __init__(
        self,
        embed_dim: int = 18,
        num_latents: int = 26,
        k: int = 6,
        aux_k: int = 18,
        dead_steps_threshold: int = 200,
        aux_coef: float = 1.0 / 32.0,
    ) -> None:
        super().__init__()
        if not (1 <= k <= num_latents):
            raise ValueError(f"k must be in [1, {num_latents}], got {k}")

        self.embed_dim = int(embed_dim)
        self.num_latents = int(num_latents)
        self.k = int(k)
        self.aux_k = int(aux_k)
        self.dead_steps_threshold = int(dead_steps_threshold)
        self.aux_coef = float(aux_coef)

        # Trainable decoder dictionary W_D: [num_latents, embed_dim], unit-norm rows
        w_init = F.normalize(torch.randn(self.num_latents, self.embed_dim), p=2, dim=-1, eps=1e-8)
        self.W_D = nn.Parameter(w_init)
        self.b_pre = nn.Parameter(torch.zeros(self.embed_dim))

        # Encoder initialized tied to W_D
        self.encoder = nn.Linear(self.embed_dim, self.num_latents, bias=True)
        with torch.no_grad():
            self.encoder.weight.data.copy_(self.W_D.data)
            self.encoder.bias.data.zero_()

        self.register_buffer(
            "steps_since_active",
            torch.zeros(self.num_latents, dtype=torch.long),
            persistent=True,
        )

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        """Project every row of W_D back to unit L2 norm."""
        self.W_D.data.copy_(
            F.normalize(self.W_D.data.float(), p=2, dim=-1, eps=1e-8).to(self.W_D.dtype)
        )

    def encode_pre_acts(self, x: torch.Tensor) -> torch.Tensor:
        """Return dense ReLU pre-TopK activations (used for AuxK dead-latent recovery)."""
        return F.relu(self.encoder(x - self.b_pre))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input embeddings into Top-K sparse non-negative latents z."""
        acts = self.encode_pre_acts(x)
        k_eff = min(self.k, self.num_latents)
        topk_vals, topk_idx = torch.topk(acts, k=k_eff, dim=-1)
        z = torch.zeros_like(acts)
        z.scatter_(dim=-1, index=topk_idx, src=topk_vals)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct embeddings from sparse latents z: x_hat = z @ W_D + b_pre."""
        return z @ self.W_D + self.b_pre

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        acts = self.encode_pre_acts(x)
        k_eff = min(self.k, self.num_latents)
        topk_vals, topk_idx = torch.topk(acts, k=k_eff, dim=-1)
        z = torch.zeros_like(acts)
        z.scatter_(dim=-1, index=topk_idx, src=topk_vals)

        x_hat = self.decode(z)
        recon_loss = ((x.float() - x_hat.float()) ** 2).sum(dim=-1).mean()

        # Track dead latents only during training
        if self.training:
            with torch.no_grad():
                active_mask = (z > 0).any(dim=0)
                self.steps_since_active.add_(1)
                self.steps_since_active[active_mask] = 0

        dead_mask = self.steps_since_active >= self.dead_steps_threshold
        n_dead = int(dead_mask.sum().item())
        dead_frac = torch.tensor(
            n_dead / float(self.num_latents), device=x.device, dtype=torch.float32
        )

        # AuxK dead-latent reconstruction loss on detached residual e = x - x_hat
        if n_dead > 0 and self.aux_k > 0:
            residual = (x - x_hat).detach()
            dead_acts = acts[:, dead_mask]
            k_aux = min(self.aux_k, n_dead)
            aux_vals, aux_idx = torch.topk(dead_acts, k=k_aux, dim=-1)
            z_aux = torch.zeros_like(dead_acts)
            z_aux.scatter_(dim=-1, index=aux_idx, src=aux_vals)
            w_dead = self.W_D[dead_mask]
            e_hat = z_aux @ w_dead
            aux_loss = ((residual.float() - e_hat.float()) ** 2).sum(dim=-1).mean()
        else:
            aux_loss = torch.zeros((), device=x.device, dtype=torch.float32)

        total_sae_loss = recon_loss + self.aux_coef * aux_loss
        l0 = (z > 0).float().sum(dim=-1).mean()

        return {
            "x_hat": x_hat,
            "z": z,
            "recon_loss": recon_loss,
            "aux_loss": aux_loss,
            "total_sae_loss": total_sae_loss,
            "l0": l0,
            "dead_frac": dead_frac,
        }

    @torch.no_grad()
    def reconstruct_with_ablation(
        self, x: torch.Tensor, ablate_indices: Sequence[int]
    ) -> torch.Tensor:
        """Reconstruct x after zeroing out selected latent slots."""
        z = self.encode(x)
        if len(ablate_indices) > 0:
            idx = torch.as_tensor(list(ablate_indices), dtype=torch.long, device=z.device)
            z[:, idx] = 0.0
        return self.decode(z)

    @torch.no_grad()
    def reconstruct_with_keep_mask(
        self, x: torch.Tensor, keep_mask: torch.Tensor
    ) -> torch.Tensor:
        """Reconstruct x keeping only latent slots enabled in boolean keep_mask [B, M]."""
        z = self.encode(x)
        z = z * keep_mask.to(z.dtype)
        return self.decode(z)

    @torch.no_grad()
    def decoder_row_norm_stats(self) -> Dict[str, float]:
        norms = self.W_D.float().norm(dim=-1)
        return {
            "min": float(norms.min().item()),
            "max": float(norms.max().item()),
            "mean": float(norms.mean().item()),
        }


def build_sae_from_config(sae_cfg: dict, embed_dim: int = 18) -> LearnedTopKSAE:
    """Construct LearnedTopKSAE from a YAML SAE config dict."""
    return LearnedTopKSAE(
        embed_dim=embed_dim,
        num_latents=int(sae_cfg.get("num_latents", 26)),
        k=int(sae_cfg.get("k", 6)),
        aux_k=int(sae_cfg.get("aux_k", 18)),
        dead_steps_threshold=int(sae_cfg.get("dead_steps_threshold", 200)),
        aux_coef=float(sae_cfg.get("aux_coef", 1.0 / 32.0)),
    )
