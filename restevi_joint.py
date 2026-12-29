"""Joint wrapper for ResTEVI-MAD: Sparse + Residual Decomposed In-Loop SAE Pre-Training.

Decomposes the L2-normalized dense visual embedding v in R^D into:
    v = v_hat + r,   where r = v - v_hat
    - v_hat = z @ W_D + b_pre  (Sparse Concept Branch)
    - r = v - v_hat            (Residual Information Branch)

Guards against trivial dumping into r:
    1. Dedicated SAE reconstruction + AuxK dead-latent loss on v_hat.
    2. Optional decorrelation / orthogonality loss (lambda_orth) penalizing
       sample-wise <v_hat, r>^2 and batch cross-covariance ||Cov(v_hat, r)||_F^2.
       Never divides by ||r||, so it never incentivizes inflating residual norm.
    3. Direct residual leakage probe in eval_all.py on r alone.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from clip_model import SyntheticCLIP, _safe_l2_normalize, info_nce_loss
from sae import LearnedTopKSAE


def compute_orthogonality_loss(v_hat: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """FP32 decorrelation / orthogonality penalty between v_hat and residual r.

    Combines:
      - Sample-wise squared dot product: E[(<v_hat_i, r_i>)^2]
      - Batch cross-covariance Frobenius norm squared: ||Cov(v_hat, r)||_F^2
    Does not divide by ||r||, avoiding any incentive to grow ||r||.
    """
    v_hat_f = v_hat.float()
    r_f = r.float()
    bsz = v_hat_f.shape[0]

    orth_sample = ((v_hat_f * r_f).sum(dim=-1) ** 2).mean()
    if bsz > 1:
        v_hat_c = v_hat_f - v_hat_f.mean(dim=0, keepdim=True)
        r_c = r_f - r_f.mean(dim=0, keepdim=True)
        cross_cov = (v_hat_c.T @ r_c) / float(bsz - 1)
        orth_cov = (cross_cov ** 2).sum()
    else:
        orth_cov = torch.zeros((), device=v_hat_f.device, dtype=torch.float32)
    return orth_sample + orth_cov


def get_scheduled_weight(
    epoch_1idx: int,
    total_epochs: int,
    max_weight: float,
    warmup_frac: float,
    ramp_epochs: int,
) -> float:
    """Compute warmup + linear ramp schedule for 1-indexed epoch."""
    if max_weight <= 0.0:
        return 0.0
    e_warm = int(round(total_epochs * warmup_frac))
    if epoch_1idx <= e_warm:
        return 0.0
    if ramp_epochs <= 0:
        return float(max_weight)
    progress = (epoch_1idx - e_warm) / float(ramp_epochs)
    return float(max_weight * min(max(progress, 0.0), 1.0))


class ResTEVIJointModel(nn.Module):
    """Joint SyntheticCLIP + LearnedTopKSAE wrapper with optional residual decomposition."""

    def __init__(
        self,
        clip_model: SyntheticCLIP,
        sae_model: Optional[LearnedTopKSAE] = None,
        use_residual: bool = True,
        stop_grad_z: bool = False,
        residual_detach: bool = False,
        lambda_sparse_clip: float = 0.0,
    ) -> None:
        super().__init__()
        self.clip = clip_model
        self.sae: Optional[LearnedTopKSAE] = sae_model
        self.use_residual = bool(use_residual)
        self.stop_grad_z = bool(stop_grad_z)
        self.residual_detach = bool(residual_detach)
        self.lambda_sparse_clip = float(lambda_sparse_clip)

    def forward(
        self,
        images: torch.Tensor,
        tokens: torch.Tensor,
        lambda_rec: float = 0.0,
        lambda_orth: float = 0.0,
    ) -> Dict[str, Optional[torch.Tensor]]:
        clip_out = self.clip(images, tokens)
        v = clip_out["v"]
        t = clip_out["t"]
        scale = clip_out["logit_scale"]

        # Skip SAE execution during pure InfoNCE warmup so dead-latent counters stay accurate
        if self.sae is not None and lambda_rec > 0.0:
            sae_in = v.detach() if self.stop_grad_z else v
            sae_out = self.sae(sae_in)
            v_hat = sae_out["x_hat"]
            z = sae_out["z"]
            r = v - v_hat
            loss_recon = sae_out["recon_loss"]
            loss_aux = sae_out["aux_loss"]
            loss_orth = compute_orthogonality_loss(v_hat, r)
            l0 = sae_out["l0"]
            dead_frac = sae_out["dead_frac"]

            if self.use_residual:
                r_used = r.detach() if self.residual_detach else r
                v_recomp = _safe_l2_normalize(v_hat + r_used)
                logits_v2t = scale * (v_recomp @ t.T)
                logits_t2v = logits_v2t.T
                loss_clip = info_nce_loss(logits_v2t, logits_t2v)
                loss_total = (
                    loss_clip
                    + lambda_rec * (loss_recon + self.sae.aux_coef * loss_aux)
                    + lambda_orth * loss_orth
                )
                if self.lambda_sparse_clip > 0.0:
                    v_hat_norm = _safe_l2_normalize(v_hat)
                    s_logits_v2t = scale * (v_hat_norm @ t.T)
                    loss_sparse_clip = info_nce_loss(s_logits_v2t, s_logits_v2t.T)
                    loss_total = loss_total + self.lambda_sparse_clip * loss_sparse_clip
            else:
                # Baseline anchor (matching expB_M26_k6_strong, no explicit residual routing)
                v_recomp = v
                loss_clip = info_nce_loss(clip_out["logits_v2t"], clip_out["logits_t2v"])
                loss_total = loss_clip + lambda_rec * (
                    loss_recon + self.sae.aux_coef * loss_aux
                )

            r_norm = r.float().norm(dim=-1).mean()
            vhat_norm = v_hat.float().norm(dim=-1).mean()
        else:
            zero = torch.zeros((), device=v.device, dtype=torch.float32)
            v_hat = v
            r = torch.zeros_like(v)
            v_recomp = v
            z = None
            loss_clip = info_nce_loss(clip_out["logits_v2t"], clip_out["logits_t2v"])
            loss_recon = zero
            loss_aux = zero
            loss_orth = zero
            loss_total = loss_clip
            l0 = zero
            dead_frac = zero
            r_norm = zero
            vhat_norm = v.float().norm(dim=-1).mean()

        return {
            "loss_total": loss_total,
            "loss_clip": loss_clip,
            "loss_recon": loss_recon,
            "loss_aux": loss_aux,
            "loss_orth": loss_orth,
            "l0": l0,
            "dead_frac": dead_frac,
            "r_norm": r_norm,
            "vhat_norm": vhat_norm,
            "v": v,
            "t": t,
            "z": z,
            "v_hat": v_hat,
            "r": r,
            "v_recomp": v_recomp,
            "logit_scale": scale,
        }

    @torch.no_grad()
    def decompose(self, images: torch.Tensor) -> Dict[str, Optional[torch.Tensor]]:
        """Decompose image embeddings into v = v_hat + r for evaluation/inference."""
        v = self.clip.encode_image(images, normalize=True)
        if self.sae is None:
            return {
                "v": v,
                "v_hat": v,
                "r": torch.zeros_like(v),
                "v_recomp": v,
                "z": None,
            }
        sae_out = self.sae(v)
        v_hat = sae_out["x_hat"]
        r = v - v_hat
        v_recomp = _safe_l2_normalize(v_hat + r)
        return {
            "v": v,
            "v_hat": v_hat,
            "r": r,
            "v_recomp": v_recomp,
            "z": sae_out["z"],
        }

    def normalize_sae_decoder(self) -> None:
        if self.sae is not None:
            self.sae.normalize_decoder()

    def encode_image(self, images: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        return self.clip.encode_image(images, normalize=normalize)

    def encode_text(self, tokens: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        return self.clip.encode_text(tokens, normalize=normalize)
