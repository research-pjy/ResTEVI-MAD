"""Evaluation suite for ResTEVI-MAD with Residual Leakage Probe.

Saves headless PNG plots under `<save_dir>/summary/`, plus `comparison.json`
and `comparison.md`:
  1. Zero-shot accuracy across all 6 attributes on: v, x_hat, and x_hat + r.
  2. R1 Concept Disentanglement: [M, 26] ROC-AUC matrix on sparse latents z +
     Hungarian matching (scipy.optimize.linear_sum_assignment). Safely handles M < 26.
  3. R2 Boolean-Masking Attribute Ablation: drop Hungarian-matched slots per
     attribute and report target drop vs. retention on the other 5 attributes
     (evaluated on x_hat and x_hat_abl + r).
  4. Residual Leakage Probe (strictly on r alone): deterministic 70/30 split,
     StandardScaler fit on probe-train only, LogisticRegression predicting all 6
     attributes (accuracy + macro OvR ROC-AUC) and all 26 concepts (binary ROC-AUC),
     separating matched vs. unmatched concepts when M < 26.
  5. Sparsity Health & Geometry: Mean L0, dead latent %, Recon MSE, Recon L2^2,
     R^2, Cosine Sim(v, v_hat), ||r||_2, residual energy fraction, |cos(v_hat, r)|,
     effective rank of v, and exact anisotropy of v.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from clip_model import SyntheticCLIP, build_clip_from_config
from mad_dataset import (
    ATTR_NAMES,
    ATTR_SLICES,
    CONCEPT_LIST,
    MADDataset,
    MADTokenizer,
    NUM_CONCEPTS,
)
from sae import LearnedTopKSAE, build_sae_from_config


def l2_norm_np(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), eps, None)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was explicitly requested (--device cuda) but is unavailable.")
        return torch.device("cuda")
    if device_arg == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported --device value: {device_arg!r}")


@torch.no_grad()
def collect_embeddings(
    clip_model: SyntheticCLIP,
    sae: LearnedTopKSAE,
    loader: DataLoader,
    tokenizer: MADTokenizer,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    clip_model.eval()
    sae.eval()
    amp_enabled = device.type == "cuda" and torch.cuda.is_bf16_supported()

    all_v: List[np.ndarray] = []
    all_xhat: List[np.ndarray] = []
    all_r: List[np.ndarray] = []
    all_recomp: List[np.ndarray] = []
    all_z: List[np.ndarray] = []
    all_gt_mh: List[np.ndarray] = []
    all_gt_cls: List[np.ndarray] = []

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
        concept_t = clip_model.encode_text(
            tokenizer.encode_all_concepts().to(device), normalize=True
        ).float()

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            v = clip_model.encode_image(images, normalize=True).float()
        sae_out = sae(v)
        x_hat = sae_out["x_hat"].float()
        r = v - x_hat
        recomp = x_hat + r

        all_v.append(v.cpu().numpy())
        all_xhat.append(x_hat.cpu().numpy())
        all_r.append(r.cpu().numpy())
        all_recomp.append(recomp.cpu().numpy())
        all_z.append(sae_out["z"].float().cpu().numpy())
        all_gt_mh.append(batch["gt_multihot"].numpy())
        all_gt_cls.append(batch["gt_class_ids"].numpy())

    return {
        "v": np.concatenate(all_v, axis=0),
        "x_hat": np.concatenate(all_xhat, axis=0),
        "r": np.concatenate(all_r, axis=0),
        "x_hat_plus_r": np.concatenate(all_recomp, axis=0),
        "z": np.concatenate(all_z, axis=0),
        "gt_multihot": np.concatenate(all_gt_mh, axis=0),
        "gt_class_ids": np.concatenate(all_gt_cls, axis=0),
        "concept_embeds": concept_t.cpu().numpy(),
    }


def zeroshot_from_arrays(
    embeds: np.ndarray, concept_embeds: np.ndarray, gt_class_ids: np.ndarray
) -> Dict[str, float]:
    e_norm = l2_norm_np(embeds)
    c_norm = l2_norm_np(concept_embeds)
    sims = e_norm @ c_norm.T  # [N, 26]
    out: Dict[str, float] = {}
    for col, attr in enumerate(ATTR_NAMES):
        s, e = ATTR_SLICES[attr]
        preds = sims[:, s:e].argmax(axis=-1)
        out[attr] = float((preds == gt_class_ids[:, col]).mean())
    out["mean"] = float(np.mean([out[a] for a in ATTR_NAMES]))
    return out


def compute_geometry(v: np.ndarray) -> Dict[str, float]:
    v_norm = l2_norm_np(v.astype(np.float64))
    v_c = v_norm - v_norm.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(v_c, full_matrices=False)
    p = s / np.clip(s.sum(), 1e-12, None)
    p = p[p > 1e-12]
    eff_rank = float(np.exp(-np.sum(p * np.log(p))))

    n = v_norm.shape[0]
    if n > 1:
        s_vec = v_norm.sum(axis=0)
        anisotropy = float((np.dot(s_vec, s_vec) - n) / (n * (n - 1)))
    else:
        anisotropy = 0.0
    return {"effective_rank": eff_rank, "anisotropy": anisotropy}


def compute_auc_matrix(z: np.ndarray, gt_multihot: np.ndarray) -> np.ndarray:
    num_latents = z.shape[1]
    num_concepts = gt_multihot.shape[1]
    auc_mat = np.full((num_latents, num_concepts), 0.5, dtype=np.float64)
    for c in range(num_concepts):
        y = gt_multihot[:, c]
        if y.min() == y.max():
            continue
        for m in range(num_latents):
            scores = z[:, m]
            if scores.min() == scores.max():
                auc_mat[m, c] = 0.5
            else:
                auc_mat[m, c] = float(roc_auc_score(y, scores))
    return auc_mat


def hungarian_match_auc(auc_mat: np.ndarray) -> Dict[str, Any]:
    """Optimal 1-to-1 latent-to-concept matching; safely handles M < 26 and M >= 26."""
    num_concepts = auc_mat.shape[1]
    row_ind, col_ind = linear_sum_assignment(-auc_mat)
    concept_to_latent = {int(c): int(r) for r, c in zip(row_ind, col_ind)}

    matched_concepts = sorted(concept_to_latent.keys())
    unmatched_concepts = [c for c in range(num_concepts) if c not in concept_to_latent]

    matched_only_aucs = np.array(
        [auc_mat[concept_to_latent[c], c] for c in matched_concepts], dtype=np.float64
    )
    all26_aucs = np.array(
        [auc_mat[concept_to_latent[c], c] if c in concept_to_latent else 0.5 for c in range(num_concepts)],
        dtype=np.float64,
    )

    per_attr_all26: Dict[str, float] = {}
    per_attr_matched_count: Dict[str, int] = {}
    for attr in ATTR_NAMES:
        s, e = ATTR_SLICES[attr]
        per_attr_all26[attr] = float(all26_aucs[s:e].mean())
        per_attr_matched_count[attr] = sum(1 for c in range(s, e) if c in concept_to_latent)

    mean_matched = float(matched_only_aucs.mean()) if len(matched_only_aucs) > 0 else 0.5
    mean_all26 = float(all26_aucs.mean())

    return {
        "num_latents": int(auc_mat.shape[0]),
        "num_matched": len(matched_concepts),
        "matched_concepts": matched_concepts,
        "unmatched_concepts": unmatched_concepts,
        "concept_to_latent": {str(k): int(v) for k, v in concept_to_latent.items()},
        "matched_aucs_all26": all26_aucs.tolist(),
        "mean_hungarian_auc_matched": mean_matched,
        "mean_hungarian_auc_all26": mean_all26,
        # Alias for quick comparison tables
        "mean_hungarian_auc": mean_matched,
        "recovery_auc_ge_075": float((all26_aucs >= 0.75).mean()),
        "recovery_auc_ge_085": float((all26_aucs >= 0.85).mean()),
        "recovery_auc_ge_090": float((all26_aucs >= 0.90).mean()),
        "per_attr_auc_all26": per_attr_all26,
        "per_attr_matched_count": per_attr_matched_count,
    }


def compute_sparsity_health(
    v: np.ndarray, x_hat: np.ndarray, r: np.ndarray, z: np.ndarray
) -> Dict[str, float]:
    l0 = float((z > 0).sum(axis=-1).mean())
    dead_frac = float(((z > 0).sum(axis=0) == 0).mean())
    v64 = v.astype(np.float64)
    xh64 = x_hat.astype(np.float64)
    r64 = r.astype(np.float64)

    diff = v64 - xh64
    recon_l2_sq = float((diff ** 2).sum(axis=-1).mean())
    recon_mse = float((diff ** 2).mean())
    var_v = float(((v64 - v64.mean(axis=0, keepdims=True)) ** 2).sum(axis=-1).mean())
    r2 = float(1.0 - recon_l2_sq / max(var_v, 1e-12))

    cos_v_vhat = float((l2_norm_np(v64) * l2_norm_np(xh64)).sum(axis=-1).mean())
    r_norm_per = np.linalg.norm(r64, axis=-1)
    v_norm_per = np.linalg.norm(v64, axis=-1)
    mean_r_norm = float(r_norm_per.mean())
    res_energy_frac = float((r_norm_per ** 2).sum() / max((v_norm_per ** 2).sum(), 1e-12))

    # |cos(v_hat, r)| measures orthogonality between branches (0 = perfectly orthogonal)
    xh_n = np.linalg.norm(xh64, axis=-1)
    valid = (xh_n > 1e-8) & (r_norm_per > 1e-8)
    if valid.any():
        dots = (xh64[valid] * r64[valid]).sum(axis=-1)
        abs_cos_vr = float(np.abs(dots / (xh_n[valid] * r_norm_per[valid])).mean())
    else:
        abs_cos_vr = 0.0

    return {
        "l0": l0,
        "dead_latent_pct": dead_frac * 100.0,
        "recon_l2_sq": recon_l2_sq,
        "recon_mse": recon_mse,
        "explained_variance_r2": r2,
        "cosine_v_vhat": cos_v_vhat,
        "mean_r_norm": mean_r_norm,
        "residual_energy_frac": res_energy_frac,
        "abs_cos_vhat_r": abs_cos_vr,
    }


def compute_r2_ablation(
    sae: LearnedTopKSAE,
    v: np.ndarray,
    r: np.ndarray,
    concept_embeds: np.ndarray,
    gt_class_ids: np.ndarray,
    concept_to_latent: Dict[int, int],
    device: torch.device,
) -> Dict[str, Any]:
    """Zero out Hungarian-matched latent slots per attribute on x_hat and x_hat + r."""
    v_t = torch.from_numpy(v).to(device)
    base_chunks: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(v_t), 1024):
            base_chunks.append(sae(v_t[i : i + 1024])["x_hat"].float().cpu().numpy())
    base_xhat = np.concatenate(base_chunks, axis=0)
    base_zs_xhat = zeroshot_from_arrays(base_xhat, concept_embeds, gt_class_ids)
    base_zs_recomp = zeroshot_from_arrays(base_xhat + r, concept_embeds, gt_class_ids)

    per_attr: Dict[str, Any] = {}
    for attr in ATTR_NAMES:
        s, e = ATTR_SLICES[attr]
        slots = sorted({concept_to_latent[c] for c in range(s, e) if c in concept_to_latent})
        if not slots:
            per_attr[attr] = {
                "ablated_slots": [],
                "base_acc_xhat": base_zs_xhat[attr],
                "ablated_acc_xhat": base_zs_xhat[attr],
                "target_drop_xhat": 0.0,
                "other_attrs_retention_ratio_xhat": 1.0,
                "base_acc_recomp": base_zs_recomp[attr],
                "ablated_acc_recomp": base_zs_recomp[attr],
                "target_drop_recomp": 0.0,
                "other_attrs_retention_ratio_recomp": 1.0,
            }
            continue

        abl_chunks: List[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(v_t), 1024):
                abl_chunks.append(
                    sae.reconstruct_with_ablation(v_t[i : i + 1024], slots).float().cpu().numpy()
                )
        abl_xhat = np.concatenate(abl_chunks, axis=0)
        abl_zs_xhat = zeroshot_from_arrays(abl_xhat, concept_embeds, gt_class_ids)
        abl_zs_recomp = zeroshot_from_arrays(abl_xhat + r, concept_embeds, gt_class_ids)

        others = [a for a in ATTR_NAMES if a != attr]
        per_attr[attr] = {
            "ablated_slots": slots,
            "base_acc_xhat": base_zs_xhat[attr],
            "ablated_acc_xhat": abl_zs_xhat[attr],
            "target_drop_xhat": float(base_zs_xhat[attr] - abl_zs_xhat[attr]),
            "other_attrs_retention_ratio_xhat": float(
                np.mean([abl_zs_xhat[a] / max(base_zs_xhat[a], 1e-6) for a in others])
            ),
            "base_acc_recomp": base_zs_recomp[attr],
            "ablated_acc_recomp": abl_zs_recomp[attr],
            "target_drop_recomp": float(base_zs_recomp[attr] - abl_zs_recomp[attr]),
            "other_attrs_retention_ratio_recomp": float(
                np.mean([abl_zs_recomp[a] / max(base_zs_recomp[a], 1e-6) for a in others])
            ),
        }

    return {
        "base_zs_xhat": base_zs_xhat,
        "base_zs_recomp": base_zs_recomp,
        "per_attr": per_attr,
    }


def compute_residual_leakage_probe(
    r: np.ndarray,
    gt_class_ids: np.ndarray,
    gt_multihot: np.ndarray,
    matched_concepts: List[int],
    unmatched_concepts: List[int],
    seed: int = 42,
) -> Dict[str, Any]:
    """Linear probe (LogisticRegression) strictly on residual r alone."""
    n = r.shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    split_idx = max(1, min(n - 1, int(round(0.7 * n))))
    tr_idx = perm[:split_idx]
    te_idx = perm[split_idx:]

    r_tr = r[tr_idx].astype(np.float64)
    r_te = r[te_idx].astype(np.float64)
    is_zero_r = float(np.max(np.abs(r))) < 1e-12

    if not is_zero_r:
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(r_tr)
        x_te = scaler.transform(r_te)
    else:
        x_tr = r_tr
        x_te = r_te

    # 1. Per-attribute multiclass probes (6 attributes)
    per_attr: Dict[str, Dict[str, float]] = {}
    attr_aucs: List[float] = []
    attr_accs: List[float] = []
    for col, attr in enumerate(ATTR_NAMES):
        s, e = ATTR_SLICES[attr]
        n_classes = e - s
        chance = 1.0 / float(n_classes)
        y_tr = gt_class_ids[tr_idx, col]
        y_te = gt_class_ids[te_idx, col]

        if is_zero_r or len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
            per_attr[attr] = {
                "accuracy": chance,
                "chance_accuracy": chance,
                "macro_ovr_auc": 0.5,
            }
            attr_accs.append(chance)
            attr_aucs.append(0.5)
            continue

        clf = LogisticRegression(max_iter=1000, random_state=seed)
        clf.fit(x_tr, y_tr)
        preds = clf.predict(x_te)
        acc = float(accuracy_score(y_te, preds))

        probs = clf.predict_proba(x_te)
        classes_seen = clf.classes_
        class_aucs: List[float] = []
        for idx_c, cls_val in enumerate(classes_seen):
            y_bin = (y_te == cls_val).astype(np.int32)
            if y_bin.min() == y_bin.max():
                continue
            class_aucs.append(float(roc_auc_score(y_bin, probs[:, idx_c])))
        macro_auc = float(np.mean(class_aucs)) if class_aucs else 0.5

        per_attr[attr] = {
            "accuracy": acc,
            "chance_accuracy": chance,
            "macro_ovr_auc": macro_auc,
        }
        attr_accs.append(acc)
        attr_aucs.append(macro_auc)

    # 2. Per-concept binary probes (26 canonical concepts)
    concept_aucs: List[float] = []
    for c in range(NUM_CONCEPTS):
        y_tr = gt_multihot[tr_idx, c].astype(np.int32)
        y_te = gt_multihot[te_idx, c].astype(np.int32)
        if is_zero_r or y_tr.min() == y_tr.max() or y_te.min() == y_te.max():
            concept_aucs.append(0.5)
            continue
        clf = LogisticRegression(max_iter=1000, random_state=seed)
        clf.fit(x_tr, y_tr)
        scores = clf.predict_proba(x_te)[:, 1]
        concept_aucs.append(float(roc_auc_score(y_te, scores)))

    matched_mean = (
        float(np.mean([concept_aucs[c] for c in matched_concepts])) if matched_concepts else None
    )
    unmatched_mean = (
        float(np.mean([concept_aucs[c] for c in unmatched_concepts]))
        if unmatched_concepts
        else None
    )

    return {
        "train_size": int(len(tr_idx)),
        "eval_size": int(len(te_idx)),
        "is_zero_residual": is_zero_r,
        "mean_attr_accuracy": float(np.mean(attr_accs)),
        "mean_attr_auc": float(np.mean(attr_aucs)),
        "per_attr": per_attr,
        "concept_aucs": concept_aucs,
        "mean_concept_auc": float(np.mean(concept_aucs)),
        "matched_concept_leakage_auc": matched_mean,
        "unmatched_concept_absorption_auc": unmatched_mean,
    }


def plot_auc_heatmap(auc_mat: np.ndarray, match: Dict[str, Any], title: str, out_path: Path) -> None:
    c2l = {int(k): int(v) for k, v in match["concept_to_latent"].items()}
    matched_rows = [c2l[c] for c in sorted(c2l.keys())]
    seen: set[int] = set()
    order: List[int] = []
    for r in matched_rows:
        if r not in seen:
            order.append(r)
            seen.add(r)
    for r in range(auc_mat.shape[0]):
        if r not in seen:
            order.append(r)
            seen.add(r)

    reordered = auc_mat[order, :]
    fig, ax = plt.subplots(figsize=(11, max(5.5, len(order) * 0.28 + 2.0)))
    im = ax.imshow(reordered, aspect="auto", vmin=0.5, vmax=1.0, cmap="viridis")
    ax.set_xticks(range(NUM_CONCEPTS))
    ax.set_xticklabels(CONCEPT_LIST, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"L{r}" for r in order], fontsize=7)
    ax.set_xlabel("Ground-Truth Concept (26 canonical)")
    ax.set_ylabel("Latent Slot (Hungarian-reordered)")
    ax.set_title(
        f"{title}\nMean Hung. AUC (matched {match['num_matched']}/{NUM_CONCEPTS}) = "
        f"{match['mean_hungarian_auc_matched']:.4f} | all26 = {match['mean_hungarian_auc_all26']:.4f}"
    )
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="ROC AUC")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_rep_concept_bars(auc_mat: np.ndarray, match: Dict[str, Any], title: str, out_path: Path) -> None:
    c2l = {int(k): int(v) for k, v in match["concept_to_latent"].items()}
    rep_concepts = ["3", "red", "thickening", "swelling", "scaling", "fracture"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharey=True)
    for ax, cname in zip(axes.flat, rep_concepts):
        cid = CONCEPT_LIST.index(cname)
        col = auc_mat[:, cid]
        best = c2l.get(cid)
        colors = ["#d95f02" if (best is not None and i == best) else "#4c78a8" for i in range(len(col))]
        ax.bar(range(len(col)), col, color=colors, width=0.8)
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8)
        ax.set_ylim(0.35, 1.03)
        if best is not None:
            ax.set_title(f"{cname} (matched L{best}: AUC={col[best]:.3f})", fontsize=10)
        else:
            ax.set_title(f"{cname} (unmatched; max={col.max():.3f})", fontsize=10)
        ax.set_xlabel("Latent slot")
    axes[0, 0].set_ylabel("ROC AUC")
    axes[1, 0].set_ylabel("ROC AUC")
    fig.suptitle(f"{title} — Representative Concept AUCs (Orange = Hungarian Match)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_top_activating_grid(
    z: np.ndarray, images_rgb: np.ndarray, match: Dict[str, Any], title: str, out_path: Path
) -> None:
    c2l = {int(k): int(v) for k, v in match["concept_to_latent"].items()}
    rep_concepts = ["3", "red", "thickening", "swelling", "scaling", "fracture"]
    available = [c for c in rep_concepts if CONCEPT_LIST.index(c) in c2l]
    if not available:
        available = [CONCEPT_LIST[c] for c in sorted(c2l.keys())[:6]]
    if not available:
        return

    top_k = min(5, z.shape[0])
    fig, axes = plt.subplots(
        len(available), top_k, figsize=(top_k * 1.8, max(2.2, len(available) * 1.6)), squeeze=False
    )
    for r, cname in enumerate(available):
        cid = CONCEPT_LIST.index(cname)
        lat = c2l[cid]
        top_idx = np.argsort(-z[:, lat])[:top_k]
        for c, idx in enumerate(top_idx):
            ax = axes[r, c]
            ax.imshow(images_rgb[idx])
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(f"{cname}\n(L{lat})", fontsize=9)
            ax.set_title(f"z={z[idx, lat]:.2f}", fontsize=8)
    fig.suptitle(f"{title} — Top-{top_k} Activating Test Images", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_residual_leakage_per_run(
    match: Dict[str, Any], probe: Dict[str, Any], title: str, out_path: Path
) -> None:
    z_aucs = np.array(match["matched_aucs_all26"], dtype=np.float64)
    r_aucs = np.array(probe["concept_aucs"], dtype=np.float64)
    x = np.arange(NUM_CONCEPTS)
    w = 0.38

    fig, ax = plt.subplots(figsize=(14, 5.2))
    ax.bar(x - w / 2, z_aucs, width=w, label="Sparse z (Hungarian AUC)", color="#4c78a8")
    ax.bar(x + w / 2, r_aucs, width=w, label="Residual r (Linear Probe AUC)", color="#e45756")
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.9, label="Chance (0.5)")
    ax.set_xticks(x)
    ax.set_xticklabels(CONCEPT_LIST, rotation=55, ha="right", fontsize=8)
    ax.set_ylim(0.4, 1.03)
    ax.set_ylabel("ROC AUC")
    ax.set_title(
        f"{title} — Sparse Concept Branch (z) vs. Residual Leakage (r)\n"
        f"Mean z AUC(all26)={match['mean_hungarian_auc_all26']:.3f} | "
        f"Mean r Probe AUC={probe['mean_concept_auc']:.3f}"
    )
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_r2_ablation_bar(r2_map: Dict[str, Dict[str, Any]], out_path: Path) -> None:
    labels = list(r2_map.keys())
    focus_attrs = ["thickthinning", "color"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    x = np.arange(len(labels))
    w = 0.34
    for ax, attr in zip(axes, focus_attrs):
        drops = [r2_map[lbl]["per_attr"][attr]["target_drop_xhat"] * 100.0 for lbl in labels]
        retentions = [
            r2_map[lbl]["per_attr"][attr]["other_attrs_retention_ratio_xhat"] * 100.0
            for lbl in labels
        ]
        ax.bar(x - w / 2, drops, width=w, label="Target Drop on x_hat (%)", color="#d95f02")
        ax.bar(x + w / 2, retentions, width=w, label="Other-5 Retention (%)", color="#2ca02c")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8.5)
        ax.set_title(f"Ablate `{attr}`", fontsize=11)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Percentage (%)")
    fig.suptitle("R2 Attribute Ablation on Sparse Branch (x_hat): Target Drop vs. Retention", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_residual_leakage_comparison(summary: Dict[str, Any], out_path: Path) -> None:
    runs = summary["runs"]
    names = list(runs.keys())
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    attr_aucs = [runs[n]["residual_leakage"]["mean_attr_auc"] for n in names]
    concept_aucs = [runs[n]["residual_leakage"]["mean_concept_auc"] for n in names]
    w = 0.36
    axes[0].bar(x - w / 2, attr_aucs, width=w, color="#e45756", label="6-Attr Macro OvR AUC")
    axes[0].bar(x + w / 2, concept_aucs, width=w, color="#f58518", label="26-Concept Binary AUC")
    axes[0].axhline(0.5, color="gray", linestyle="--", linewidth=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=24, ha="right", fontsize=8.5)
    axes[0].set_ylim(0.4, 1.03)
    axes[0].set_ylabel("ROC AUC")
    axes[0].set_title("Residual Leakage Probe AUC (strictly on r)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    res_energy = [runs[n]["sparsity_health"]["residual_energy_frac"] * 100.0 for n in names]
    abs_cos = [runs[n]["sparsity_health"]["abs_cos_vhat_r"] for n in names]
    ax2 = axes[1]
    ax2.bar(x - w / 2, res_energy, width=w, color="#4c78a8", label="Residual Energy (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=24, ha="right", fontsize=8.5)
    ax2.set_ylabel("||r||^2 / ||v||^2 (%)")
    ax2.set_title("Residual Energy & Branch Orthogonality")
    ax2.grid(axis="y", alpha=0.3)
    ax2_r = ax2.twinx()
    ax2_r.bar(x + w / 2, abs_cos, width=w, color="#54a24b", alpha=0.85, label="|cos(v_hat, r)|")
    ax2_r.set_ylabel("Mean |cos(v_hat, r)|")
    ax2_r.set_ylim(0.0, 1.0)
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_summary_bars(summary: Dict[str, Any], out_path: Path) -> None:
    runs = summary["runs"]
    names = list(runs.keys())
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    w = 0.26
    zs_v = [runs[n]["zeroshot_v"]["mean"] * 100.0 for n in names]
    zs_xh = [runs[n]["zeroshot_xhat"]["mean"] * 100.0 for n in names]
    zs_rec = [runs[n]["zeroshot_xhat_plus_r"]["mean"] * 100.0 for n in names]
    axes[0].bar(x - w, zs_v, width=w, label="v", color="#4c78a8")
    axes[0].bar(x, zs_xh, width=w, label="x_hat", color="#f58518")
    axes[0].bar(x + w, zs_rec, width=w, label="x_hat + r", color="#54a24b")
    axes[0].set_title("Zero-Shot Mean Accuracy (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=24, ha="right", fontsize=8)
    axes[0].set_ylim(0, 108)
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    h_matched = [runs[n]["r1_hungarian"]["mean_hungarian_auc_matched"] for n in names]
    h_all26 = [runs[n]["r1_hungarian"]["mean_hungarian_auc_all26"] for n in names]
    axes[1].bar(x - 0.18, h_matched, width=0.36, label="Matched pairs", color="#d95f02")
    axes[1].bar(x + 0.18, h_all26, width=0.36, label="All 26 (unmatched=0.5)", color="#b279a2")
    axes[1].set_title("R1 Mean Hungarian ROC AUC")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=24, ha="right", fontsize=8)
    axes[1].set_ylim(0.45, 1.03)
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    er_vals = [runs[n]["geometry_raw_v"]["effective_rank"] for n in names]
    axes[2].bar(x, er_vals, color="#2ca02c")
    axes[2].set_title("Raw v Effective Rank (max 18)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names, rotation=24, ha="right", fontsize=8)
    axes[2].set_ylim(0, 19.5)
    axes[2].grid(axis="y", alpha=0.3)
    for i, val in enumerate(er_vals):
        axes[2].text(i, val + 0.3, f"{val:.2f}", ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def build_markdown_table(summary: Dict[str, Any]) -> str:
    runs = summary["runs"]
    lines = [
        "### Zero-Shot Accuracy (v, x_hat, x_hat + r) & Representation Geometry",
        "",
        "| Run | Mode | M / k | λ_orth | ZS(v) | ZS(x̂) | ZS(x̂+r) | Eff. Rank | Anisotropy |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in runs.items():
        meta = r["meta"]
        mode = "residual" if meta["use_residual"] else "baseline"
        g = r["geometry_raw_v"]
        lines.append(
            f"| `{name}` | {mode} | {meta['num_latents']}/{meta['k']} | {meta['lambda_orth']:.2f} | "
            f"{r['zeroshot_v']['mean']*100:.2f}% | {r['zeroshot_xhat']['mean']*100:.2f}% | "
            f"{r['zeroshot_xhat_plus_r']['mean']*100:.2f}% | "
            f"{g['effective_rank']:.2f} | {g['anisotropy']:.4f} |"
        )

    lines += [
        "",
        "### R1 Disentanglement, Sparsity Health & Branch Orthogonality",
        "",
        "| Run | Hung. AUC (matched) | Hung. AUC (all 26) | L0 | Dead % | Recon MSE | R² | cos(v,v̂) | \\|\\|r\\|\\|₂ | Res. E% | \\|cos(v̂,r)\\| |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in runs.items():
        h = r["r1_hungarian"]
        sp = r["sparsity_health"]
        lines.append(
            f"| `{name}` | {h['mean_hungarian_auc_matched']:.4f} ({h['num_matched']}/26) | "
            f"{h['mean_hungarian_auc_all26']:.4f} | {sp['l0']:.1f} | {sp['dead_latent_pct']:.1f}% | "
            f"{sp['recon_mse']:.5f} | {sp['explained_variance_r2']:.4f} | "
            f"{sp['cosine_v_vhat']:.4f} | {sp['mean_r_norm']:.4f} | "
            f"{sp['residual_energy_frac']*100:.1f}% | {sp['abs_cos_vhat_r']:.4f} |"
        )

    lines += [
        "",
        "### Residual Leakage Probe (strictly on r alone)",
        "",
        "| Run | Attr Mean Acc | Attr Macro AUC | Concept Mean AUC | Matched Leak AUC | Unmatched Absorb AUC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, r in runs.items():
        p = r["residual_leakage"]
        m_str = f"{p['matched_concept_leakage_auc']:.4f}" if p["matched_concept_leakage_auc"] is not None else "N/A"
        u_str = (
            f"{p['unmatched_concept_absorption_auc']:.4f}"
            if p["unmatched_concept_absorption_auc"] is not None
            else "N/A"
        )
        lines.append(
            f"| `{name}` | {p['mean_attr_accuracy']*100:.2f}% | {p['mean_attr_auc']:.4f} | "
            f"{p['mean_concept_auc']:.4f} | {m_str} | {u_str} |"
        )

    lines += [
        "",
        "### R2 Boolean-Masking Attribute Ablation (on x_hat)",
        "",
        "| Run | Ablate `thickthinning` Drop | Other-5 Ret. | Ablate `color` Drop | Other-5 Ret. |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, r in runs.items():
        t = r["r2_ablation"]["per_attr"]["thickthinning"]
        c = r["r2_ablation"]["per_attr"]["color"]
        lines.append(
            f"| `{name}` | {t['target_drop_xhat']*100:.2f}% | "
            f"{t['other_attrs_retention_ratio_xhat']*100:.2f}% | "
            f"{c['target_drop_xhat']*100:.2f}% | "
            f"{c['other_attrs_retention_ratio_xhat']*100:.2f}% |"
        )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ResTEVI-MAD runs")
    parser.add_argument("--save_dir", type=str, default="./runs")
    parser.add_argument("--runs", nargs="+", default=None, help="Run names under save_dir")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)
    save_dir = Path(args.save_dir)
    out_dir = save_dir / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.runs is None:
        run_names = sorted(
            p.name for p in save_dir.iterdir()
            if p.is_dir() and (p / "restevi_joint.pt").exists()
        )
    else:
        run_names = list(args.runs)

    if not run_names:
        raise FileNotFoundError(f"No completed runs containing restevi_joint.pt found under {save_dir}")

    summary: Dict[str, Any] = {"runs": {}}
    r2_for_plot: Dict[str, Dict[str, Any]] = {}
    cached_datasets: Dict[int, Tuple[MADDataset, DataLoader]] = {}

    for run_name in run_names:
        ckpt_path = save_dir / run_name / "restevi_joint.pt"
        if not ckpt_path.exists():
            print(f"Skipping missing run checkpoint: {ckpt_path}")
            continue

        print(f"Evaluating run: {run_name}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ckpt["config"]
        img_size = int(cfg["model"].get("img_size", 28))

        if img_size not in cached_datasets:
            ds = MADDataset(
                data_dir=args.data_dir,
                split="test",
                seed=args.seed,
                img_size=img_size,
                download=False,
                max_samples=args.max_samples,
            )
            dl = DataLoader(
                ds,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=(device.type == "cuda"),
            )
            cached_datasets[img_size] = (ds, dl)
        test_ds, test_loader = cached_datasets[img_size]
        tokenizer: MADTokenizer = test_ds.tokenizer

        clip_model = build_clip_from_config(cfg["model"]).to(device)
        clip_model.load_state_dict(ckpt["clip_state_dict"])
        sae_model = build_sae_from_config(
            cfg["sae"], embed_dim=int(cfg["model"]["embed_dim"])
        ).to(device)
        sae_model.load_state_dict(ckpt["sae_state_dict"])

        data = collect_embeddings(clip_model, sae_model, test_loader, tokenizer, device)
        zs_v = zeroshot_from_arrays(data["v"], data["concept_embeds"], data["gt_class_ids"])
        zs_xhat = zeroshot_from_arrays(data["x_hat"], data["concept_embeds"], data["gt_class_ids"])
        zs_recomp = zeroshot_from_arrays(
            data["x_hat_plus_r"], data["concept_embeds"], data["gt_class_ids"]
        )
        geom = compute_geometry(data["v"])
        auc_mat = compute_auc_matrix(data["z"], data["gt_multihot"])
        match = hungarian_match_auc(auc_mat)
        c2l = {int(k): int(v) for k, v in match["concept_to_latent"].items()}
        sp = compute_sparsity_health(data["v"], data["x_hat"], data["r"], data["z"])
        r2 = compute_r2_ablation(
            sae_model,
            data["v"],
            data["r"],
            data["concept_embeds"],
            data["gt_class_ids"],
            c2l,
            device,
        )
        probe = compute_residual_leakage_probe(
            data["r"],
            data["gt_class_ids"],
            data["gt_multihot"],
            match["matched_concepts"],
            match["unmatched_concepts"],
            seed=args.seed,
        )

        summary["runs"][run_name] = {
            "meta": {
                "use_residual": bool(cfg.get("use_residual", True)),
                "num_latents": int(cfg["sae"]["num_latents"]),
                "k": int(cfg["sae"]["k"]),
                "lambda_rec": float(cfg["train"]["lambda_rec"]),
                "lambda_orth": float(cfg["train"].get("lambda_orth", 0.0)),
                "warmup_frac": float(cfg["train"].get("warmup_frac", 0.25)),
                "epochs": int(cfg["train"]["epochs"]),
            },
            "zeroshot_v": zs_v,
            "zeroshot_xhat": zs_xhat,
            "zeroshot_xhat_plus_r": zs_recomp,
            "geometry_raw_v": geom,
            "r1_hungarian": match,
            "sparsity_health": sp,
            "r2_ablation": r2,
            "residual_leakage": probe,
        }
        r2_for_plot[run_name] = r2

        plot_auc_heatmap(auc_mat, match, run_name, out_dir / f"{run_name}_auc_heatmap.png")
        plot_rep_concept_bars(auc_mat, match, run_name, out_dir / f"{run_name}_auc_bars.png")
        plot_top_activating_grid(
            data["z"], test_ds.images_rgb, match, run_name, out_dir / f"{run_name}_top_images.png"
        )
        plot_residual_leakage_per_run(
            match, probe, run_name, out_dir / f"{run_name}_residual_leakage.png"
        )

    if r2_for_plot:
        plot_r2_ablation_bar(r2_for_plot, out_dir / "r2_ablation_comparison.png")
    if summary["runs"]:
        plot_summary_bars(summary, out_dir / "summary_comparison.png")
        plot_residual_leakage_comparison(summary, out_dir / "residual_leakage_comparison.png")

    md_table = build_markdown_table(summary)
    with open(out_dir / "comparison.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(out_dir / "comparison.md", "w", encoding="utf-8") as f:
        f.write(md_table + "\n")

    print("\n" + md_table + "\n")
    print(f"Saved evaluation summary and plots to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
