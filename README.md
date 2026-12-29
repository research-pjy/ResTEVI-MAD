# ResTEVI-MAD

**Sparse + Residual Decomposed In-Loop SAE Pre-Training** on the synthetic Multi-Attribute Digit (MAD) benchmark.

## Scientific Objective

In `TEVI-Pretrain-MAD`, moving a learned-decoder Top-$k$ Sparse Autoencoder (SAE) inside CLIP pre-training outperformed post-hoc TEVI at matched sparsity (`M=26, k=6`: **0.8333 vs. 0.7754** Mean Hungarian AUC, **95.88%** zero-shot accuracy).

`ResTEVI-MAD` addresses the **polysemanticity / tail-concept bottleneck** by explicitly decomposing the L2-normalized dense visual embedding $x \in \mathbb{R}^D$ into two complementary branches:

$$x = \hat{x} + r, \qquad r = x - \hat{x}$$

- **Sparse Concept Branch ($\hat{x} = z W_D + b_{\text{pre}}$):** Captures recurring, monosemantic concepts via Top-$k$ sparse non-negative latents $z \in \mathbb{R}^M$ with trainable unit-norm decoder rows $W_D$. Ground-truth labels or single-concept text embeddings are **never** used to initialize, freeze, or supervise $W_D$.
- **Residual Information Branch ($r = x - \hat{x}$):** Absorbs unmodeled tail details that the $M$-slot sparse dictionary cannot fit, preserving dense capacity without forcing polysemanticity into the sparse slots.

### Guarding Against Trivial Dumping into $r$

Because $\hat{x} + (x - \hat{x}) \equiv x$ algebraically:

1. **Reconstruction + AuxK Loss:** A dedicated MSE reconstruction loss plus AuxK dead-latent recovery loss trains $\hat{x}$ to explain as much of $x$ as possible (after a 25% pure InfoNCE warmup and linear ramp).
2. **Optional Decorrelation / Orthogonality Loss ($\lambda_{\text{orth}}$):** Penalizes sample-wise $\langle \hat{x}_i, r_i \rangle^2$ and batch cross-covariance $\|\mathrm{Cov}(\hat{x}, r)\|_F^2$ without dividing by $\|r\|$, so it never incentivizes inflating residual norm.
3. **Residual Leakage Probe (`eval_all.py`):** Fits linear probes (`LogisticRegression`, 70/30 deterministic split, `StandardScaler` fit on train only) **strictly on $r$ alone** across all 6 attributes and 26 canonical concepts, reporting both matched-concept leakage and unmatched-concept absorption (when $M < 26$).

---

## Repository Layout

```text
ResTEVI-MAD/
├── .gitignore
├── requirements.txt
├── README.md
├── configs/
│   ├── smoke_test.yaml           # 2-epoch smoke test (use_residual=true, lambda_orth=0.1)
│   ├── baseline_M26_k6.yaml      # Anchor matching expB_M26_k6_strong (use_residual=false)
│   ├── restevi_M26_k6.yaml       # Explicit residual decomposition (M=26, k=6)
│   ├── restevi_M16_k4.yaml       # Constrained bottleneck (M=16, k=4)
│   └── restevi_M16_k4_orth.yaml  # Constrained bottleneck + decorrelation (lambda_orth=0.5)
├── mad_dataset.py                # 6 attributes / 26 concepts, MNIST + OpenCV transforms
├── clip_model.py                 # 6-layer ViT + 6-layer causal Text Transformer (embed_dim=18)
├── sae.py                        # LearnedTopKSAE with unit-norm W_D & AuxK loss
├── restevi_joint.py              # Joint wrapper + orthogonality loss + warmup/ramp schedule
├── scripts/
│   └── check_env.py              # Verifies Python, PyTorch, CUDA/BF16, cv2, sklearn, scipy, disk
├── train.py                      # CLI trainer with BF16, resume, Drive checkpointing
└── eval_all.py                   # ZS(v, x_hat, x_hat+r), R1, R2, Residual Leakage Probe, plots
```

### Canonical 26 MAD Concepts

| Attribute | Count | Canonical Values |
|---|---:|---|
| `digit` | 10 | `0`–`9` |
| `color` | 7 | `red`, `green`, `blue`, `yellow`, `cyan`, `magenta`, `white` |
| `thickthinning` | 3 | `thickening`, `thinning`, `nothickthinning` |
| `swelling` | 2 | `swelling`, `noswelling` |
| `scaling` | 2 | `scaling`, `noscaling` |
| `fracture` | 2 | `fracture`, `nofracture` |

Transform order: `thickthinning` → `swelling` → `scaling` → `fracture` → `resize` (if `img_size != 28`) → `color`.

Every training run records `git rev-parse HEAD`, `git status --short`, and `resolved_config.yaml` inside `<save_dir>/<exp_name>/`.

---

## Local Validation on Ubuntu (`rama`)

Run with deadlock-guard environment variables and default `seed=42`:

```bash
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# 1. Verify environment (PyTorch, CUDA/BF16, cv2, sklearn, scipy, disk)
python scripts/check_env.py

# 2. Fast CPU smoke test (does NOT run full 50-epoch training locally)
python train.py --config configs/smoke_test.yaml \
  --save_dir ./runs --max_samples 512 --batch_size 128 --num_workers 0 --device cpu

# 3. Verify evaluation & residual leakage probe on the smoke test
python eval_all.py --save_dir ./runs --runs smoke_test \
  --max_samples 256 --batch_size 128 --num_workers 0 --device cpu
```

---

## Google Colab A100 Copy-Paste Commands

Select **Runtime → Change runtime type → A100 GPU (40GB or 80GB)**, then run each cell in order. Training automatically uses native **`BF16`** (`torch.amp.autocast('cuda', dtype=torch.bfloat16)`, no `GradScaler`).

### Cell 1 — Check GPU & Mount Google Drive

```python
!nvidia-smi
from google.colab import drive
drive.mount("/content/drive")

import os
os.environ["SAVE_DIR"] = "/content/drive/MyDrive/ResTEVI-MAD-runs"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
```

### Cell 2 — Clone Repo, Install Requirements & Verify Environment

```bash
!git clone https://github.com/<YOUR_USERNAME>/ResTEVI-MAD.git
%cd /content/ResTEVI-MAD
!pip install -q -r requirements.txt
!python scripts/check_env.py
```

### Cell 3 — 2-Epoch GPU Smoke Test

```bash
!TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python train.py --config configs/smoke_test.yaml --save_dir "$SAVE_DIR" --seed 42
```

### Cell 4 — Full 50-Epoch Experiment Sweep (Checkpointed to Drive)

```bash
# 1. Baseline anchor (matching expB_M26_k6_strong, use_residual=false)
!TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python train.py --config configs/baseline_M26_k6.yaml --save_dir "$SAVE_DIR" --seed 42 --resume auto

# 2. ResTEVI matched dictionary (M=26, k=6, use_residual=true)
!TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python train.py --config configs/restevi_M26_k6.yaml --save_dir "$SAVE_DIR" --seed 42 --resume auto

# 3. ResTEVI constrained bottleneck (M=16, k=4, use_residual=true)
!TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python train.py --config configs/restevi_M16_k4.yaml --save_dir "$SAVE_DIR" --seed 42 --resume auto

# 4. ResTEVI constrained bottleneck + orthogonality loss (M=16, k=4, lambda_orth=0.5)
!TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python train.py --config configs/restevi_M16_k4_orth.yaml --save_dir "$SAVE_DIR" --seed 42 --resume auto
```

> **Tip:** If a Colab session disconnects mid-run, re-running the exact same command with `--resume auto` continues from `<SAVE_DIR>/<exp_name>/checkpoint_latest.pt`.

### Cell 5 — Full Evaluation Suite + Residual Leakage Probe

```bash
!TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python eval_all.py --save_dir "$SAVE_DIR" \
  --runs baseline_M26_k6 restevi_M26_k6 restevi_M16_k4 restevi_M16_k4_orth \
  --seed 42
```

All outputs are written to `$SAVE_DIR/summary/`:
- `comparison.json` — full structured metrics
- `comparison.md` — Markdown comparison tables
- `summary_comparison.png`, `r2_ablation_comparison.png`, `residual_leakage_comparison.png`
- Per-run `<exp_name>_auc_heatmap.png`, `<exp_name>_auc_bars.png`, `<exp_name>_top_images.png`, `<exp_name>_residual_leakage.png`
