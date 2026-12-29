"""CLI training script for ResTEVI-MAD (Ubuntu local & Google Colab A100 BF16).

Features:
  - Automatic device detection; native BF16 on CUDA (no GradScaler).
  - Warmup + linear ramp schedule for lambda_rec (and lambda_orth).
  - Unit-norm row projection on W_D after every optimizer step.
  - Saves resolved_config.yaml, run_meta.json (git rev-parse HEAD + git status --short),
    train_history.json, restevi_joint.pt, clip_only.pt, and checkpoint_latest.pt.
  - Full resume support via `--resume auto` or `--resume <path/to/checkpoint.pt>`.
  - Strict no-silent-fallback behavior on missing dependencies or non-finite losses.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from clip_model import build_clip_from_config, evaluate_zeroshot_accuracy
from mad_dataset import get_mad_dataloaders
from restevi_joint import ResTEVIJointModel, get_scheduled_weight
from sae import build_sae_from_config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def str2bool(val: str) -> bool:
    low = val.strip().lower()
    if low in ("true", "1", "yes", "y", "on"):
        return True
    if low in ("false", "0", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got {val!r}")


def get_git_meta() -> Dict[str, str]:
    def _run(cmd: List[str]) -> str:
        try:
            res = subprocess.run(
                cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False
            )
            if res.returncode != 0:
                return f"unavailable: {res.stderr.strip()}"
            return res.stdout.strip()
        except Exception as exc:
            return f"error: {exc}"

    return {
        "git_commit": _run(["git", "rev-parse", "HEAD"]),
        "git_status_short": _run(["git", "status", "--short"]),
    }


def save_run_meta(
    run_dir: Path,
    config: Dict[str, Any],
    device: torch.device,
    use_bf16: bool,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    meta: Dict[str, Any] = {
        **get_git_meta(),
        "exp_name": config.get("exp_name"),
        "seed": int(config.get("seed", 42)),
        "use_residual": bool(config.get("use_residual", True)),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "device_type": device.type,
        "precision": "bfloat16" if use_bf16 else "float32",
        "torch_version": torch.__version__,
    }
    if extra:
        meta.update(extra)
    tmp_path = run_dir / "run_meta.json.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    os.replace(tmp_path, run_dir / "run_meta.json")


def atomic_torch_save(obj: Any, path: Path) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def load_config(path: str | Path) -> Dict[str, Any]:
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a YAML mapping, got {type(cfg).__name__}")
    return cfg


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ResTEVI-MAD")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--save_dir", type=str, default="./runs", help="Root output directory")
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Checkpoint path or 'auto' to resume from <save_dir>/<exp_name>/checkpoint_latest.pt",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--exp_name", type=str, default=None)
    parser.add_argument(
        "--use_residual",
        type=str2bool,
        nargs="?",
        const=True,
        default=None,
        help="Enable explicit residual decomposition (true/false; bare flag means true).",
    )
    parser.add_argument("--lambda_rec", type=float, default=None)
    parser.add_argument("--lambda_orth", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_latents", type=int, default=None)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = copy.deepcopy(load_config(args.config))

    # Apply CLI overrides cleanly
    if args.exp_name is not None:
        cfg["exp_name"] = args.exp_name
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.use_residual is not None:
        cfg["use_residual"] = bool(args.use_residual)
    if args.data_dir is not None:
        cfg["data_dir"] = args.data_dir
    if args.num_workers is not None:
        cfg["num_workers"] = args.num_workers
    if args.lambda_rec is not None:
        cfg["train"]["lambda_rec"] = args.lambda_rec
    if args.lambda_orth is not None:
        cfg["train"]["lambda_orth"] = args.lambda_orth
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    if args.num_latents is not None:
        cfg["sae"]["num_latents"] = args.num_latents
    if args.k is not None:
        cfg["sae"]["k"] = args.k
    if args.max_samples is not None:
        cfg["max_samples"] = args.max_samples

    exp_name = str(cfg["exp_name"])
    seed = int(cfg.get("seed", 42))
    use_residual = bool(cfg.get("use_residual", True))
    max_samples = cfg.get("max_samples", None)
    if max_samples is not None:
        max_samples = int(max_samples)

    set_seed(seed)
    device = resolve_device(args.device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda" and not use_bf16:
        raise RuntimeError(
            "CUDA device does not support native bfloat16; refusing silent precision fallback."
        )

    save_dir = Path(args.save_dir)
    run_dir = save_dir / exp_name
    run_dir.mkdir(parents=True, exist_ok=True)

    with open(run_dir / "resolved_config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    tr_cfg = cfg["train"]
    epochs = int(tr_cfg["epochs"])
    batch_size = int(tr_cfg["batch_size"])
    lr = float(tr_cfg["lr"])
    weight_decay = float(tr_cfg["weight_decay"])
    sae_lr = float(tr_cfg.get("sae_lr", 5.0e-3))
    sae_wd = float(tr_cfg.get("sae_weight_decay", 0.0))
    lambda_rec_max = float(tr_cfg["lambda_rec"])
    lambda_orth_max = float(tr_cfg.get("lambda_orth", 0.0))
    warmup_frac = float(tr_cfg.get("warmup_frac", 0.25))
    ramp_epochs = int(tr_cfg.get("ramp_epochs", 8))
    stop_grad_z = bool(tr_cfg.get("stop_grad_z", False))
    residual_detach = bool(tr_cfg.get("residual_detach", False))
    lambda_sparse_clip = float(tr_cfg.get("lambda_sparse_clip", 0.0))
    eval_every = int(tr_cfg.get("eval_every", 10))
    img_size = int(cfg["model"].get("img_size", 28))

    print(
        f"[ResTEVI-MAD: {exp_name}] device={device} bf16={use_bf16} "
        f"use_residual={use_residual} epochs={epochs} batch_size={batch_size} "
        f"M={cfg['sae']['num_latents']} k={cfg['sae']['k']} "
        f"lambda_rec={lambda_rec_max} lambda_orth={lambda_orth_max} "
        f"warmup_frac={warmup_frac} ramp_epochs={ramp_epochs} seed={seed}"
    )

    train_loader, test_loader, tokenizer = get_mad_dataloaders(
        data_dir=cfg.get("data_dir", "./data"),
        batch_size=batch_size,
        num_workers=int(cfg.get("num_workers", 4)),
        seed=seed,
        img_size=img_size,
        max_samples=max_samples,
    )

    clip_model = build_clip_from_config(cfg["model"])
    sae_model = build_sae_from_config(cfg["sae"], embed_dim=int(cfg["model"]["embed_dim"]))
    model = ResTEVIJointModel(
        clip_model=clip_model,
        sae_model=sae_model,
        use_residual=use_residual,
        stop_grad_z=stop_grad_z,
        residual_detach=residual_detach,
        lambda_sparse_clip=lambda_sparse_clip,
    ).to(device)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.clip.parameters(), "lr": lr, "weight_decay": weight_decay},
            {"params": model.sae.parameters(), "lr": sae_lr, "weight_decay": sae_wd},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    start_epoch = 1
    history: List[Dict[str, Any]] = []
    elapsed_prior = 0.0

    # Resume handling
    resume_path: Optional[Path] = None
    if args.resume is not None:
        if args.resume.lower() == "auto":
            candidate = run_dir / "checkpoint_latest.pt"
            if candidate.exists():
                resume_path = candidate
            else:
                print(f"[resume=auto] No checkpoint at {candidate}; starting fresh.")
        else:
            candidate = Path(args.resume)
            if not candidate.exists():
                raise FileNotFoundError(f"Resume checkpoint not found: {candidate}")
            resume_path = candidate

    if resume_path is not None:
        print(f"Resuming training from {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        # Align T_max if resuming with an extended --epochs count
        if getattr(scheduler, "T_max", epochs) != epochs:
            scheduler.T_max = epochs
        start_epoch = int(ckpt["epoch"]) + 1
        history = list(ckpt.get("history", []))
        elapsed_prior = float(ckpt.get("elapsed_sec", 0.0))
        print(f"Resumed at epoch {start_epoch}/{epochs} (prior elapsed={elapsed_prior:.1f}s)")

    save_run_meta(run_dir, cfg, device, use_bf16, {"status": "running"})

    t0 = time.time()
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        lam_rec = get_scheduled_weight(epoch, epochs, lambda_rec_max, warmup_frac, ramp_epochs)
        lam_orth = get_scheduled_weight(epoch, epochs, lambda_orth_max, warmup_frac, ramp_epochs)

        sum_total = 0.0
        sum_clip = 0.0
        sum_recon = 0.0
        sum_aux = 0.0
        sum_orth = 0.0
        sum_l0 = 0.0
        sum_dead = 0.0
        sum_rnorm = 0.0
        n_steps = 0

        for batch in train_loader:
            images = batch["image"].to(device, non_blocking=True)
            tokens = batch["tokens"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(images, tokens, lambda_rec=lam_rec, lambda_orth=lam_orth)
                loss = out["loss_total"]

            if loss is None or not torch.isfinite(loss):
                val = None if loss is None else loss.item()
                raise RuntimeError(
                    f"Non-finite loss detected at epoch {epoch}, step {n_steps}: {val}"
                )

            loss.backward()
            optimizer.step()
            # Keep every row of W_D on the unit sphere after every step
            model.normalize_sae_decoder()

            sum_total += float(out["loss_total"].item())
            sum_clip += float(out["loss_clip"].item())
            sum_recon += float(out["loss_recon"].item())
            sum_aux += float(out["loss_aux"].item())
            sum_orth += float(out["loss_orth"].item())
            sum_l0 += float(out["l0"].item())
            sum_dead += float(out["dead_frac"].item())
            sum_rnorm += float(out["r_norm"].item())
            n_steps += 1

        scheduler.step()
        wd_stats = model.sae.decoder_row_norm_stats() if model.sae is not None else {"min": 0.0, "max": 0.0}

        rec: Dict[str, Any] = {
            "epoch": epoch,
            "lambda_rec": lam_rec,
            "lambda_orth": lam_orth,
            "loss_total": sum_total / max(n_steps, 1),
            "loss_clip": sum_clip / max(n_steps, 1),
            "loss_recon": sum_recon / max(n_steps, 1),
            "loss_aux": sum_aux / max(n_steps, 1),
            "loss_orth": sum_orth / max(n_steps, 1),
            "l0": sum_l0 / max(n_steps, 1),
            "dead_frac": sum_dead / max(n_steps, 1),
            "r_norm": sum_rnorm / max(n_steps, 1),
            "wd_norm_min": wd_stats["min"],
            "wd_norm_max": wd_stats["max"],
            "lr_clip": scheduler.get_last_lr()[0],
            "lr_sae": scheduler.get_last_lr()[1],
        }

        do_eval = (epoch == 1) or (epoch == epochs) or (eval_every > 0 and epoch % eval_every == 0)
        if do_eval:
            model.eval()
            zs_v = evaluate_zeroshot_accuracy(
                model.clip, test_loader, tokenizer, device, use_bf16=use_bf16
            )
            zs_xhat = evaluate_zeroshot_accuracy(
                model.clip,
                test_loader,
                tokenizer,
                device,
                image_embed_fn=lambda imgs: model.decompose(imgs)["v_hat"],
                use_bf16=use_bf16,
            )
            zs_recomp = evaluate_zeroshot_accuracy(
                model.clip,
                test_loader,
                tokenizer,
                device,
                image_embed_fn=lambda imgs: model.decompose(imgs)["v_recomp"],
                use_bf16=use_bf16,
            )
            rec["zs_v_mean"] = zs_v["mean"]
            rec["zs_v"] = zs_v
            rec["zs_xhat_mean"] = zs_xhat["mean"]
            rec["zs_xhat"] = zs_xhat
            rec["zs_recomp_mean"] = zs_recomp["mean"]
            rec["zs_recomp"] = zs_recomp
            print(
                f"Epoch {epoch:03d}/{epochs:03d} | lrec={lam_rec:.3f} lorth={lam_orth:.3f} | "
                f"tot={rec['loss_total']:.4f} clip={rec['loss_clip']:.4f} "
                f"rec={rec['loss_recon']:.4f} orth={rec['loss_orth']:.4f} | "
                f"L0={rec['l0']:.1f} dead={rec['dead_frac']*100:.1f}% ||r||={rec['r_norm']:.4f} | "
                f"W_D=[{wd_stats['min']:.5f},{wd_stats['max']:.5f}] | "
                f"ZS(v)={zs_v['mean']*100:.2f}% ZS(x_hat)={zs_xhat['mean']*100:.2f}% "
                f"ZS(x_hat+r)={zs_recomp['mean']*100:.2f}%"
            )
        else:
            print(
                f"Epoch {epoch:03d}/{epochs:03d} | lrec={lam_rec:.3f} lorth={lam_orth:.3f} | "
                f"tot={rec['loss_total']:.4f} clip={rec['loss_clip']:.4f} "
                f"rec={rec['loss_recon']:.4f} orth={rec['loss_orth']:.4f} | "
                f"L0={rec['l0']:.1f} dead={rec['dead_frac']*100:.1f}% ||r||={rec['r_norm']:.4f}"
            )

        history.append(rec)

        if do_eval:
            elapsed_now = elapsed_prior + (time.time() - t0)
            atomic_torch_save(
                {
                    "epoch": epoch,
                    "state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "config": cfg,
                    "history": history,
                    "elapsed_sec": elapsed_now,
                },
                run_dir / "checkpoint_latest.pt",
            )
            with open(run_dir / "train_history.json", "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)

    elapsed_total = elapsed_prior + (time.time() - t0)

    # Verify W_D unit-norm constraint when lambda_rec > 0
    if lambda_rec_max > 0.0 and model.sae is not None:
        final_wd = model.sae.decoder_row_norm_stats()
        if abs(final_wd["min"] - 1.0) >= 1e-4 or abs(final_wd["max"] - 1.0) >= 1e-4:
            raise RuntimeError(f"W_D rows drifted from unit norm: {final_wd}")

    final_metrics = history[-1] if history else {}
    atomic_torch_save(
        {
            "state_dict": model.state_dict(),
            "clip_state_dict": model.clip.state_dict(),
            "sae_state_dict": model.sae.state_dict() if model.sae is not None else None,
            "config": cfg,
            "final_metrics": final_metrics,
        },
        run_dir / "restevi_joint.pt",
    )
    atomic_torch_save(
        {
            "clip_state_dict": model.clip.state_dict(),
            "config": cfg,
            "final_zs_v": final_metrics.get("zs_v"),
        },
        run_dir / "clip_only.pt",
    )

    with open(run_dir / "train_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    save_run_meta(
        run_dir,
        cfg,
        device,
        use_bf16,
        {
            "status": "completed",
            "epochs_completed": epochs,
            "elapsed_sec": round(elapsed_total, 2),
            "final_loss_clip": final_metrics.get("loss_clip"),
            "final_loss_recon": final_metrics.get("loss_recon"),
            "final_loss_orth": final_metrics.get("loss_orth"),
            "final_dead_frac": final_metrics.get("dead_frac"),
            "final_r_norm": final_metrics.get("r_norm"),
            "final_zs_v_mean": final_metrics.get("zs_v_mean"),
            "final_zs_xhat_mean": final_metrics.get("zs_xhat_mean"),
            "final_zs_recomp_mean": final_metrics.get("zs_recomp_mean"),
            "wd_norm_min": final_metrics.get("wd_norm_min"),
            "wd_norm_max": final_metrics.get("wd_norm_max"),
        },
    )
    print(f"[ResTEVI-MAD: {exp_name}] Completed in {elapsed_total:.1f}s. Saved to {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
