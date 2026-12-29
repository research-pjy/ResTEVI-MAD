"""Environment verification script for ResTEVI-MAD (Ubuntu / Colab A100)."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import shutil
import sys


REQUIRED_PACKAGES = [
    ("torch", "PyTorch"),
    ("torchvision", "torchvision"),
    ("cv2", "OpenCV (cv2)"),
    ("numpy", "NumPy"),
    ("PIL", "Pillow"),
    ("sklearn", "scikit-learn"),
    ("scipy", "SciPy"),
    ("matplotlib", "matplotlib"),
    ("yaml", "PyYAML"),
    ("tqdm", "tqdm"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify ResTEVI-MAD runtime environment")
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Do not fail if CUDA or native BF16 is unavailable.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows: list[tuple[str, str, str]] = []
    failed = False

    py_ver = sys.version.split()[0]
    rows.append(("Python", py_ver, "OK"))

    for mod_name, label in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "unknown")
            rows.append((label, str(ver), "OK"))
        except Exception as exc:
            rows.append((label, str(exc), "FAIL"))
            failed = True

    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        if cuda_ok:
            rows.append(("CUDA available", "True", "OK"))
            rows.append(("CUDA version", str(torch.version.cuda), "OK"))
            gpu_name = torch.cuda.get_device_name(0)
            rows.append(("GPU", gpu_name, "OK"))
            free_b, total_b = torch.cuda.mem_get_info(0)
            rows.append(
                (
                    "VRAM (free / total)",
                    f"{free_b / (1024 ** 3):.2f} / {total_b / (1024 ** 3):.2f} GiB",
                    "OK",
                )
            )
            bf16_ok = torch.cuda.is_bf16_supported()
            rows.append(
                (
                    "Native BF16",
                    str(bf16_ok),
                    "OK" if bf16_ok else ("WARN" if args.allow_cpu else "FAIL"),
                )
            )
            if not bf16_ok and not args.allow_cpu:
                failed = True
        else:
            status = "WARN" if args.allow_cpu else "FAIL"
            rows.append(("CUDA available", "False", status))
            rows.append(("Native BF16", "N/A (no CUDA)", status))
            if not args.allow_cpu:
                failed = True
    except Exception as exc:
        rows.append(("PyTorch CUDA check", str(exc), "FAIL"))
        failed = True

    disk = shutil.disk_usage(Path("."))
    free_disk_gib = disk.free / (1024 ** 3)
    total_disk_gib = disk.total / (1024 ** 3)
    disk_status = "OK" if free_disk_gib >= 5.0 else "WARN"
    rows.append(
        ("Disk free / total", f"{free_disk_gib:.2f} / {total_disk_gib:.2f} GiB", disk_status)
    )

    col1 = max(len(r[0]) for r in rows)
    col2 = max(len(r[1]) for r in rows)
    sep = f"+-{'-' * col1}-+-{'-' * col2}-+--------+"
    print(sep)
    print(f"| {'Check':<{col1}} | {'Value':<{col2}} | {'Status':<6} |")
    print(sep)
    for name, val, status in rows:
        print(f"| {name:<{col1}} | {val:<{col2}} | {status:<6} |")
    print(sep)

    if failed:
        print("Environment check FAILED.")
        return 1
    print("Environment check PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
