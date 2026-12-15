"""Print GPU readiness from inside the training container (ISS-003).

Usage: python scripts/check_gpu.py
Exits 0 when CUDA is available, 1 otherwise.
"""

from __future__ import annotations

import sys


def format_report(
    available: bool,
    name: str | None = None,
    free_bytes: int | None = None,
    total_bytes: int | None = None,
) -> str:
    """Format the GPU report printed by :func:`main` (torch-independent)."""
    if not available:
        return "torch.cuda.is_available() = False"
    mib = 1024 * 1024
    lines = [
        "torch.cuda.is_available() = True",
        f"GPU name: {name}",
    ]
    if free_bytes is not None and total_bytes is not None:
        lines.append(f"Free memory: {free_bytes / mib:.0f} MiB")
        lines.append(f"Total memory: {total_bytes / mib:.0f} MiB")
    return "\n".join(lines)


def main() -> int:
    import torch

    available = torch.cuda.is_available()
    if not available:
        print(format_report(False))
        return 1
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    print(
        format_report(
            True,
            name=torch.cuda.get_device_name(0),
            free_bytes=free_bytes,
            total_bytes=total_bytes,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
