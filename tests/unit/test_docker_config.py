"""ISS-003: static checks on the Docker environment definitions.

These run without a Docker daemon so CI can verify the pinned images,
lockfile, compose services, and GPU-check script on every push.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def _load_check_gpu():
    spec = importlib.util.spec_from_file_location("check_gpu", ROOT / "scripts/check_gpu.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_lockfile_pins_every_dependency() -> None:
    lines = [
        line.strip()
        for line in _read("requirements.lock").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    assert lines, "requirements.lock must not be empty"
    for line in lines:
        assert "==" in line, f"unpinned dependency in requirements.lock: {line}"


def test_cpu_and_cuda_images_are_pinned_and_sha_tagged() -> None:
    for name in ("Dockerfile", "Dockerfile.cuda"):
        text = _read(name)
        assert "FROM python:3.12." in text, f"{name} must pin a Python 3.12 base"
        assert "ARG GIT_SHA" in text, f"{name} must accept a git SHA build arg"
        assert "requirements.lock" in text, f"{name} must install from the lockfile"


def test_cuda_image_pins_torch_cuda_wheel() -> None:
    text = _read("Dockerfile.cuda")
    assert "torch==" in text
    assert "cu121" in text
    assert "scripts/check_gpu.py" in text


def test_compose_has_dev_gpu_postgres_and_redis() -> None:
    text = _read("docker-compose.yml")
    for service in ("dev:", "train:", "postgres:", "redis:"):
        assert service in text, f"docker-compose.yml missing service {service}"
    assert "postgres:16" in text
    assert "redis:7" in text
    assert "gpu" in text  # train is behind the gpu profile / GPU reservation


def test_check_gpu_report_format() -> None:
    module = _load_check_gpu()
    mib = 1024 * 1024
    report = module.format_report(True, name="Fake GPU", free_bytes=5 * mib, total_bytes=8 * mib)
    assert "torch.cuda.is_available() = True" in report
    assert "Fake GPU" in report
    assert "5 MiB" in report and "8 MiB" in report
    assert module.format_report(False) == "torch.cuda.is_available() = False"
