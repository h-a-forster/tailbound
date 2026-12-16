"""Pytest configuration: fail (never skip) gpu-marked tests when CUDA is unavailable."""

from __future__ import annotations

import pytest


def pytest_runtest_setup(item: pytest.Item) -> None:
    if "gpu" in item.keywords:
        try:
            import torch
        except ImportError as exc:
            pytest.fail(f"GPU test requires PyTorch with CUDA, but torch is not installed: {exc}")
        if torch.version.cuda is None or not torch.cuda.is_available():
            pytest.fail(
                f"GPU test requires CUDA, but torch={torch.__version__}, "
                f"torch.version.cuda={torch.version.cuda}, "
                f"cuda.is_available()={torch.cuda.is_available()}"
            )
