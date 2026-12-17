"""Torch device detection.

Kept in its own module so the dashboard can import the GPU helper without
depending on the rest of the configuration stack.
"""

from __future__ import annotations


def available_gpu() -> str | None:
    """Return the best GPU accelerator available to torch (CUDA or Apple MPS), or None."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return None
