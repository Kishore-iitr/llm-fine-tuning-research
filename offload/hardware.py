"""GPU capability helpers.  A T4 (compute capability 7.5) has no native bf16;
``torch.cuda.is_bf16_supported()`` can report True through emulation, so the
check here is on the compute capability (bf16 tensor cores need >= 8.0)."""
from __future__ import annotations


def bf16_native() -> bool:
    import torch

    return torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8


def auto_dtype_name(device: str | None = None) -> str:
    """bfloat16 on Ampere and newer, float16 on older GPUs (T4), float32 on CPU."""
    import torch

    if device == "cpu" or not torch.cuda.is_available():
        return "float32"
    return "bfloat16" if bf16_native() else "float16"
