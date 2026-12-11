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


def nvidia_gpus() -> list[dict]:
    """The visible NVIDIA GPUs from ``nvidia-smi`` (no torch import): name, memory (MiB), compute
    capability.  [] without a GPU.  Honours CUDA_VISIBLE_DEVICES."""
    import os
    import subprocess

    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,compute_cap",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 4:
            try:
                gpus.append({"index": parts[0], "name": parts[1], "memory_mib": int(float(parts[2])),
                             "compute_cap": float(parts[3])})
            except ValueError:
                continue
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis not in (None, ""):
        keep = [v.strip() for v in vis.split(",")]
        gpus = [g for g in gpus if g["index"] in keep]
    return gpus


def gpu_recipe(gpus: list[dict] | None = None) -> list:
    """The training overrides for these GPUs, in order.  Always configs/kaggle_t4.yaml: fp16 on
    every GPU (a T4 has no bf16), so runs from Kaggle T4s, Colab T4s and Colab L4/A100s are
    comparable.  Plus a speed-only file by the smallest GPU's memory: gpu_24gb.yaml (>= 22 GiB)
    or gpu_40gb.yaml (>= 38 GiB), which only change the micro-batch and gradient checkpointing."""
    from offload.config import CONFIG_DIR

    gpus = nvidia_gpus() if gpus is None else gpus
    files = [CONFIG_DIR / "kaggle_t4.yaml"]
    mem = min((g["memory_mib"] for g in gpus), default=0) / 1024
    if mem >= 38:
        files.append(CONFIG_DIR / "gpu_40gb.yaml")
    elif mem >= 22:
        files.append(CONFIG_DIR / "gpu_24gb.yaml")
    return files
