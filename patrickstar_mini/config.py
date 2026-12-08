"""Configuration dataclass for PatrickStar-Mini."""
from __future__ import annotations

from dataclasses import dataclass
import torch


@dataclass
class PatrickStarConfig:
    """Configuration for PatrickStar chunk-based heterogeneous training.

    Args:
        chunk_size: Number of elements per fixed-size chunk (e.g. 16M elements = 32 MB in bf16/fp16,
            64 MB in fp32). Parameters larger than chunk_size automatically get a dedicated chunk.
        dtype: Compute dtype for forward/backward (`torch.bfloat16`, `torch.float16`, or `torch.float32`).
        gpu_mem_limit_gb: Hard GPU memory budget L (in GiB) used by the Dynamic Memory Manager.
            If None on CUDA, defaults to `gpu_mem_limit_ratio * total_vram`.
        gpu_mem_limit_ratio: Fraction of total GPU VRAM used when `gpu_mem_limit_gb` is None.
        warmup_gpu_ratio: During iteration 0 (warm-up tracing), cap model-data chunk memory on GPU
            to `warmup_gpu_ratio * L` (paper default: 0.20) so non-model activations never OOM.
        pin_cpu_memory: Allocate CPU chunk payloads in pinned host memory for fast DMA H2D/D2H on CUDA.
        enable_hybrid_adam: Place local optimizer chunks (FP32 master, m, v) in GPU margin space
            when available and keep overflow optimizer chunks on CPU (Section 7.2).
        gpu_margin_ratio: Fraction of computed GPU margin space allowed for GPU-resident optimizer states.
        lr: AdamW learning rate.
        betas: AdamW (beta1, beta2).
        eps: AdamW epsilon.
        weight_decay: Decoupled AdamW weight decay.
        max_grad_norm: Optional global gradient L2 norm clipping threshold (None disables clipping).
        device: Target compute device (`"cuda"`, `"cpu"`, or explicit `torch.device`).
    """

    chunk_size: int = 16 * 1024 * 1024
    dtype: torch.dtype = torch.bfloat16
    gpu_mem_limit_gb: float | None = None
    gpu_mem_limit_ratio: float = 0.85
    warmup_gpu_ratio: float = 0.20
    pin_cpu_memory: bool = False
    enable_hybrid_adam: bool = True
    gpu_margin_ratio: float = 0.50
    lr: float = 1e-4
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.01
    max_grad_norm: float | None = 1.0
    device: str | torch.device | None = None

    def resolve_device(self) -> torch.device:
        if self.device is not None:
            return torch.device(self.device)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def resolve_gpu_mem_limit_bytes(self, device: torch.device) -> int:
        if self.gpu_mem_limit_gb is not None:
            return int(self.gpu_mem_limit_gb * (1024**3))
        if device.type == "cuda":
            total = torch.cuda.get_device_properties(device).total_memory
            return int(total * self.gpu_mem_limit_ratio)
        # CPU-only simulation fallback (1 GiB default budget)
        return 1 * (1024**3)
