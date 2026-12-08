#!/usr/bin/env python3
"""Benchmark training large GPT/LLaMA-style LLMs under tight GPU VRAM with PatrickStar-Mini.

Examples:
  # Single GPU, 8 GiB VRAM budget, 1.3B model (Standard PyTorch OOMs; PatrickStar succeeds!)
  python examples/train_large_llm.py --preset 1.3b --mode patrickstar --vram-limit-gb 8 --steps 3

  # Single GPU, 72 GiB RTX 5000 Pro, 7B / 13B model
  python examples/train_large_llm.py --preset 7b --mode patrickstar --vram-limit-gb 64 --steps 3

  # Multi-GPU ZeRO-DP (e.g. 4x or 8x RTX 5000 Pro)
  torchrun --nproc_per_node=4 examples/train_large_llm.py --preset 13b --mode patrickstar --steps 3
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from patrickstar_mini import PatrickStarConfig, PatrickStarEngine, init_empty_weights


@dataclass
class LLMConfig:
    vocab_size: int = 32000
    d_model: int = 2048
    n_layers: int = 24
    n_heads: int = 16
    ffn_mult: float = 8 / 3
    seq_len: int = 512
    use_checkpoint: bool = True

    @property
    def ffn_dim(self) -> int:
        raw = int(self.d_model * self.ffn_mult)
        return ((raw + 255) // 256) * 256


PRESETS: dict[str, LLMConfig] = {
    "125m": LLMConfig(vocab_size=32000, d_model=768, n_layers=12, n_heads=12),
    "1.3b": LLMConfig(vocab_size=32000, d_model=2048, n_layers=24, n_heads=16),
    "3b": LLMConfig(vocab_size=32000, d_model=3072, n_layers=26, n_heads=24),
    "7b": LLMConfig(vocab_size=32000, d_model=4096, n_layers=32, n_heads=32),
    "13b": LLMConfig(vocab_size=32000, d_model=5120, n_layers=40, n_heads=40),
    "20b": LLMConfig(vocab_size=32000, d_model=6144, n_layers=44, n_heads=48),
    "30b": LLMConfig(vocab_size=32000, d_model=6656, n_layers=56, n_heads=52),
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class TransformerBlock(nn.Module):
    def __init__(self, cfg: LLMConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.norm1 = RMSNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.norm2 = RMSNorm(cfg.d_model)
        self.gate_up = nn.Linear(cfg.d_model, 2 * cfg.ffn_dim, bias=False)
        self.down = nn.Linear(cfg.ffn_dim, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, s, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(b, s, d))

        h2 = self.norm2(x)
        gate, up = self.gate_up(h2).chunk(2, dim=-1)
        x = x + self.down(F.silu(gate) * up)
        return x


class CausalLM(nn.Module):
    def __init__(self, cfg: LLMConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        h = self.emb(input_ids)
        for layer in self.layers:
            if self.cfg.use_checkpoint:
                h = checkpoint(layer, h, use_reentrant=False)
            else:
                h = layer(h)
        h = self.norm(h)
        logits = self.lm_head(h)
        return F.cross_entropy(logits.view(-1, self.cfg.vocab_size).float(), labels.view(-1))


def main() -> None:
    ap = argparse.ArgumentParser(description="PatrickStar-Mini large LLM VRAM-constrained benchmark")
    ap.add_argument("--preset", choices=list(PRESETS), default="1.3b")
    ap.add_argument("--mode", choices=["patrickstar", "baseline"], default="patrickstar")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--chunk-size-m", type=float, default=32.0, help="Chunk size in millions of elements")
    ap.add_argument("--vram-limit-gb", type=float, default=None, help="Hard GPU memory budget in GiB")
    ap.add_argument("--enforce-cuda-fraction", action="store_true", help="Also cap CUDA allocator via set_per_process_memory_fraction")
    ap.add_argument("--no-checkpoint", action="store_true")
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    args = ap.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    rank = dist.get_rank() if dist.is_initialized() else 0

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        total_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
        if args.enforce_cuda_fraction and args.vram_limit_gb is not None:
            frac = min(0.98, max(0.05, args.vram_limit_gb / total_vram_gb))
            torch.cuda.set_per_process_memory_fraction(frac, device=device)

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    dtype = dtype_map[args.dtype]

    llm_cfg = PRESETS[args.preset]
    llm_cfg.seq_len = args.seq_len
    llm_cfg.use_checkpoint = not args.no_checkpoint

    t_init0 = time.perf_counter()
    if args.mode == "patrickstar":
        with init_empty_weights():
            model = CausalLM(llm_cfg)
        ps_cfg = PatrickStarConfig(
            chunk_size=int(args.chunk_size_m * 1024 * 1024),
            dtype=dtype,
            gpu_mem_limit_gb=args.vram_limit_gb,
            lr=1e-4,
            device=device,
        )
        engine = PatrickStarEngine(model, config=ps_cfg)
        n_params = sum(c.used for c in engine.param_chunks.chunks)
    else:
        model = CausalLM(llm_cfg).to(device=device, dtype=dtype)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        engine = None
    t_init = time.perf_counter() - t_init0

    if rank == 0:
        gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        print(
            f"[bench] mode={args.mode} preset={args.preset} params={n_params/1e9:.2f}B "
            f"world={world_size} gpu={gpu_name} vram_limit_gb={args.vram_limit_gb} "
            f"dtype={args.dtype} init_s={t_init:.2f}"
        )

    step_logs = []
    for step in range(args.steps):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        input_ids = torch.randint(0, llm_cfg.vocab_size, (args.batch_size, args.seq_len), device=device)
        labels = torch.randint(0, llm_cfg.vocab_size, (args.batch_size, args.seq_len), device=device)

        if args.mode == "patrickstar":
            assert engine is not None
            loss = engine(input_ids, labels)
            engine.backward(loss)
            grad_norm = engine.step()
        else:
            opt.zero_grad(set_to_none=True)
            loss = model(input_ids, labels)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            opt.step()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        peak_alloc_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
        peak_res_gb = torch.cuda.max_memory_reserved(device) / (1024**3) if device.type == "cuda" else 0.0
        toks_per_s = (args.batch_size * args.seq_len * world_size) / max(dt, 1e-6)

        rec = {
            "step": step,
            "loss": round(float(loss.item()), 4),
            "grad_norm": round(float(grad_norm), 4),
            "step_s": round(dt, 3),
            "toks_per_s": round(toks_per_s, 1),
            "peak_alloc_gb": round(peak_alloc_gb, 3),
            "peak_reserved_gb": round(peak_res_gb, 3),
        }
        if engine is not None:
            rec.update({
                "gpu_os_chunks": engine.optimizer.num_gpu_os_chunks,
                "cpu_os_chunks": engine.optimizer.num_cpu_os_chunks,
                "h2d_mib": round(engine.mem_manager.stats.h2d_bytes / (1024**2), 1),
                "evictions": engine.mem_manager.stats.eviction_count,
            })
        step_logs.append(rec)
        if rank == 0:
            print(f"[step {step}] {json.dumps(rec)}")

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
