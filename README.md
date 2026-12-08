<div align="center">

<img src="assets/hero_banner.svg" alt="patrickstar-mini hero banner" width="100%"/>

<br/>

[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.6%2B%20%7C%202.11-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12%2B%20%2F%2013.0-76b900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Tests](https://img.shields.io/badge/Unit%20Tests-5%2F5%20PASS-22c55e?style=for-the-badge)](#-verification--unit-tests)
[![Single-GPU 30B](https://img.shields.io/badge/Single--GPU%20LLM-30.39B%20Trained-38bdf8?style=for-the-badge)](#-real-gpu-benchmarks-rtx-5000-pro-72-gib)
[![License](https://img.shields.io/badge/License-Apache%202.0-a855f7?style=for-the-badge)](LICENSE)

<br/>

**A clean, minimal, reproducible re-implementation of [PatrickStar (arXiv:2108.05818)](https://arxiv.org/abs/2108.05818) built natively on modern PyTorch 2.x.**<br/>
Train **7B models inside 12.8 GiB**, **13B models**, and even **30.39B LLMs (~486 GiB mixed-precision states — 6.8× physical GPU memory)** on **one single 72 GiB GPU** where standard PyTorch immediately hits `CUDA OutOfMemoryError`.

</div>

---

## Why PatrickStar-Mini?

Modern LLM training with mixed-precision AdamW requires **~16 bytes per parameter** (`2B` BF16 weight + `2B` BF16 grad + `12B` FP32 master/m/v) plus activations. Standard PyTorch hits a hard VRAM wall fast:

> - **LLaMA-7B on a 16 GiB GPU** → Standard PyTorch **crashes with CUDA OOM** (`15.87 / 16.00 GiB`) → **`patrickstar-mini` trains smoothly at `12.83 GiB` peak VRAM**.
> - **LLaMA-13B on a 72 GiB GPU** → Standard PyTorch **crashes with CUDA OOM** (`71.08 / 71.12 GiB`) → **`patrickstar-mini` trains smoothly at `55.01 GiB` peak VRAM** with **-85.7% steady-state PCIe H2D traffic**.
> - **LLaMA-30B (30.39B) on a 72 GiB GPU** → Requires **~486 GiB** (**6.8×** physical GPU memory) → **`patrickstar-mini` trains smoothly on ONE 72 GiB GPU at `55.94 GiB` peak VRAM**.

<p align="center">
  <img src="assets/vram_breakthrough.svg" alt="VRAM Wall Breakthrough" width="100%"/>
</p>

---

## Real GPU Benchmarks (RTX 5000 Pro 72 GiB)

All benchmarks run on a modern LLaMA-style `CausalLM` (**RMSNorm + SwiGLU + Flash/SDPA + non-reentrant Activation Checkpointing**, `seq_len=512`, `PyTorch 2.11 + CUDA 13.0`, BF16 compute + FP32 master/AdamW states in PatrickStar):

| Scenario | Model | VRAM Cap | Standard PyTorch (BF16 + AdamW) | **patrickstar-mini** | Peak VRAM (Alloc / Reserved) | Hybrid OS Split (GPU / CPU) | Steady-State H2D / Evictions | Loss Trajectory |
|---|---|---:|---|---|---:|---|---|---|
| **CUDA Equivalence** | 4L Transformer (FP32) | 64 KiB cap | Reference `AdamW` | **PASS (`< 1e-4`)** | — | — | `0.812 MiB` / `36` | 4/4 steps exact match |
| **16 GiB Tight Card** | **LLaMA-7B** (`6.74B`) | **16 GiB** | **CUDA OOM** (`15.87 / 16.00 GiB`) | **PASS** (`24.95 s/step`) | **12.83 / 13.71 GiB** | `39 GPU / 124 CPU` | `31.4 → 16.9 GiB` (`295 → 169`) | `11.2408 → 11.2036 → 11.1321` |
| **Single-GPU 13B** | **LLaMA-13B** (`13.02B`) | **1× 72 GiB** | **CUDA OOM** (`71.08 / 71.12 GiB`) | **PASS** (`35.93 s/step`) | **55.01 / 56.06 GiB** | `69 GPU / 134 CPU` | `55.0 → 7.88 GiB` (**-85.7%**) | `11.3978 → 11.3901 → 11.3364` |
| **Single-GPU 30B** | **LLaMA-30B** (`30.39B`) | **1× 72 GiB** | **CUDA OOM** (~486 GiB needed) | **PASS** (`81.7–83.3 s/step`) | **55.94 / 57.25 GiB** | `70 GPU / 213 CPU` | `129.1 → 89.6 GiB` (`492 → 284`) | `11.6039 → 11.8197` (finite grads) |

<p align="center">
  <img src="assets/belady_h2d_drop.svg" alt="Belady OPT and Hybrid AdamW Dynamics" width="100%"/>
</p>

---

## Architecture & Paper-to-Code Mapping

`patrickstar-mini` distills the full PatrickStar paper into **6 clean, zero-C++-extension PyTorch 2.x modules (~900 LOC)**:

<p align="center">
  <img src="assets/architecture_flow.svg" alt="PatrickStar-Mini Architecture" width="100%"/>
</p>

| Paper Concept (arXiv:2108.05818) | Module | Modern PyTorch 2.x Implementation |
|---|---|---|
| **Chunk-based Memory Management** (Sec. 4) | [`patrickstar_mini/chunk.py`](patrickstar_mini/chunk.py) | Packs parameters in execution order into fixed-size 1D `Chunk` tensors (`PARAM_LOWP`). Evicts/restores via `UntypedStorage.resize_(0 / nbytes)` + alias-tensor `copy_` for **zero autograd version bump** (100% compatible with `torch.utils.checkpoint`). |
| **Chunk State Machine** (Sec. 4.2) | [`patrickstar_mini/chunk.py`](patrickstar_mini/chunk.py) | Tracks `COMPUTE / HOLD / HOLD_AFTER_FWD / HOLD_AFTER_BWD / FREE` per tensor slice; a chunk is evictable iff zero slices are in `COMPUTE`. |
| **Runtime Memory Tracer** (Sec. 5) | [`patrickstar_mini/mem_tracer.py`](patrickstar_mini/mem_tracer.py) | Warm-up iter-0 profiles non-model memory $N_j = O_j - M_j$ and chunk access timeline; working iterations compute exact available model budget $A_{j+1} = L - \max(N_j, N_{j+1})$. |
| **Dynamic Memory Manager + Belady's OPT** (Sec. 6) | [`patrickstar_mini/mem_manager.py`](patrickstar_mini/mem_manager.py) | $O(\log T)$ binary-search Belady's OPT eviction prioritized by `HOLD_AFTER_BWD > HOLD_AFTER_FWD > HOLD`, plus multi-GPU **ZeRO-DP** `AllGather` / `ReduceScatter`. |
| **Device-Aware Hybrid CPU-GPU AdamW** (Sec. 7.2) | [`patrickstar_mini/hybrid_adam.py`](patrickstar_mini/hybrid_adam.py) | After warm-up, packs as many FP32 optimizer chunks (`master + m + v`) as fit into GPU margin space and keeps overflow chunks on CPU; runs mixed-precision decoupled AdamW per chunk. |
| **Zero-VRAM Init & Training Engine** | [`patrickstar_mini/engine.py`](patrickstar_mini/engine.py) | Chunk-by-chunk materialization from `torch.device("meta")` (peak init VRAM $\le 1$ chunk), forward/backward pre-hooks, and immediate gradient chunking via `register_post_accumulate_grad_hook`. |

---

## Quick Start

```bash
git clone https://github.com/feifeibear/patrickstar-mini.git
cd patrickstar-mini
pip install -e .
```

Wrap any huge PyTorch `nn.Module` in **10 lines**:

```python
import torch
from patrickstar_mini import PatrickStarConfig, PatrickStarEngine

# 1. Build a 13B / 30B model with 0 bytes of RAM/VRAM on meta device
with torch.device("meta"):
    model = build_my_large_llm()

# 2. Wrap with PatrickStarEngine (CMM + RuntimeMemTracer + Belady OPT + Hybrid AdamW)
engine = PatrickStarEngine(
    model,
    config=PatrickStarConfig(
        chunk_size=64 * 1024 * 1024,  # 64M elems/chunk (128 MiB in BF16)
        dtype=torch.bfloat16,
        gpu_mem_limit_gb=56.0,        # leave allocator headroom on a 72 GiB GPU
        enable_hybrid_adam=True,
        lr=1e-4,
    ),
)

# 3. Standard PyTorch training loop
loss = engine(input_ids, labels)
engine.backward(loss)
grad_norm = engine.step()
```

---

## Reproduce the Benchmarks

```bash
# 1. Reproduce Standard PyTorch OOM on 13B (single 72 GiB GPU)
python examples/train_large_llm.py --preset 13b --mode baseline --steps 2 --seq-len 512

# 2. Train 13B or 30B on the EXACT SAME single 72 GiB GPU with patrickstar-mini
python examples/train_large_llm.py --preset 13b --mode patrickstar --vram-limit-gb 56 --chunk-size-m 64 --steps 3 --seq-len 512
python examples/train_large_llm.py --preset 30b --mode patrickstar --vram-limit-gb 56 --chunk-size-m 64 --steps 2 --seq-len 512

# 3. Simulate a 16 GiB VRAM GPU with 7B
python examples/train_large_llm.py --preset 7b --mode baseline --vram-limit-gb 16 --enforce-cuda-fraction --steps 2
python examples/train_large_llm.py --preset 7b --mode patrickstar --vram-limit-gb 12 --chunk-size-m 32 --steps 3

# 4. Multi-GPU ZeRO-DP chunk sharding
torchrun --nproc_per_node=4 examples/train_large_llm.py --preset 13b --mode patrickstar --vram-limit-gb 56 --chunk-size-m 64
```

---

## Verification & Unit Tests

```bash
PYTHONPATH=. python -m pytest tests/test_patrickstar.py -v
```

All **5 unit tests** verify the core invariants without requiring a cluster:
1. `test_numerical_equivalence_with_forced_eviction` — 5 steps of forced per-layer eviction match standard PyTorch `AdamW` to `< 1e-5` (also verified on CUDA to `< 1e-4` over 36 forced evictions).
2. `test_activation_checkpointing_compatibility` — Full compatibility with `torch.utils.checkpoint(..., use_reentrant=False)`.
3. `test_belady_opt_and_mem_tracer` — Exact non-model memory tracking $N_j$ and Belady's OPT eviction order.
4. `test_meta_device_empty_weights_initialization` — Zero-overhead `meta` model materialization into chunks.
5. `test_zero_dp_two_rank_gloo` — Multi-rank ZeRO-DP chunk sharding + `AllGather` + `ReduceScatter` across 2 distributed ranks.

---

## Citation & References

This repository is an independent minimal re-implementation inspired by:

```bibtex
@article{fang2021patrickstar,
  title   = {PatrickStar: Parallel Training of Pre-trained Models via Chunk-based Memory Management},
  author  = {Jiarui Fang, Zilin Zhu, Shenggui Li, Hui Su, Yang Yu, Jie Zhou, Yang You},
  journal = {IEEE Transactions on Parallel and Distributed Systems (arXiv:2108.05818)},
  year    = {2021}
}
```

## License

[Apache License 2.0](LICENSE)
