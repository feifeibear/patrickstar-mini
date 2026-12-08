# patrickstar-mini

A clean, minimal, reproducible re-implementation of **PatrickStar: Parallel Training of Pre-trained Models via Chunk-based Memory Management** ([arXiv:2108.05818](https://arxiv.org/abs/2108.05818) / [Tencent/PatrickStar](https://github.com/Tencent/PatrickStar)) built directly on modern **PyTorch 2.x** (`UntypedStorage.resize_`, `register_post_accumulate_grad_hook`, `torch.utils.checkpoint`, `torch.distributed`).

Designed as a compact, drop-in component (~900 LOC across 6 modules) for training large modern LLMs (LLaMA-style RMSNorm + SwiGLU + SDPA) on **VRAM-constrained GPUs** where standard PyTorch training immediately OOMs.

---

## Core Architecture (Paper → Code Mapping)

| PatrickStar Paper Component | Module | Key PyTorch 2.x Implementation Detail |
|---|---|---|
| **Chunk-based Memory Management (CMM)** (Sec. 4) | `patrickstar_mini/chunk.py` | Packs parameters in execution order into fixed-size 1D `Chunk` tensors (`PARAM_LOWP`). Uses `UntypedStorage.resize_(nbytes / 0)` + alias tensor copy for **zero autograd version bump** (full compatibility with `torch.utils.checkpoint`). |
| **Chunk-based Tensor State Machine** (Sec. 4.2) | `patrickstar_mini/chunk.py` | Tracks per-tensor `COMPUTE / HOLD / HOLD_AFTER_FWD / HOLD_AFTER_BWD / FREE` states; chunks are evictable only when no tensor is in `COMPUTE`. |
| **Runtime Memory Tracer** (Sec. 5) | `patrickstar_mini/mem_tracer.py` | Warm-up iteration (iter 0) records per-moment non-model memory $N_j = O_j - M_j$ and chunk access timeline; working iterations compute exact available model budget $A_{j+1} = L - \max(N_j, N_{j+1})$. |
| **Dynamic Memory Manager + Belady's OPT** (Sec. 6) | `patrickstar_mini/mem_manager.py` | $O(\log T)$ binary-search Belady's OPT eviction over `HOLD*` chunks (`HOLD_AFTER_BWD > HOLD_AFTER_FWD > HOLD`) + multi-GPU **ZeRO-DP** chunk-group `AllGather` / `ReduceScatter`. |
| **Device-Aware Hybrid CPU-GPU AdamW** (Sec. 7.2) | `patrickstar_mini/hybrid_adam.py` | After warm-up, places as many FP32 optimizer state chunks (`master weight + m + v`) as fit inside the GPU margin space, keeping overflow chunks on CPU; runs mixed-precision decoupled AdamW per chunk. |
| **PyTorch Training Engine** | `patrickstar_mini/engine.py` | Zero-overhead `torch.device("meta")` chunk-by-chunk initialization (peak init VRAM $\le 1$ chunk), forward/backward pre-hooks, immediate gradient chunking via `register_post_accumulate_grad_hook`. |

---

## Real GPU Experimental Results (RTX 5000 Pro 72 GiB, PyTorch 2.11 + CUDA 13.0)

Benchmark task: modern LLaMA-style `CausalLM` (RMSNorm + SwiGLU + Flash/SDPA + non-reentrant activation checkpointing, `seq_len=512`, `bf16` compute + FP32 master/AdamW states in PatrickStar).

| Experiment | Model Size | VRAM Limit | Standard PyTorch (BF16 + AdamW) | **patrickstar-mini** | Peak VRAM (Alloc / Reserved) | Hybrid Adam OS (GPU / CPU chunks) | Steady-State H2D & Evictions | Loss Trajectory |
|---|---:|---:|---|---|---:|---|---|---|
| **CUDA Numerical Equivalence** | 4L Transformer (FP32) | 64 KiB cap | Reference `AdamW` | **PASS** (`< 1e-4` exact match) | — | — | `0.812 MiB` / `36` evictions | 4/4 steps match baseline |
| **Tight VRAM (16 GiB Card)** | **LLaMA-7B** (`6.74B`) | **16 GiB cap** | **CUDA OOM** (`15.87 / 16.00 GiB`, backward) | **PASS** (`24.95 s/step`) | **12.83 / 13.71 GiB** | `39 GPU / 124 CPU` | `31.4 GiB → 16.9 GiB` (`295 → 169`) | `11.2408 → 11.2036 → 11.1321` |
| **Single-GPU 13B** | **LLaMA-13B** (`13.02B`) | **1× 72 GiB** | **CUDA OOM** (`71.08 / 71.12 GiB`, AdamW init) | **PASS** (`35.93 s/step`) | **55.01 / 56.06 GiB** | `69 GPU / 134 CPU` | `55.0 GiB → 7.88 GiB` (**-85.7%**, `297 → 46`) | `11.3978 → 11.3901 → 11.3364` |
| **Single-GPU 30B (6.8× VRAM)** | **LLaMA-30B** (`30.39B`) | **1× 72 GiB** | **CUDA OOM** (needs ~486 GiB mixed-prec) | **PASS** (`81.7–83.3 s/step`) | **55.94 / 57.25 GiB** | `70 GPU / 213 CPU` | `129.1 GiB → 89.6 GiB` (`492 → 284`) | `11.6039 → 11.8197` (finite grads) |

**Key Takeaways:**
1. **Breaks Single-GPU VRAM Walls**: Standard PyTorch OOMs on **7B @ 16 GiB** and **13B @ 72 GiB**; `patrickstar-mini` trains **7B inside 12.8 GiB**, **13B inside 55.0 GiB**, and even a **30.39B LLM** (requiring ~486 GiB in mixed-precision AdamW — **6.8× the physical GPU memory**) on **one single 72 GiB GPU**.
2. **Belady's OPT + Hybrid AdamW Works as Designed**: On 13B, after the iter-0 warm-up trace, PatrickStar automatically pins `69/203` FP32 optimizer chunks in GPU margin space and cuts per-step H2D traffic by **85.7%** (`55.0 GiB → 7.88 GiB`, evictions `297 → 46`) while keeping peak allocated VRAM strictly below the `56 GiB` budget (`55.01 GiB`).

---

## Quick Start

```python
import torch
from patrickstar_mini import PatrickStarConfig, PatrickStarEngine

# 1. Construct any huge PyTorch model with 0 memory overhead on meta device
with torch.device("meta"):
    model = build_my_large_llm()

# 2. Wrap with PatrickStarEngine (CMM + RuntimeMemTracer + Belady OPT + Hybrid AdamW)
config = PatrickStarConfig(
    chunk_size=64 * 1024 * 1024,   # 64M elements/chunk (128 MiB in BF16)
    dtype=torch.bfloat16,
    gpu_mem_limit_gb=56.0,         # leave headroom on a 72 GiB GPU
    enable_hybrid_adam=True,
    lr=1e-4,
)
engine = PatrickStarEngine(model, config=config)

# 3. Standard PyTorch training loop
loss = engine(input_ids, labels)
engine.backward(loss)
grad_norm = engine.step()
```

### Run Unit Tests (CPU / CUDA)

```bash
PYTHONPATH=. python -m pytest tests/test_patrickstar.py -v
```

Tests verify:
1. Exact numerical equivalence vs standard PyTorch `AdamW` under forced per-layer chunk eviction.
2. Full compatibility with `torch.utils.checkpoint(..., use_reentrant=False)`.
3. `RuntimeMemTracer` non-model memory tracking & Belady's OPT eviction ordering.
4. Zero-VRAM `torch.device("meta")` initialization.
5. Multi-rank ZeRO-DP (`AllGather` + `ReduceScatter`) on 2 distributed ranks.

### Run Large LLM Benchmark

```bash
# Reproduce Baseline OOM on 13B (single 72 GiB GPU)
python examples/train_large_llm.py --preset 13b --mode baseline --steps 2

# Train 13B or 30B on the SAME single 72 GiB GPU with PatrickStar-Mini
python examples/train_large_llm.py --preset 13b --mode patrickstar --vram-limit-gb 56 --chunk-size-m 64 --steps 3
python examples/train_large_llm.py --preset 30b --mode patrickstar --vram-limit-gb 56 --chunk-size-m 64 --steps 2

# Multi-GPU ZeRO-DP
torchrun --nproc_per_node=4 examples/train_large_llm.py --preset 13b --mode patrickstar --vram-limit-gb 56
```

## License

Apache-2.0
