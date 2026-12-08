"""Device-Aware Hybrid CPU-GPU AdamW Optimizer (Section 7.2 of arXiv:2108.05818).

For each local parameter chunk owned by this rank:
- Maintains FP32 master weights (`param_fp32`), 1st moment (`m`), and 2nd moment (`v`).
- After the warm-up iteration (once `RuntimeMemTracer.peak_non_model_bytes` is known),
  places as many local optimizer chunks into GPU margin space as fit within
  `gpu_margin_ratio * (L - peak_non_model_data - resident_param_bytes)`, and places the
  remaining optimizer chunks on CPU.
- During `step()`:
  - GPU-resident optimizer chunks execute vectorized AdamW directly on GPU (zero PCIe OS traffic).
  - CPU-resident optimizer chunks execute vectorized AdamW directly on CPU (moving only the
    compact low-precision gradient, never moving 12 B/param FP32 master/m/v to GPU).
"""
from __future__ import annotations

import math
import torch
import torch.distributed as dist

from patrickstar_mini.chunk import Chunk, ChunkList
from patrickstar_mini.mem_manager import DynamicMemManager
from patrickstar_mini.mem_tracer import RuntimeMemTracer


class _OptimizerChunkState:
    """Holds FP32 master weight, Adam m, and Adam v for a single local PARAM_LOWP Chunk."""

    def __init__(self, param_chunk: Chunk, device: torch.device) -> None:
        self.param_chunk = param_chunk
        self.used = param_chunk.used
        self.device = device

        # Initialize FP32 master weights from param_chunk.cpu_backup
        assert param_chunk.cpu_backup is not None
        self.fp32_param = param_chunk.cpu_backup.narrow(0, 0, self.used).to(device=device, dtype=torch.float32).clone()
        self.exp_avg = torch.zeros(self.used, dtype=torch.float32, device=device)
        self.exp_avg_sq = torch.zeros(self.used, dtype=torch.float32, device=device)

    @property
    def nbytes(self) -> int:
        # 3 FP32 buffers: master + m + v = 12 bytes/param
        return self.used * 4 * 3

    def move_to(self, target_device: torch.device) -> None:
        if self.device == target_device:
            return
        self.fp32_param = self.fp32_param.to(target_device)
        self.exp_avg = self.exp_avg.to(target_device)
        self.exp_avg_sq = self.exp_avg_sq.to(target_device)
        self.device = target_device


class HybridAdamW:
    """Device-aware Hybrid CPU-GPU AdamW operating on PatrickStar local Chunks."""

    def __init__(
        self,
        param_chunks: ChunkList,
        mem_manager: DynamicMemManager,
        tracer: RuntimeMemTracer,
        compute_device: torch.device,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        max_grad_norm: float | None = 1.0,
        enable_hybrid_placement: bool = True,
        gpu_margin_ratio: float = 0.80,
        process_group: dist.ProcessGroup | None = None,
    ) -> None:
        self.param_chunks = param_chunks
        self.mem_manager = mem_manager
        self.tracer = tracer
        self.compute_device = compute_device
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.max_grad_norm = max_grad_norm
        self.enable_hybrid_placement = enable_hybrid_placement
        self.gpu_margin_ratio = gpu_margin_ratio
        self.process_group = process_group

        self.step_count: int = 0
        self._placement_done: bool = False

        # Start all optimizer states on CPU during warm-up so iteration 0 never OOMs.
        self.states: dict[int, _OptimizerChunkState] = {}
        for chunk in param_chunks.local_chunks():
            self.states[chunk.chunk_id] = _OptimizerChunkState(chunk, device=torch.device("cpu"))

    @property
    def num_gpu_os_chunks(self) -> int:
        return sum(1 for st in self.states.values() if st.device.type == "cuda")

    @property
    def num_cpu_os_chunks(self) -> int:
        return sum(1 for st in self.states.values() if st.device.type == "cpu")

    def place_optimizer_states(self) -> tuple[int, int]:
        """Run Section 7.2 device-aware placement using warm-up tracer's GPU margin space.

        Returns `(num_gpu_chunks, num_cpu_chunks)`.
        """
        if self._placement_done:
            return self.num_gpu_os_chunks, self.num_cpu_os_chunks
        self._placement_done = True

        if not self.enable_hybrid_placement or self.compute_device.type != "cuda":
            self.mem_manager.pinned_os_gpu_bytes = 0
            return self.num_gpu_os_chunks, self.num_cpu_os_chunks

        # Reserve space for peak non-model activations + working set of active param chunks + allocator headroom
        working_set_bytes = max((c.nbytes for c in self.param_chunks.chunks), default=0) * 4
        cur_alloc = int(torch.cuda.memory_allocated(self.compute_device))
        raw_margin = self.tracer.gpu_margin_bytes(resident_param_bytes=working_set_bytes + cur_alloc)
        margin = int(raw_margin * self.gpu_margin_ratio)
        placed_bytes = 0
        for cid in sorted(self.states.keys()):
            st = self.states[cid]
            if placed_bytes + st.nbytes <= margin:
                st.move_to(self.compute_device)
                placed_bytes += st.nbytes
            else:
                st.move_to(torch.device("cpu"))

        self.mem_manager.pinned_os_gpu_bytes = placed_bytes
        return self.num_gpu_os_chunks, self.num_cpu_os_chunks

    @torch.no_grad()
    def step(self, local_grad_buffers: dict[int, torch.Tensor]) -> float:
        """Apply decoupled AdamW update to all local chunks and sync back to `PARAM_LOWP`.

        Args:
            local_grad_buffers: mapping `chunk_id -> 1D gradient tensor` (length `>= chunk.used`)
                for every local chunk owned by this rank.
        Returns:
            Global gradient L2 norm before clipping.
        """
        self.step_count += 1
        beta1, beta2 = self.betas
        bc1 = 1.0 - beta1**self.step_count
        bc2 = 1.0 - beta2**self.step_count

        # 1. Compute global gradient L2 norm across all local chunks (+ all_reduce if ZeRO-DP)
        total_norm_sq = 0.0
        for cid, st in self.states.items():
            g = local_grad_buffers.get(cid)
            if g is None:
                continue
            g_used = g.narrow(0, 0, st.used).float()
            total_norm_sq += float(torch.dot(g_used, g_used).item())

        if self.param_chunks.world_size > 1 and dist.is_initialized():
            t_sq = torch.tensor([total_norm_sq], dtype=torch.float64, device=self.compute_device)
            dist.all_reduce(t_sq, op=dist.ReduceOp.SUM, group=self.process_group)
            total_norm_sq = float(t_sq.item())

        total_norm = math.sqrt(total_norm_sq)
        clip_coef = 1.0
        if self.max_grad_norm is not None and self.max_grad_norm > 0.0 and total_norm > self.max_grad_norm:
            clip_coef = self.max_grad_norm / (total_norm + 1e-6)

        # 2. Update each local chunk on its assigned device (GPU margin vs CPU)
        for cid, st in self.states.items():
            g = local_grad_buffers.get(cid)
            if g is None:
                continue
            g_fp32 = g.narrow(0, 0, st.used).to(device=st.device, dtype=torch.float32)
            if clip_coef < 1.0:
                g_fp32 = g_fp32 * clip_coef

            # Decoupled AdamW weight decay
            if self.weight_decay != 0.0:
                st.fp32_param.mul_(1.0 - self.lr * self.weight_decay)

            st.exp_avg.mul_(beta1).add_(g_fp32, alpha=1.0 - beta1)
            st.exp_avg_sq.mul_(beta2).addcmul_(g_fp32, g_fp32, value=1.0 - beta2)

            denom = (st.exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(self.eps)
            step_size = self.lr / bc1
            st.fp32_param.addcdiv_(st.exp_avg, denom, value=-step_size)

            # Sync updated FP32 master weights back into the PARAM_LOWP chunk
            st.param_chunk.update_from_fp32(st.fp32_param)

        return total_norm
