"""PatrickStarEngine: PyTorch 2.x drop-in heterogeneous training engine (arXiv:2108.05818).

Usage:
    engine = PatrickStarEngine(model, config=PatrickStarConfig(chunk_size=16*1024*1024, gpu_mem_limit_gb=8.0))
    for batch in loader:
        loss = engine(batch)
        engine.backward(loss)
        grad_norm = engine.step()

Also provides `init_empty_weights()` so multi-billion-parameter PyTorch models can be
constructed on `meta` device and materialized directly into PatrickStar's CPU/GPU chunks
without ever exceeding GPU VRAM or 2x CPU RAM.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import torch
import torch.distributed as dist
import torch.nn as nn

from patrickstar_mini.chunk import Chunk, ChunkList, ChunkType, TensorState
from patrickstar_mini.config import PatrickStarConfig
from patrickstar_mini.hybrid_adam import HybridAdamW
from patrickstar_mini.mem_manager import DynamicMemManager
from patrickstar_mini.mem_tracer import RuntimeMemTracer


@contextmanager
def init_empty_weights() -> Iterator[None]:
    """Context manager to construct arbitrarily large PyTorch models on `meta` device (0 bytes)."""
    with torch.device("meta"):
        yield


class PatrickStarEngine(nn.Module):
    """Drop-in PyTorch 2.x wrapper implementing PatrickStar CMM + DMM + Hybrid AdamW + ZeRO-DP."""

    def __init__(
        self,
        model: nn.Module,
        config: PatrickStarConfig | None = None,
        process_group: dist.ProcessGroup | None = None,
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.config = config or PatrickStarConfig()
        self.compute_device = self.config.resolve_device()
        self.process_group = process_group

        if dist.is_initialized():
            self.world_size = dist.get_world_size(process_group)
            self.rank = dist.get_rank(process_group)
        else:
            self.world_size = 1
            self.rank = 0

        self.module = model
        self._hook_handles: list[Any] = []
        self._grad_buffers: dict[int, torch.Tensor] = {}
        self._chunk_grad_ready_count: dict[int, int] = {}
        self._reduced_comm_groups: set[int] = set()

        # 1. Materialize any `meta` buffers onto compute_device.
        self._materialize_buffers()

        # 2. Pack all trainable parameters in module/creation order into fixed-size PARAM_LOWP chunks.
        #    Track parent module & attribute name so `meta` parameters can be replaced chunk-by-chunk
        #    with peak GPU VRAM <= 1 single chunk (even for 30B+ parameter models!).
        param_owners: dict[int, list[tuple[nn.Module, str]]] = {}
        self._had_meta_params = False
        for mod in self.module.modules():
            for attr, p in list(mod._parameters.items()):
                if p is not None and p.requires_grad:
                    if p.device.type == "meta":
                        self._had_meta_params = True
                    param_owners.setdefault(id(p), []).append((mod, attr))

        self.param_chunks = ChunkList(
            chunk_type=ChunkType.PARAM_LOWP,
            chunk_size=self.config.chunk_size,
            dtype=self.config.dtype,
            compute_device=self.compute_device,
            world_size=self.world_size,
            rank=self.rank,
            pin_cpu_memory=self.config.pin_cpu_memory,
        )
        self.param_chunks.pack_parameters(self.module.named_parameters())

        # Initialize chunk backing buffers ONE CHUNK AT A TIME (peak GPU alloc <= 1 chunk!).
        for chunk in self.param_chunks.chunks:
            self._init_single_chunk(chunk, param_owners, init_std=init_std)

        # Move non-trainable parameters (if any) to compute_device
        for p in self.module.parameters():
            if not p.requires_grad:
                if p.device.type == "meta":
                    p.data = torch.zeros(p.shape, dtype=self.config.dtype, device=self.compute_device)
                else:
                    p.data = p.data.to(device=self.compute_device, dtype=self.config.dtype)

        # 3. Runtime Memory Tracer (Section 7.1) & Dynamic Memory Manager (Section 7.3)
        gpu_limit = self.config.resolve_gpu_mem_limit_bytes(self.compute_device)
        self.tracer = RuntimeMemTracer(
            gpu_mem_limit_bytes=gpu_limit,
            warmup_gpu_ratio=self.config.warmup_gpu_ratio,
        )
        self.mem_manager = DynamicMemManager(
            param_chunks=self.param_chunks,
            tracer=self.tracer,
            compute_device=self.compute_device,
            process_group=self.process_group,
        )

        # 4. Device-Aware Hybrid CPU-GPU AdamW (Section 7.2)
        self.optimizer = HybridAdamW(
            param_chunks=self.param_chunks,
            mem_manager=self.mem_manager,
            tracer=self.tracer,
            compute_device=self.compute_device,
            lr=self.config.lr,
            betas=self.config.betas,
            eps=self.config.eps,
            weight_decay=self.config.weight_decay,
            max_grad_norm=self.config.max_grad_norm,
            enable_hybrid_placement=self.config.enable_hybrid_adam,
            gpu_margin_ratio=self.config.gpu_margin_ratio,
            process_group=self.process_group,
        )

        # 5. Register PyTorch 2.x forward/backward/grad hooks on all parameter-owning modules
        self._register_hooks()

    def _materialize_buffers(self) -> None:
        for mod in self.module.modules():
            for name, buf in list(mod._buffers.items()):
                if buf is None:
                    continue
                if buf.device.type == "meta":
                    mod._buffers[name] = torch.zeros(buf.shape, dtype=buf.dtype, device=self.compute_device)
                elif buf.device != self.compute_device:
                    mod._buffers[name] = buf.to(self.compute_device)

    def _init_single_chunk(
        self,
        chunk: Chunk,
        param_owners: dict[int, list[tuple[nn.Module, str]]],
        init_std: float,
    ) -> None:
        """Materialize one chunk's CPU backup & 0-byte GPU storage views (peak GPU VRAM <= 1 chunk)."""
        if chunk.is_local:
            chunk.cpu_backup = chunk._alloc_cpu_backup(zero=True)
            if not self._had_meta_params:
                for pid, param in chunk.params.items():
                    sl = chunk.slices[pid]
                    if param.device.type != "meta":
                        chunk.cpu_backup.narrow(0, sl.offset, sl.numel).copy_(
                            param.detach().reshape(-1).to(device="cpu", dtype=chunk.dtype)
                        )
            else:
                gen = torch.Generator(device="cpu").manual_seed(42 + chunk.chunk_id)
                bound = init_std * 1.7320508
                chunk.cpu_backup.narrow(0, 0, chunk.used).uniform_(-bound, bound, generator=gen)
                # Initialize 1D norm weights cleanly to 1.0 for realistic loss scale
                for pid, sl in chunk.slices.items():
                    if len(sl.shape) == 1 and "norm" in sl.name:
                        chunk.cpu_backup.narrow(0, sl.offset, sl.numel).fill_(1.0)
            chunk._cpu_backup_valid = True

        # Allocate 1 temporary chunk on compute_device, bind views, then immediately resize storage to 0 bytes!
        chunk.device_payload = torch.empty(chunk.capacity, dtype=chunk.dtype, device=chunk.compute_device)
        new_slices = {}
        new_params = {}
        for old_pid, old_param in list(chunk.params.items()):
            sl = chunk.slices[old_pid]
            view = chunk.device_payload.narrow(0, sl.offset, sl.numel).view(sl.shape)
            if old_param.device.type == "meta":
                new_param = nn.Parameter(view, requires_grad=True)
                for mod, attr in param_owners.get(old_pid, []):
                    mod._parameters[attr] = new_param
                new_pid = id(new_param)
                sl.param_id = new_pid
                new_slices[new_pid] = sl
                new_params[new_pid] = new_param
                self.param_chunks.param_to_chunk.pop(old_pid, None)
                self.param_chunks.param_to_chunk[new_pid] = chunk
            else:
                old_param.data = view
                new_slices[old_pid] = sl
                new_params[old_pid] = old_param
        chunk.slices = new_slices
        chunk.params = new_params
        chunk.device_payload.untyped_storage().resize_(0)
        chunk._resident_on_device = False

    def _module_own_chunks(self, mod: nn.Module) -> list[Chunk]:
        chunks: list[Chunk] = []
        seen: set[int] = set()
        for p in mod.parameters(recurse=False):
            if p.requires_grad and id(p) in self.param_chunks.param_to_chunk:
                c = self.param_chunks.param_to_chunk[id(p)]
                if c.chunk_id not in seen:
                    seen.add(c.chunk_id)
                    chunks.append(c)
        return chunks

    def _register_hooks(self) -> None:
        for mod in self.module.modules():
            own_params = [p for p in mod.parameters(recurse=False) if p.requires_grad]
            if not own_params:
                continue
            own_chunks = self._module_own_chunks(mod)

            def _make_fwd_pre(params: list[nn.Parameter], chunks: list[Chunk]):
                def hook(_m: nn.Module, _inputs: Any) -> None:
                    self.mem_manager.access_chunks(chunks)
                    for c in chunks:
                        c.pin_count += 1
                    for p in params:
                        self.param_chunks.get_chunk(p).set_tensor_state(id(p), TensorState.COMPUTE)
                return hook

            def _make_fwd_post(params: list[nn.Parameter], chunks: list[Chunk]):
                def hook(_m: nn.Module, _inputs: Any, _output: Any) -> None:
                    for p in params:
                        self.param_chunks.get_chunk(p).set_tensor_state(id(p), TensorState.HOLD_AFTER_FWD)
                    for c in chunks:
                        c.pin_count = max(0, c.pin_count - 1)
                    self.mem_manager.release_remote_chunks(chunks)
                return hook

            def _make_bwd_pre(params: list[nn.Parameter], chunks: list[Chunk]):
                def hook(_m: nn.Module, _grad_outputs: Any) -> None:
                    self.mem_manager.access_chunks(chunks)
                    for c in chunks:
                        c.pin_count += 1
                    for p in params:
                        self.param_chunks.get_chunk(p).set_tensor_state(id(p), TensorState.COMPUTE)
                return hook

            def _make_bwd_post(params: list[nn.Parameter], chunks: list[Chunk]):
                def hook(_m: nn.Module, _grad_inputs: Any, _grad_outputs: Any) -> None:
                    for p in params:
                        self.param_chunks.get_chunk(p).set_tensor_state(id(p), TensorState.HOLD_AFTER_BWD)
                    for c in chunks:
                        c.pin_count = max(0, c.pin_count - 1)
                    self.mem_manager.release_remote_chunks(chunks)
                return hook

            self._hook_handles.append(mod.register_forward_pre_hook(_make_fwd_pre(own_params, own_chunks)))
            self._hook_handles.append(mod.register_forward_hook(_make_fwd_post(own_params, own_chunks)))
            self._hook_handles.append(mod.register_full_backward_pre_hook(_make_bwd_pre(own_params, own_chunks)))
            self._hook_handles.append(mod.register_full_backward_hook(_make_bwd_post(own_params, own_chunks)))

        # Per-parameter post-accumulate-grad hook (PyTorch 2.1+ native):
        # Immediately moves/accumulates param.grad into the chunk's compact CPU/GPU grad buffer
        # and frees param.grad so GPU gradient memory stays bounded to a single layer!
        for _name, param in self.module.named_parameters():
            if not param.requires_grad:
                continue
            chunk = self.param_chunks.get_chunk(param)
            pid = id(param)

            def _make_grad_hook(c: Chunk, p_id: int):
                def grad_hook(p: nn.Parameter) -> None:
                    g = p.grad
                    if g is None:
                        return
                    sl = c.slices[p_id]
                    # Allocate grad buffer on CPU (or GPU if ZeRO ReduceScatter will run on GPU)
                    buf = self._grad_buffers.get(c.chunk_id)
                    if buf is None:
                        grad_dev = self.compute_device if self.world_size > 1 else torch.device("cpu")
                        buf = torch.zeros(c.capacity, dtype=self.config.dtype, device=grad_dev)
                        self._grad_buffers[c.chunk_id] = buf
                    flat_g = g.detach().reshape(-1).to(device=buf.device, dtype=self.config.dtype)
                    buf.narrow(0, sl.offset, sl.numel).add_(flat_g)
                    # Immediately release PyTorch's temporary GPU param.grad tensor!
                    p.grad = None
                    c.set_tensor_state(p_id, TensorState.HOLD_AFTER_BWD)

                    self._chunk_grad_ready_count[c.chunk_id] = self._chunk_grad_ready_count.get(c.chunk_id, 0) + 1
                    if self.world_size > 1:
                        self._maybe_reduce_scatter_group(c.comm_group_id)
                return grad_hook

            self._hook_handles.append(param.register_post_accumulate_grad_hook(_make_grad_hook(chunk, pid)))

    def _maybe_reduce_scatter_group(self, group_id: int) -> None:
        """In ZeRO-DP, ReduceScatter gradients across ranks as soon as a comm group completes bwd."""
        if group_id in self._reduced_comm_groups:
            return
        grp = self.param_chunks.comm_groups[group_id]
        for c in grp:
            if self._chunk_grad_ready_count.get(c.chunk_id, 0) < len(c.slices):
                return
        self._reduced_comm_groups.add(group_id)

        same_cap = len(grp) == self.world_size and len({x.capacity for x in grp}) == 1
        if same_cap:
            in_list = [
                self._grad_buffers.get(
                    x.chunk_id,
                    torch.zeros(x.capacity, dtype=self.config.dtype, device=self.compute_device),
                )
                for x in grp
            ]
            local_chunk = next(x for x in grp if x.is_local)
            out_buf = torch.empty(local_chunk.capacity, dtype=self.config.dtype, device=self.compute_device)
            if dist.get_backend(self.process_group) == "gloo":
                # Gloo has no reduce_scatter or ReduceOp.AVG: fall back to per-chunk reduce(SUM)
                for x, g in zip(grp, in_list):
                    dist.reduce(g, dst=x.owner_rank, op=dist.ReduceOp.SUM, group=self.process_group)
                    if x.is_local:
                        out_buf.copy_(g).div_(self.world_size)
            else:
                dist.reduce_scatter(out_buf, in_list, op=dist.ReduceOp.SUM, group=self.process_group)
                out_buf.div_(self.world_size)
            self.mem_manager.stats.reduce_scatter_count += 1
            # Keep only the local chunk's reduced gradient (offload to CPU if optimizer state is on CPU)
            for x in grp:
                self._grad_buffers.pop(x.chunk_id, None)
            os_dev = self.optimizer.states[local_chunk.chunk_id].device
            self._grad_buffers[local_chunk.chunk_id] = out_buf.to(os_dev)
        else:
            for x in grp:
                g = self._grad_buffers.get(
                    x.chunk_id,
                    torch.zeros(x.capacity, dtype=self.config.dtype, device=self.compute_device),
                )
                dist.reduce(g, dst=x.owner_rank, op=dist.ReduceOp.SUM, group=self.process_group)
                self.mem_manager.stats.reduce_scatter_count += 1
                if x.is_local:
                    g.div_(self.world_size)
                    os_dev = self.optimizer.states[x.chunk_id].device
                    self._grad_buffers[x.chunk_id] = g.to(os_dev)
                else:
                    self._grad_buffers.pop(x.chunk_id, None)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        self.tracer.start_iteration()
        self._grad_buffers.clear()
        self._chunk_grad_ready_count.clear()
        self._reduced_comm_groups.clear()
        self.mem_manager.stats.reset()
        for c in self.param_chunks.chunks:
            c.set_all_states(TensorState.HOLD)
        return self.module(*args, **kwargs)

    def backward(self, loss: torch.Tensor) -> None:
        loss.backward()
        # Flush any ZeRO-DP comm groups that had unused parameters (e.g. tied or conditional branches)
        if self.world_size > 1:
            for g_idx, grp in enumerate(self.param_chunks.comm_groups):
                if g_idx in self._reduced_comm_groups:
                    continue
                for c in grp:
                    self._chunk_grad_ready_count[c.chunk_id] = len(c.slices)
                self._maybe_reduce_scatter_group(g_idx)

    def step(self) -> float:
        """Finish tracer iteration, run device-aware OS placement after warm-up, and step HybridAdamW."""
        was_warmup = self.tracer.is_warmup
        self.tracer.finish_iteration()
        if was_warmup:
            # Evict evictable param chunks before placing GPU-margin optimizer states
            self.mem_manager.evict_all_evictable()
            if self.compute_device.type == "cuda":
                torch.cuda.empty_cache()
            self.optimizer.place_optimizer_states()

        grad_norm = self.optimizer.step(self._grad_buffers)
        self._grad_buffers.clear()
        return grad_norm

    def summary(self) -> dict[str, Any]:
        total_params = sum(c.used for c in self.param_chunks.chunks)
        return {
            "world_size": self.world_size,
            "rank": self.rank,
            "total_params": total_params,
            "num_chunks": len(self.param_chunks.chunks),
            "num_local_chunks": len(self.param_chunks.local_chunks()),
            "chunk_size_elems": self.config.chunk_size,
            "gpu_os_chunks": self.optimizer.num_gpu_os_chunks,
            "cpu_os_chunks": self.optimizer.num_cpu_os_chunks,
            "peak_non_model_mib": round(self.tracer.peak_non_model_bytes / (1024**2), 2),
            "h2d_mib": round(self.mem_manager.stats.h2d_bytes / (1024**2), 2),
            "d2h_mib": round(self.mem_manager.stats.d2h_bytes / (1024**2), 2),
            "evictions": self.mem_manager.stats.eviction_count,
            "all_gathers": self.mem_manager.stats.all_gather_count,
            "reduce_scatters": self.mem_manager.stats.reduce_scatter_count,
        }
