"""Dynamic Memory Manager (DMM) for PatrickStar (Section 6.2 & 7.3 of arXiv:2108.05818).

Handles:
1. On-demand loading of parameter chunks to the compute device before operator execution.
2. Belady's OPT chunk eviction (evicting the GPU-resident evictable chunk with the longest
   future reference distance as recorded by `RuntimeMemTracer`).
3. ZeRO-DP chunk-based AllGather (for remote chunks in a communication group) and
   ReduceScatter (for gradient chunks after backward).
4. Live telemetry of H2D bytes, D2H bytes, and eviction counts.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.distributed as dist

from patrickstar_mini.chunk import Chunk, ChunkList, TensorState
from patrickstar_mini.mem_tracer import RuntimeMemTracer


@dataclass
class TransferStats:
    h2d_bytes: int = 0
    d2h_bytes: int = 0
    eviction_count: int = 0
    all_gather_count: int = 0
    reduce_scatter_count: int = 0

    def reset(self) -> None:
        self.h2d_bytes = 0
        self.d2h_bytes = 0
        self.eviction_count = 0
        self.all_gather_count = 0
        self.reduce_scatter_count = 0


class DynamicMemManager:
    """Orchestrates heterogeneous CPU-GPU chunk residency using Belady's OPT eviction."""

    def __init__(
        self,
        param_chunks: ChunkList,
        tracer: RuntimeMemTracer,
        compute_device: torch.device,
        process_group: dist.ProcessGroup | None = None,
    ) -> None:
        self.param_chunks = param_chunks
        self.tracer = tracer
        self.compute_device = compute_device
        self.process_group = process_group
        self.world_size = param_chunks.world_size
        self.rank = param_chunks.rank
        self.stats = TransferStats()

        # Extra model bytes currently pinned on GPU outside param_chunks (e.g., GPU-resident Adam OS)
        self.pinned_os_gpu_bytes: int = 0

    def current_overall_gpu_bytes(self) -> int:
        if self.compute_device.type == "cuda":
            return int(torch.cuda.memory_allocated(self.compute_device))
        # CPU simulation mode: approximate overall memory as resident chunks + pinned OS
        return self.current_model_gpu_bytes()

    def current_model_gpu_bytes(self) -> int:
        return self.param_chunks.resident_bytes() + self.pinned_os_gpu_bytes

    def _evict_for_space(self, needed_bytes: int, protected_ids: set[int]) -> None:
        """Evict GPU-resident evictable chunks using Belady's OPT until `needed_bytes` fits."""
        if needed_bytes <= 0:
            return
        cur_moment = self.tracer.current_moment
        avail = self.tracer.available_model_gpu_bytes(cur_moment)
        cur_model = self.current_model_gpu_bytes()
        to_free = (cur_model + needed_bytes) - avail
        if self.compute_device.type == "cuda" and self.world_size == 1:
            cur_cuda = int(torch.cuda.memory_allocated(self.compute_device))
            # Leave 5% safety headroom below hard limit for CUDA allocator fragmentation
            safe_limit = int(self.tracer.gpu_mem_limit_bytes * 0.95)
            to_free = max(to_free, (cur_cuda + needed_bytes) - safe_limit)
        if to_free <= 0:
            return

        # Gather evictable candidates, ranked by (state_priority, next_use_moment) descending.
        # Higher state_priority means safer/better to evict first (HOLD_AFTER_BWD > HOLD_AFTER_FWD > HOLD).
        state_prio = {
            TensorState.FREE: 4,
            TensorState.HOLD_AFTER_BWD: 3,
            TensorState.HOLD_AFTER_FWD: 2,
            TensorState.HOLD: 1,
        }
        candidates: list[tuple[float, int, Chunk]] = []
        for c in self.param_chunks.chunks:
            if c.chunk_id in protected_ids:
                continue
            if not c.is_evictable:
                continue
            next_use = self.tracer.next_use_moment(c.chunk_id, after_moment=cur_moment)
            # Primary key: furthest future use (Belady's OPT); tie-breaker: state priority
            candidates.append((next_use, state_prio.get(c.state, 0), c))

        candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)

        freed = 0
        for _next_use, _prio, chunk in candidates:
            if freed >= to_free:
                break
            d2h = chunk.evict_to_cpu(save_back=False)
            self.stats.d2h_bytes += d2h
            self.stats.eviction_count += 1
            freed += chunk.nbytes

    def access_chunks(self, chunks: list[Chunk]) -> None:
        """Ensure all `chunks` (and their ZeRO comm groups if distributed) are resident on GPU.

        Records the execution moment in `RuntimeMemTracer`, runs Belady's OPT eviction if
        needed, loads local chunks from pinned CPU memory, and AllGathers remote chunks.
        """
        # Deduplicate while preserving order
        seen: set[int] = set()
        unique_chunks: list[Chunk] = []
        for c in chunks:
            if c.chunk_id not in seen:
                seen.add(c.chunk_id)
                unique_chunks.append(c)

        # Record runtime memory moment BEFORE loading new chunks
        self.tracer.record_moment(
            chunk_ids=[c.chunk_id for c in unique_chunks],
            overall_gpu_bytes=self.current_overall_gpu_bytes(),
            model_data_gpu_bytes=self.current_model_gpu_bytes(),
        )

        # Determine all chunks that must be resident (in ZeRO-DP, full comm group for AllGather)
        if self.world_size == 1:
            needed_chunks = unique_chunks
        else:
            needed_chunks = []
            seen_g: set[int] = set()
            for c in unique_chunks:
                if c.is_resident:
                    needed_chunks.append(c)
                    continue
                if c.comm_group_id not in seen_g:
                    seen_g.add(c.comm_group_id)
                    needed_chunks.extend(self.param_chunks.get_comm_group(c))

        protected = {c.chunk_id for c in needed_chunks}
        missing_bytes = sum(c.nbytes for c in needed_chunks if not c.is_resident)
        if missing_bytes > 0:
            self._evict_for_space(missing_bytes, protected_ids=protected)

        if self.world_size == 1:
            for c in unique_chunks:
                if not c.is_resident:
                    h2d = c.load_to_device(non_blocking=False)
                    self.stats.h2d_bytes += h2d
        else:
            self._fetch_comm_groups_zero(unique_chunks)

    def _fetch_comm_groups_zero(self, chunks: list[Chunk]) -> None:
        """ZeRO-DP AllGather for each communication group containing a non-resident chunk (Sec. 6.2)."""
        fetched_groups: set[int] = set()
        for c in chunks:
            if c.comm_group_id in fetched_groups:
                continue
            # Synchronize residency flag across ranks so collectives are 100% deadlock-free
            need_flag = torch.tensor([0 if c.is_resident else 1], dtype=torch.int32, device=self.compute_device)
            dist.all_reduce(need_flag, op=dist.ReduceOp.MAX, group=self.process_group)
            if int(need_flag.item()) == 0:
                continue
            grp = self.param_chunks.get_comm_group(c)
            fetched_groups.add(c.comm_group_id)

            # Check if all chunks in the group have identical capacity (standard fast path)
            same_cap = len(grp) == self.world_size and len({x.capacity for x in grp}) == 1
            if same_cap:
                local_chunk = next(x for x in grp if x.is_local)
                if not local_chunk.is_resident:
                    self.stats.h2d_bytes += local_chunk.load_to_device(non_blocking=False)
                for x in grp:
                    if not x.is_resident:
                        x.load_to_device(non_blocking=False)
                out_list = [x.device_payload for x in grp]
                dist.all_gather(out_list, local_chunk.device_payload, group=self.process_group)
                self.stats.all_gather_count += 1
            else:
                # Tail group or oversized parameter chunk: broadcast each chunk from its owner_rank
                for x in grp:
                    if not x.is_resident:
                        h2d = x.load_to_device(non_blocking=False)
                        if x.is_local:
                            self.stats.h2d_bytes += h2d
                    dist.broadcast(x.device_payload, src=x.owner_rank, group=self.process_group)
                    self.stats.all_gather_count += 1

    def release_remote_chunks(self, chunks: list[Chunk]) -> None:
        """Immediately free remote chunks in ZeRO-DP once their operator finishes (Section 6.2)."""
        if self.world_size <= 1:
            return
        for c in chunks:
            if not c.is_local and c.is_evictable:
                c.evict_to_cpu(save_back=False)

    def evict_all_evictable(self) -> None:
        """Evict all evictable parameter chunks (e.g. before optimizer step when VRAM is tight)."""
        for c in self.param_chunks.chunks:
            if c.is_evictable:
                d2h = c.evict_to_cpu(save_back=False)
                self.stats.d2h_bytes += d2h
                self.stats.eviction_count += 1
