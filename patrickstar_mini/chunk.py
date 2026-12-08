"""Chunk-based Memory Management (CMM) primitives for PatrickStar (Section 6 of arXiv:2108.05818).

Key PyTorch 2.x design:
- Each `PARAM_LOWP` Chunk owns a persistent 1D `device_payload` on the compute device whose
  `UntypedStorage` is dynamically resized (`resize_(nbytes)` on load, `resize_(0)` on eviction),
  paired with a pinned CPU `cpu_backup` buffer (for local chunks).
- Member `nn.Parameter.data` views always point into `device_payload`'s storage.
- Restoring `device_payload` via a fresh alias tensor sharing the same `UntypedStorage` avoids
  bumping PyTorch's autograd version counter, keeping standard autograd AND activation
  checkpointing 100% compatible with mid-iteration GPU<->CPU chunk eviction!
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Iterable

import torch


class TensorState(Enum):
    """Lifecycle states of a tensor inside a Chunk (PatrickStar Section 6.1.2)."""

    FREE = auto()
    COMPUTE = auto()
    HOLD = auto()
    HOLD_AFTER_FWD = auto()
    HOLD_AFTER_BWD = auto()


class ChunkType(Enum):
    """Semantic role of a ChunkList."""

    PARAM_LOWP = "param_lowp"   # bf16 / fp16 / fp32 forward & backward parameters
    GRAD_LOWP = "grad_lowp"     # accumulated low-precision gradients
    PARAM_FP32 = "param_fp32"   # FP32 master weights (local chunks only in ZeRO-DP)
    OS_M = "os_m"               # Adam 1st moment (FP32, local chunks only)
    OS_V = "os_v"               # Adam 2nd moment (FP32, local chunks only)


@dataclass
class TensorSlice:
    """Metadata mapping a single nn.Parameter into a contiguous slice of a Chunk."""

    param_id: int
    name: str
    offset: int
    numel: int
    shape: torch.Size
    state: TensorState = TensorState.HOLD


def _copy_into_storage_no_version_bump(target: torch.Tensor, src: torch.Tensor, non_blocking: bool = False) -> None:
    """Copy `src` into `target`'s UntypedStorage without bumping `target`'s autograd version."""
    alias = torch.empty(0, dtype=target.dtype, device=target.device)
    alias.set_(target.untyped_storage(), 0, (target.numel(),))
    alias.copy_(src, non_blocking=non_blocking)


class Chunk:
    """Fixed-size contiguous 1D memory buffer holding one or more parameter slices."""

    def __init__(
        self,
        chunk_id: int,
        chunk_type: ChunkType,
        capacity: int,
        dtype: torch.dtype,
        compute_device: torch.device,
        owner_rank: int = 0,
        local_rank: int = 0,
        pin_cpu_memory: bool = True,
    ) -> None:
        self.chunk_id = chunk_id
        self.chunk_type = chunk_type
        self.capacity = capacity
        self.dtype = dtype
        self.compute_device = compute_device
        self.owner_rank = owner_rank
        self.local_rank = local_rank
        self.pin_cpu_memory = pin_cpu_memory

        self._elem_size = torch.tensor([], dtype=dtype).element_size()
        self.used: int = 0
        self.slices: dict[int, TensorSlice] = {}
        self.params: dict[int, torch.nn.Parameter] = {}
        self.pin_count: int = 0
        self.comm_group_id: int = 0

        # Backing buffers:
        # - `device_payload`: lives on compute_device; storage resized to nbytes when resident, 0 when evicted.
        # - `cpu_backup`: pinned host buffer storing the authoritative copy when evicted (local chunks).
        self.device_payload: torch.Tensor | None = None
        self.cpu_backup: torch.Tensor | None = None
        self._resident_on_device: bool = False
        self._cpu_backup_valid: bool = False

    @property
    def is_local(self) -> bool:
        return self.owner_rank == self.local_rank

    @property
    def nbytes(self) -> int:
        return self.capacity * self._elem_size

    @property
    def is_resident(self) -> bool:
        """True if chunk storage is currently materialized on `compute_device`."""
        return self._resident_on_device

    @property
    def state(self) -> TensorState:
        """Aggregate chunk state from member tensors (COMPUTE > HOLD > HOLD_AFTER_FWD > HOLD_AFTER_BWD > FREE)."""
        if not self.slices:
            return TensorState.FREE
        states = {s.state for s in self.slices.values()}
        if TensorState.COMPUTE in states:
            return TensorState.COMPUTE
        if TensorState.HOLD in states:
            return TensorState.HOLD
        if TensorState.HOLD_AFTER_FWD in states:
            return TensorState.HOLD_AFTER_FWD
        if TensorState.HOLD_AFTER_BWD in states:
            return TensorState.HOLD_AFTER_BWD
        return TensorState.FREE

    @property
    def is_evictable(self) -> bool:
        return self._resident_on_device and self.pin_count == 0 and self.state != TensorState.COMPUTE

    def can_fit(self, numel: int) -> bool:
        return self.used + numel <= self.capacity

    def append_param(self, param: torch.nn.Parameter, name: str) -> TensorSlice:
        numel = param.numel()
        if not self.can_fit(numel):
            raise ValueError(
                f"Chunk {self.chunk_id} cannot fit param {name} ({numel} elems; {self.capacity - self.used} free)"
            )
        pid = id(param)
        sl = TensorSlice(
            param_id=pid,
            name=name,
            offset=self.used,
            numel=numel,
            shape=param.shape,
            state=TensorState.HOLD,
        )
        self.slices[pid] = sl
        self.params[pid] = param
        self.used += numel
        return sl

    def _alloc_cpu_backup(self, zero: bool = True) -> torch.Tensor:
        use_pin = self.pin_cpu_memory and self.compute_device.type == "cuda"
        if zero:
            return torch.zeros(self.capacity, dtype=self.dtype, device="cpu", pin_memory=use_pin)
        return torch.empty(self.capacity, dtype=self.dtype, device="cpu", pin_memory=use_pin)

    def init_param_storage(self, copy_from_params: bool = True) -> None:
        """Initialize backing storage for a PARAM_LOWP chunk.

        Local chunks store initial parameter values in `cpu_backup` (pinned CPU) and bind
        `nn.Parameter.data` to views of a zero-sized `device_payload` on `compute_device`.
        Remote chunks (ZeRO-DP) have no CPU backup and are materialized only via AllGather.
        """
        if self.is_local:
            self.cpu_backup = self._alloc_cpu_backup(zero=True)
            if copy_from_params:
                for pid, param in self.params.items():
                    sl = self.slices[pid]
                    if param.device.type != "meta":
                        self.cpu_backup.narrow(0, sl.offset, sl.numel).copy_(
                            param.detach().reshape(-1).to(device="cpu", dtype=self.dtype)
                        )
            self._cpu_backup_valid = True

        # Create persistent 1D device tensor, bind all nn.Parameter.data views first,
        # then immediately resize storage to 0 bytes (materialized on demand).
        self.device_payload = torch.empty(self.capacity, dtype=self.dtype, device=self.compute_device)
        for pid, param in self.params.items():
            sl = self.slices[pid]
            param.data = self.device_payload.narrow(0, sl.offset, sl.numel).view(sl.shape)
        self.device_payload.untyped_storage().resize_(0)
        self._resident_on_device = False

    def load_to_device(self, non_blocking: bool = False) -> int:
        """Materialize `device_payload` on `compute_device` and copy from `cpu_backup` (if local).

        Returns bytes transferred from CPU->device (0 if already resident).
        """
        if self._resident_on_device:
            return 0
        if self.device_payload is None:
            self.device_payload = torch.empty(self.capacity, dtype=self.dtype, device=self.compute_device)
        else:
            self.device_payload.untyped_storage().resize_(self.nbytes)
        self._resident_on_device = True

        if self.cpu_backup is not None and self._cpu_backup_valid:
            _copy_into_storage_no_version_bump(self.device_payload, self.cpu_backup, non_blocking=non_blocking)
            return self.nbytes
        return 0

    def evict_to_cpu(self, save_back: bool = False, non_blocking: bool = False) -> int:
        """Free `device_payload`'s GPU storage; optionally copy back to `cpu_backup` first.

        For read-only `PARAM_LOWP` chunks during forward/backward, `cpu_backup` is already
        up-to-date so `save_back=False` performs a 0-byte D2H free!
        Returns bytes transferred device->CPU.
        """
        if not self._resident_on_device:
            return 0
        transferred = 0
        if save_back and self.is_local:
            if self.cpu_backup is None:
                self.cpu_backup = self._alloc_cpu_backup(zero=False)
            self.cpu_backup.copy_(self.device_payload, non_blocking=non_blocking)
            self._cpu_backup_valid = True
            transferred = self.nbytes

        assert self.device_payload is not None
        self.device_payload.untyped_storage().resize_(0)
        self._resident_on_device = False
        return transferred

    def update_from_fp32(self, fp32_tensor: torch.Tensor) -> None:
        """Update this local PARAM_LOWP chunk from an updated FP32 master tensor after Adam step."""
        assert self.is_local
        if self.cpu_backup is None:
            self.cpu_backup = self._alloc_cpu_backup(zero=False)
        n = self.used
        if fp32_tensor.device.type == "cpu":
            self.cpu_backup.narrow(0, 0, n).copy_(fp32_tensor.to(dtype=self.dtype))
            self._cpu_backup_valid = True
            if self._resident_on_device and self.device_payload is not None:
                _copy_into_storage_no_version_bump(self.device_payload, self.cpu_backup)
        else:
            lowp_gpu = fp32_tensor.to(dtype=self.dtype)
            self.cpu_backup.narrow(0, 0, n).copy_(lowp_gpu.to("cpu"))
            self._cpu_backup_valid = True
            if self._resident_on_device and self.device_payload is not None:
                alias = torch.empty(0, dtype=self.dtype, device=self.device_payload.device)
                alias.set_(self.device_payload.untyped_storage(), 0, (self.capacity,))
                alias.narrow(0, 0, n).copy_(lowp_gpu)

    def set_tensor_state(self, param_id: int, state: TensorState) -> None:
        if param_id in self.slices:
            self.slices[param_id].state = state

    def set_all_states(self, state: TensorState) -> None:
        for sl in self.slices.values():
            sl.state = state

    def get_view(self, param_id: int) -> torch.Tensor:
        if not self._resident_on_device or self.device_payload is None:
            raise RuntimeError(f"Chunk {self.chunk_id} is not resident on compute_device")
        sl = self.slices[param_id]
        return self.device_payload.narrow(0, sl.offset, sl.numel).view(sl.shape)


class ChunkList:
    """Ordered collection of fixed-size Chunks with parameter->chunk lookup and ZeRO comm groups."""

    def __init__(
        self,
        chunk_type: ChunkType,
        chunk_size: int,
        dtype: torch.dtype,
        compute_device: torch.device,
        world_size: int = 1,
        rank: int = 0,
        pin_cpu_memory: bool = True,
    ) -> None:
        self.chunk_type = chunk_type
        self.chunk_size = chunk_size
        self.dtype = dtype
        self.compute_device = compute_device
        self.world_size = world_size
        self.rank = rank
        self.pin_cpu_memory = pin_cpu_memory

        self.chunks: list[Chunk] = []
        self.param_to_chunk: dict[int, Chunk] = {}
        self.comm_groups: list[list[Chunk]] = []

    def pack_parameters(self, named_params: Iterable[tuple[str, torch.nn.Parameter]]) -> None:
        """Pack parameters in execution/creation order into fixed-size chunks (Section 6.1.1)."""
        current: Chunk | None = None
        for name, param in named_params:
            if not param.requires_grad:
                continue
            numel = param.numel()
            if current is None or not current.can_fit(numel):
                cid = len(self.chunks)
                cap = max(self.chunk_size, numel)
                owner = cid % self.world_size
                current = Chunk(
                    chunk_id=cid,
                    chunk_type=self.chunk_type,
                    capacity=cap,
                    dtype=self.dtype,
                    compute_device=self.compute_device,
                    owner_rank=owner,
                    local_rank=self.rank,
                    pin_cpu_memory=self.pin_cpu_memory,
                )
                self.chunks.append(current)
            current.append_param(param, name)
            self.param_to_chunk[id(param)] = current

        self.comm_groups.clear()
        for g_idx, start in enumerate(range(0, len(self.chunks), self.world_size)):
            grp = self.chunks[start : start + self.world_size]
            for c in grp:
                c.comm_group_id = g_idx
            self.comm_groups.append(grp)

    def get_chunk(self, param: torch.nn.Parameter) -> Chunk:
        return self.param_to_chunk[id(param)]

    def get_comm_group(self, chunk: Chunk) -> list[Chunk]:
        return self.comm_groups[chunk.comm_group_id]

    def local_chunks(self) -> list[Chunk]:
        return [c for c in self.chunks if c.is_local]

    def resident_bytes(self) -> int:
        return sum(c.nbytes for c in self.chunks if c.is_resident)

    def cpu_backup_bytes(self) -> int:
        return sum(c.nbytes for c in self.chunks if c.cpu_backup is not None)
