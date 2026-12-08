"""Runtime Memory Tracer for PatrickStar (Section 7.1 & 7.3 of arXiv:2108.05818).

During iteration 0 (the warm-up iteration), records at each execution moment j:
- overall GPU memory allocated
- model-data GPU memory (sum of GPU-resident chunks)
- derived non-model data memory N_j = max(0, overall_j - model_j)
- per-chunk access timeline (list of moments j when each chunk_id is needed)

In subsequent working iterations (iter >= 1), supplies:
1. Available GPU memory for model data at moment j:
       A_{j+1} = L - max(N_j, N_{j+1})
2. Next future access moment for any chunk_id via O(log T) binary search (Belady's OPT).
3. Peak non-model data memory for Device-Aware Hybrid Adam placement (Section 7.2).
"""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
import math


class RuntimeMemTracer:
    """Tracks non-model data footprint and chunk access moments across a training iteration."""

    def __init__(self, gpu_mem_limit_bytes: int, warmup_gpu_ratio: float = 0.20) -> None:
        self.gpu_mem_limit_bytes = gpu_mem_limit_bytes
        self.warmup_gpu_ratio = warmup_gpu_ratio

        self._warmup_done: bool = False
        self._moment: int = 0
        self._non_model_trace: list[int] = []
        self._chunk_moments: dict[int, list[int]] = defaultdict(list)
        self._peak_non_model_bytes: int = 0

    @property
    def is_warmup(self) -> bool:
        return not self._warmup_done

    @property
    def current_moment(self) -> int:
        return self._moment

    @property
    def total_moments(self) -> int:
        return len(self._non_model_trace)

    @property
    def peak_non_model_bytes(self) -> int:
        return self._peak_non_model_bytes

    def start_iteration(self) -> None:
        """Reset moment counter at the start of each training iteration."""
        self._moment = 0

    def finish_iteration(self) -> None:
        """Mark warm-up complete after iteration 0 finishes."""
        if not self._warmup_done:
            self._warmup_done = True

    def record_moment(
        self,
        chunk_ids: list[int],
        overall_gpu_bytes: int,
        model_data_gpu_bytes: int,
    ) -> int:
        """Record an operator execution moment j and advance the moment counter."""
        j = self._moment
        non_model = max(0, overall_gpu_bytes - model_data_gpu_bytes)

        if self.is_warmup:
            self._non_model_trace.append(non_model)
            if non_model > self._peak_non_model_bytes:
                self._peak_non_model_bytes = non_model
            for cid in chunk_ids:
                moments = self._chunk_moments[cid]
                if not moments or moments[-1] != j:
                    moments.append(j)
        else:
            # Exponential smoothing / max tracking if non-model memory grows slightly in later steps
            if j < len(self._non_model_trace):
                if non_model > self._non_model_trace[j]:
                    self._non_model_trace[j] = non_model
            if non_model > self._peak_non_model_bytes:
                self._peak_non_model_bytes = non_model

        self._moment += 1
        return j

    def available_model_gpu_bytes(self, moment: int | None = None) -> int:
        """Compute available GPU memory A_{j+1} for model-data chunks (Section 7.3).

        - During warm-up: conservative `warmup_gpu_ratio * L` (default 20% of L).
        - After warm-up: `max(0, L - max(N_j, N_{j+1}))`.
        """
        if self.is_warmup or not self._non_model_trace:
            return int(self.gpu_mem_limit_bytes * self.warmup_gpu_ratio)

        j = self._moment if moment is None else moment
        n = len(self._non_model_trace)
        n_cur = self._non_model_trace[min(j, n - 1)]
        n_nxt = self._non_model_trace[min(j + 1, n - 1)]
        reserved_non_model = max(n_cur, n_nxt)
        return max(0, self.gpu_mem_limit_bytes - reserved_non_model)

    def next_use_moment(self, chunk_id: int, after_moment: int | None = None) -> float:
        """Return the earliest future moment > `after_moment` when `chunk_id` is accessed.

        Uses binary search in O(log T). Returns `math.inf` if not needed again in this iteration.
        """
        moments = self._chunk_moments.get(chunk_id)
        if not moments:
            return math.inf
        cur = self._moment if after_moment is None else after_moment
        idx = bisect_right(moments, cur)
        if idx < len(moments):
            return float(moments[idx])
        return math.inf

    def gpu_margin_bytes(self, resident_param_bytes: int = 0) -> int:
        """Compute GPU margin space for Device-Aware Hybrid Adam (Section 7.2):

            margin = max(0, L - peak_non_model_data - resident_param_bytes)
        """
        return max(0, self.gpu_mem_limit_bytes - self._peak_non_model_bytes - resident_param_bytes)
