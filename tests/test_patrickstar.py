"""Unit and numerical-equivalence tests for PatrickStar-Mini."""
from __future__ import annotations

import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from patrickstar_mini import (
    PatrickStarConfig,
    PatrickStarEngine,
    RuntimeMemTracer,
    init_empty_weights,
)


class TinyTransformer(nn.Module):
    def __init__(self, vocab: int = 64, d_model: int = 32, n_layers: int = 4, use_ckpt: bool = False):
        super().__init__()
        self.use_ckpt = use_ckpt
        self.emb = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Linear(d_model * 2, d_model),
            )
            for _ in range(n_layers)
        ])
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        for layer in self.layers:
            if self.use_ckpt:
                h = h + checkpoint(layer, h, use_reentrant=False)
            else:
                h = h + layer(h)
        return self.head(h)


def test_numerical_equivalence_with_forced_eviction():
    """Verify PatrickStarEngine matches standard PyTorch AdamW under tight chunk eviction."""
    torch.manual_seed(123)
    ref_model = TinyTransformer(vocab=64, d_model=32, n_layers=4, use_ckpt=False)
    ps_model = copy.deepcopy(ref_model)

    lr = 1e-3
    wd = 0.01
    ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=wd)

    # Tiny chunk_size (2048 elems = 8 KiB in fp32) + tiny budget (32 KiB) forces constant eviction!
    cfg = PatrickStarConfig(
        chunk_size=2048,
        dtype=torch.float32,
        gpu_mem_limit_gb=32 / (1024 * 1024),  # ~32 KiB budget -> forces eviction every layer
        warmup_gpu_ratio=0.50,
        pin_cpu_memory=False,
        enable_hybrid_adam=False,
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=wd,
        max_grad_norm=None,
        device="cpu",
    )
    engine = PatrickStarEngine(ps_model, config=cfg)
    assert len(engine.param_chunks.chunks) >= 4

    for step in range(5):
        torch.manual_seed(1000 + step)
        x = torch.randint(0, 64, (2, 8))
        y = torch.randint(0, 64, (2, 8))

        # Reference PyTorch step
        ref_opt.zero_grad()
        ref_logits = ref_model(x)
        ref_loss = F.cross_entropy(ref_logits.view(-1, 64), y.view(-1))
        ref_loss.backward()
        ref_opt.step()

        # PatrickStar step
        ps_logits = engine(x)
        ps_loss = F.cross_entropy(ps_logits.view(-1, 64), y.view(-1))
        engine.backward(ps_loss)
        engine.step()

        assert torch.allclose(ps_loss, ref_loss, atol=1e-5, rtol=1e-5), (
            f"Step {step} loss mismatch: ps={ps_loss.item()} vs ref={ref_loss.item()}"
        )
        assert engine.mem_manager.stats.eviction_count > 0, "Expected forced chunk evictions under tight budget"

    # Compare final weights between ref_model and PatrickStar's FP32 master weights
    for (rname, rparam), (pname, pparam) in zip(ref_model.named_parameters(), ps_model.named_parameters()):
        assert rname == pname
        c = engine.param_chunks.get_chunk(pparam)
        sl = c.slices[id(pparam)]
        ps_w = engine.optimizer.states[c.chunk_id].fp32_param.narrow(0, sl.offset, sl.numel).view(sl.shape)
        max_diff = (ps_w - rparam.detach()).abs().max().item()
        assert max_diff < 1e-5, f"Param {rname} max_diff={max_diff}"


def test_activation_checkpointing_compatibility():
    """Verify PatrickStar works seamlessly with torch.utils.checkpoint (recompute during backward)."""
    torch.manual_seed(77)
    ref_model = TinyTransformer(vocab=32, d_model=16, n_layers=3, use_ckpt=False)
    ps_model = TinyTransformer(vocab=32, d_model=16, n_layers=3, use_ckpt=True)
    ps_model.load_state_dict(ref_model.state_dict())

    ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=1e-3, weight_decay=0.0)
    cfg = PatrickStarConfig(
        chunk_size=1024,
        dtype=torch.float32,
        gpu_mem_limit_gb=16 / (1024 * 1024),
        warmup_gpu_ratio=0.50,
        pin_cpu_memory=False,
        lr=1e-3,
        weight_decay=0.0,
        max_grad_norm=None,
        device="cpu",
    )
    engine = PatrickStarEngine(ps_model, config=cfg)

    for step in range(3):
        x = torch.randint(0, 32, (2, 6))
        y = torch.randint(0, 32, (2, 6))

        ref_opt.zero_grad()
        ref_loss = F.cross_entropy(ref_model(x).view(-1, 32), y.view(-1))
        ref_loss.backward()
        ref_opt.step()

        ps_loss = F.cross_entropy(engine(x).view(-1, 32), y.view(-1))
        engine.backward(ps_loss)
        engine.step()

        assert torch.allclose(ps_loss, ref_loss, atol=1e-5, rtol=1e-5)


def test_belady_opt_and_mem_tracer():
    """Verify RuntimeMemTracer non-model tracking & Belady's OPT next-use lookup."""
    L = 1000
    tracer = RuntimeMemTracer(gpu_mem_limit_bytes=L, warmup_gpu_ratio=0.20)
    assert tracer.is_warmup
    assert tracer.available_model_gpu_bytes() == 200

    # Simulate warm-up iteration: forward (0->1->2) then backward (2->1->0)
    tracer.start_iteration()
    tracer.record_moment([0], overall_gpu_bytes=300, model_data_gpu_bytes=100)  # j=0, N_0=200
    tracer.record_moment([1], overall_gpu_bytes=450, model_data_gpu_bytes=150)  # j=1, N_1=300
    tracer.record_moment([2], overall_gpu_bytes=600, model_data_gpu_bytes=200)  # j=2, N_2=400
    tracer.record_moment([2], overall_gpu_bytes=550, model_data_gpu_bytes=200)  # j=3, N_3=350
    tracer.record_moment([1], overall_gpu_bytes=400, model_data_gpu_bytes=150)  # j=4, N_4=250
    tracer.record_moment([0], overall_gpu_bytes=250, model_data_gpu_bytes=100)  # j=5, N_5=150
    tracer.finish_iteration()

    assert not tracer.is_warmup
    assert tracer.peak_non_model_bytes == 400
    # A_{j+1} = L - max(N_j, N_{j+1}): at j=1, max(300, 400) = 400 -> avail = 600
    assert tracer.available_model_gpu_bytes(moment=1) == 600
    # Belady's OPT: at moment j=1, chunk 0 next used at j=5, chunk 1 next used at j=4, chunk 2 at j=2
    assert tracer.next_use_moment(0, after_moment=1) == 5.0
    assert tracer.next_use_moment(1, after_moment=1) == 4.0
    assert tracer.next_use_moment(2, after_moment=1) == 2.0
    # After moment 5, no chunk is needed again in this iteration -> math.inf
    assert tracer.next_use_moment(0, after_moment=5) == math.inf
    # GPU margin space for Hybrid Adam: L - peak_non_model - resident_param
    assert tracer.gpu_margin_bytes(resident_param_bytes=100) == 500


def test_meta_device_empty_weights_initialization():
    """Verify models constructed under init_empty_weights() materialize cleanly into chunks."""
    with init_empty_weights():
        model = TinyTransformer(vocab=64, d_model=32, n_layers=2)
    assert all(p.device.type == "meta" for p in model.parameters())

    cfg = PatrickStarConfig(chunk_size=4096, dtype=torch.float32, device="cpu", pin_cpu_memory=False)
    engine = PatrickStarEngine(model, config=cfg)

    x = torch.randint(0, 64, (2, 8))
    y = torch.randint(0, 64, (2, 8))
    loss = F.cross_entropy(engine(x).view(-1, 64), y.view(-1))
    engine.backward(loss)
    gnorm = engine.step()
    assert math.isfinite(loss.item()) and math.isfinite(gnorm)


def _zero_dp_worker(rank: int, world_size: int, port: int, out_queue) -> None:
    import os
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(77)
        model = TinyTransformer(vocab=48, d_model=32, n_layers=2)
        cfg = PatrickStarConfig(
            chunk_size=1024,
            dtype=torch.float32,
            gpu_mem_limit_gb=16 / (1024 * 1024),
            warmup_gpu_ratio=0.5,
            pin_cpu_memory=False,
            enable_hybrid_adam=False,
            lr=1e-3,
            weight_decay=0.01,
            max_grad_norm=None,
            device="cpu",
        )
        engine = PatrickStarEngine(model, config=cfg)
        losses = []
        for step in range(3):
            torch.manual_seed(200 + step * 10 + rank)
            x = torch.randint(0, 48, (2, 8))
            y = torch.randint(0, 48, (2, 8))
            loss = F.cross_entropy(engine(x).view(-1, 48), y.view(-1))
            engine.backward(loss)
            engine.step()
            losses.append(float(loss.item()))
        out_queue.put((rank, losses, engine.mem_manager.stats.reduce_scatter_count))
    finally:
        dist.destroy_process_group()


def test_zero_dp_two_rank_gloo() -> None:
    """Verify multi-rank ZeRO-DP chunk sharding + AllGather + ReduceScatter on 2 Gloo ranks."""
    import socket
    import torch.multiprocessing as mp

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_zero_dp_worker, args=(r, 2, port, q)) for r in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0, f"worker exited with {p.exitcode}"

    results = [q.get() for _ in range(2)]
    for rank, losses, rs_cnt in results:
        assert len(losses) == 3 and all(math.isfinite(x) for x in losses)
        assert rs_cnt > 0, f"rank {rank} did not run ReduceScatter"
