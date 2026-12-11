"""T26 small TP Transformer-block benchmark: correctness + fwd/bwd latency.

Usage (CPU / Gloo):
    python bench/bench_tp_transformer.py --tp 1 2 4
    python bench/bench_tp_transformer.py --tp 2 --hidden 512 --ffn 1376 --heads 8 --seq 128

Each TP size prints one row (from rank 0):
    tp  max|dy|  max|dx|  fwd_ms  fwd+bwd_ms  allreduce/iter  allreduce_MiB/iter
The error columns compare against an unsharded TransformerBlock in float64 on
the same inputs; latency is the median over --iters after --warmup, with a
barrier before each timed iteration and max across ranks.
"""

from __future__ import annotations

import argparse
import functools
import statistics
import time

import torch

from gclab_torch import LaunchConfig, TracingComm, launch
from gclab_torch.tp import (
    TensorParallelTransformerBlock,
    TransformerBlock,
    TransformerConfig,
)


def _max_across_ranks(comm, value: float) -> float:
    # SUM-AllReduce only: use the one-hot trick to emulate a max-gather.
    slots = torch.zeros(comm.world_size, dtype=torch.float64)
    slots[comm.rank] = value
    return float(comm.all_reduce(slots).max())


def _worker(rank: int, world_size: int, comm, *, args: argparse.Namespace) -> None:
    config = TransformerConfig(
        hidden_size=args.hidden,
        ffn_size=args.ffn,
        num_heads=args.heads,
        bias=False,
        causal=True,
    )
    torch.manual_seed(args.seed)
    reference = TransformerBlock(config, dtype=torch.float64)
    x = torch.randn(args.batch, args.seq, args.hidden, dtype=torch.float64)
    dy = torch.randn_like(x)

    # --- correctness (float64) ------------------------------------------------
    parallel64 = TensorParallelTransformerBlock(config, comm, dtype=torch.float64)
    parallel64.load_from_reference(reference)
    ref_in, par_in = x.clone().requires_grad_(), x.clone().requires_grad_()
    ref_out, par_out = reference(ref_in), parallel64(par_in)
    ref_out.backward(dy)
    par_out.backward(dy)
    out_err = (par_out - ref_out).abs().max().item()
    grad_err = (par_in.grad - ref_in.grad).abs().max().item()

    # --- latency (benchmark dtype) --------------------------------------------
    dtype = getattr(torch, args.dtype)
    traced = TracingComm(comm)
    block = TensorParallelTransformerBlock(config, traced, dtype=dtype)
    block.load_from_reference(reference.to(dtype))
    xb, dyb = x.to(dtype), dy.to(dtype)

    fwd_ms: list[float] = []
    step_ms: list[float] = []
    for step in range(args.warmup + args.iters):
        comm.barrier()
        traced.clear_records()
        inp = xb.clone().requires_grad_()
        t0 = time.perf_counter()
        out = block(inp)
        t1 = time.perf_counter()
        out.backward(dyb)
        t2 = time.perf_counter()
        block.zero_grad(set_to_none=True)
        if step >= args.warmup:
            fwd_ms.append((t1 - t0) * 1e3)
            step_ms.append((t2 - t0) * 1e3)

    records = traced.records
    allreduce_count = sum(r.op == "all_reduce" for r in records)
    allreduce_mib = sum(r.input_bytes for r in records if r.op == "all_reduce") / 2**20

    fwd = _max_across_ranks(comm, statistics.median(fwd_ms))
    step = _max_across_ranks(comm, statistics.median(step_ms))
    out_err = _max_across_ranks(comm, out_err)
    grad_err = _max_across_ranks(comm, grad_err)

    if rank == 0:
        print(
            f"{world_size:>3}  {out_err:9.2e}  {grad_err:9.2e}  "
            f"{fwd:8.3f}  {step:10.3f}  {allreduce_count:>14}  {allreduce_mib:18.3f}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tp", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seq", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--ffn", type=int, default=688)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--backend", choices=["gloo", "nccl"], default="gloo")
    args = parser.parse_args()

    print(
        f"B={args.batch} S={args.seq} H={args.hidden} F={args.ffn} heads={args.heads} "
        f"dtype={args.dtype} backend={args.backend}"
    )
    print(" tp    max|dy|    max|dx|    fwd_ms  fwd+bwd_ms  allreduce/iter  allreduce_MiB/iter")
    for tp in args.tp:
        launch(
            functools.partial(_worker, args=args),
            LaunchConfig(world_size=tp, backend=args.backend, timeout_s=300.0),
        )


if __name__ == "__main__":
    main()
