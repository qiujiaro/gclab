"""T26 acceptance tests: tensor-parallel SwiGLU FFN, attention, and block.

Each TP worker builds the same unsharded reference (shared seed), loads its
shard, and checks forward output, input gradient, and every local parameter
gradient against the matching slice of the reference gradient.
"""

from __future__ import annotations

import functools
import unittest

import torch
from torch import nn

from gclab_torch import LaunchConfig, TracingComm, launch
from gclab_torch.tp import (
    MultiHeadAttention,
    SwiGLUFFN,
    TensorParallelAttention,
    TensorParallelSwiGLUFFN,
    TensorParallelTransformerBlock,
    TransformerBlock,
    TransformerConfig,
    validate_tp_partition,
)


_DTYPE = torch.float64
_SEED = 1234
_TP_SIZES = (1, 2, 4)
_BATCH, _SEQ = 3, 5  # deliberately odd


def _config(*, bias: bool, causal: bool = True) -> TransformerConfig:
    # head_dim=4, 8 heads, ffn=24: divisible by TP 1/2/4.
    return TransformerConfig(
        hidden_size=32, ffn_size=24, num_heads=8, bias=bias, causal=causal
    )


def _randomize(module: nn.Module) -> None:
    """Deterministic non-trivial parameters (RMSNorm weight is not all ones)."""

    generator = torch.Generator().manual_seed(_SEED)
    with torch.no_grad():
        for name, param in module.named_parameters():
            param.copy_(torch.randn(param.shape, generator=generator, dtype=_DTYPE) * 0.2)
            if "norm" in name:
                param.add_(1.0)


def _inputs(config: TransformerConfig) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(_SEED + 1)
    shape = (_BATCH, _SEQ, config.hidden_size)
    x = torch.randn(shape, generator=generator, dtype=_DTYPE)
    grad = torch.randn(shape, generator=generator, dtype=_DTYPE)
    return x, grad


def _shard(total: int, rank: int, world_size: int) -> slice:
    width = total // world_size
    return slice(rank * width, (rank + 1) * width)


def _qkv_rows(config: TransformerConfig, rank: int, world_size: int) -> torch.Tensor:
    """Row indices of the reference [Wq; Wk; Wv] owned by ``rank`` (layout contract)."""

    hidden = config.hidden_size
    local = _shard(hidden, rank, world_size)
    base = torch.arange(local.start, local.stop)
    return torch.cat([base, base + hidden, base + 2 * hidden])


def _run_pair(
    reference: nn.Module, parallel: nn.Module, config: TransformerConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run forward+backward on both modules; return their input gradients."""

    source, output_grad = _inputs(config)
    ref_in = source.clone().requires_grad_()
    par_in = source.clone().requires_grad_()

    ref_out = reference(ref_in)
    par_out = parallel(par_in)
    torch.testing.assert_close(par_out, ref_out)

    ref_out.backward(output_grad)
    par_out.backward(output_grad)
    torch.testing.assert_close(par_in.grad, ref_in.grad)
    return ref_in.grad, par_in.grad


# ---------------------------------------------------------------------------
# Gradient-slice assertions (shared by FFN / attention / block workers)
# ---------------------------------------------------------------------------


def _assert_ffn_grads(
    ref: SwiGLUFFN, par: TensorParallelSwiGLUFFN, rank: int, world_size: int
) -> None:
    cols = _shard(ref.gate_proj.out_features, rank, world_size)
    for name in ("gate_proj", "up_proj"):
        r, p = getattr(ref, name), getattr(par, name)
        torch.testing.assert_close(p.weight.grad, r.weight.grad[cols], msg=name)
        if r.bias is not None:
            torch.testing.assert_close(p.bias.grad, r.bias.grad[cols], msg=name)
    torch.testing.assert_close(par.down_proj.weight.grad, ref.down_proj.weight.grad[:, cols])
    if ref.down_proj.bias is not None:
        torch.testing.assert_close(par.down_proj.bias.grad, ref.down_proj.bias.grad)


def _assert_attn_grads(
    ref: MultiHeadAttention,
    par: TensorParallelAttention,
    config: TransformerConfig,
    rank: int,
    world_size: int,
) -> None:
    rows = _qkv_rows(config, rank, world_size)
    torch.testing.assert_close(par.qkv_proj.weight.grad, ref.qkv_proj.weight.grad[rows])
    if ref.qkv_proj.bias is not None:
        torch.testing.assert_close(par.qkv_proj.bias.grad, ref.qkv_proj.bias.grad[rows])
    cols = _shard(config.hidden_size, rank, world_size)
    torch.testing.assert_close(par.out_proj.weight.grad, ref.out_proj.weight.grad[:, cols])
    if ref.out_proj.bias is not None:
        torch.testing.assert_close(par.out_proj.bias.grad, ref.out_proj.bias.grad)


# ---------------------------------------------------------------------------
# Workers (module-level so spawn can pickle them)
# ---------------------------------------------------------------------------


def _ffn_worker(rank: int, world_size: int, comm: object, *, bias: bool) -> None:
    config = _config(bias=bias)
    reference = SwiGLUFFN(config, dtype=_DTYPE)
    _randomize(reference)
    parallel = TensorParallelSwiGLUFFN(config, comm, dtype=_DTYPE)
    parallel.load_from_reference(reference)

    assert parallel.gate_proj.weight.shape == (config.ffn_size // world_size, config.hidden_size)
    assert parallel.down_proj.weight.shape == (config.hidden_size, config.ffn_size // world_size)

    _run_pair(reference, parallel, config)
    _assert_ffn_grads(reference, parallel, rank, world_size)


def _attn_load_worker(rank: int, world_size: int, comm: object) -> None:
    """Check the QKV layout contract directly, before any forward pass."""

    config = _config(bias=True)
    reference = MultiHeadAttention(config, dtype=_DTYPE)
    _randomize(reference)
    parallel = TensorParallelAttention(config, comm, dtype=_DTYPE)
    parallel.load_from_reference(reference)

    rows = _qkv_rows(config, rank, world_size)
    torch.testing.assert_close(parallel.qkv_proj.weight, reference.qkv_proj.weight[rows])
    torch.testing.assert_close(parallel.qkv_proj.bias, reference.qkv_proj.bias[rows])
    cols = _shard(config.hidden_size, rank, world_size)
    torch.testing.assert_close(parallel.out_proj.weight, reference.out_proj.weight[:, cols])
    torch.testing.assert_close(parallel.out_proj.bias, reference.out_proj.bias)


def _attn_worker(
    rank: int, world_size: int, comm: object, *, bias: bool, causal: bool
) -> None:
    config = _config(bias=bias, causal=causal)
    reference = MultiHeadAttention(config, dtype=_DTYPE)
    _randomize(reference)
    parallel = TensorParallelAttention(config, comm, dtype=_DTYPE)
    parallel.load_from_reference(reference)
    assert parallel.local_heads == config.num_heads // world_size

    _run_pair(reference, parallel, config)
    _assert_attn_grads(reference, parallel, config, rank, world_size)


def _block_worker(rank: int, world_size: int, comm: object, *, bias: bool) -> None:
    config = _config(bias=bias)
    reference = TransformerBlock(config, dtype=_DTYPE)
    _randomize(reference)
    parallel = TensorParallelTransformerBlock(config, comm, dtype=_DTYPE)
    parallel.load_from_reference(reference)

    _run_pair(reference, parallel, config)
    _assert_attn_grads(reference.attn, parallel.attn, config, rank, world_size)
    _assert_ffn_grads(reference.ffn, parallel.ffn, rank, world_size)
    # Replicated norm weights must receive the full (not partial) gradient.
    for name in ("attn_norm", "ffn_norm"):
        torch.testing.assert_close(
            getattr(parallel, name).weight.grad,
            getattr(reference, name).weight.grad,
            msg=name,
        )


def _collective_count_worker(rank: int, world_size: int, comm: object) -> None:
    """One AllReduce forward (g) and one backward (f) per sub-layer, full [B,S,H]."""

    del rank, world_size
    config = _config(bias=False)
    x, grad = _inputs(config)
    full_shape = tuple(x.shape)
    full_bytes = x.numel() * x.element_size()

    def check(records: tuple, expected: int, label: str) -> None:
        ops = [r.op for r in records]
        assert ops == ["all_reduce"] * expected, f"{label}: got {ops}"
        for record in records:
            assert record.input_shape == full_shape, f"{label}: {record}"
            assert record.input_bytes == full_bytes, f"{label}: {record}"

    for module_type, reference_type in (
        (TensorParallelSwiGLUFFN, SwiGLUFFN),
        (TensorParallelAttention, MultiHeadAttention),
    ):
        label = module_type.__name__
        traced = TracingComm(comm)
        reference = reference_type(config, dtype=_DTYPE)
        _randomize(reference)
        module = module_type(config, traced, dtype=_DTYPE)
        module.load_from_reference(reference)

        out = module(x.clone().requires_grad_())
        check(traced.records, 1, f"{label} forward")
        out.backward(grad)
        check(traced.records, 2, f"{label} forward+backward")


# ---------------------------------------------------------------------------
# Validation-only tests (no process group)
# ---------------------------------------------------------------------------


class _ShapeOnlyComm:
    rank = 0
    world_size = 4
    backend = "test"


class TensorParallelTransformerTest(unittest.TestCase):
    def _launch_all_tp(self, worker, **kwargs) -> None:
        for world_size in _TP_SIZES:
            with self.subTest(world_size=world_size, **kwargs):
                launch(
                    functools.partial(worker, **kwargs),
                    LaunchConfig(world_size=world_size, timeout_s=60.0),
                )

    # -- partition validation ------------------------------------------------

    def test_validate_accepts_divisible_config(self) -> None:
        for tp in _TP_SIZES:
            validate_tp_partition(_config(bias=False), tp)

    def test_validate_rejects_bad_partitions(self) -> None:
        cases = [
            (TransformerConfig(hidden_size=30, ffn_size=24, num_heads=8), 1, "hidden_size=30.*num_heads=8"),
            (TransformerConfig(hidden_size=24, ffn_size=24, num_heads=6), 4, "num_heads=6.*divisible"),
            (TransformerConfig(hidden_size=32, ffn_size=30, num_heads=8), 4, "ffn_size=30.*divisible"),
        ]
        for config, tp, pattern in cases:
            with self.subTest(config=config, tp=tp):
                with self.assertRaisesRegex(ValueError, pattern):
                    validate_tp_partition(config, tp)

    def test_tp_modules_reject_bad_partitions_at_construction(self) -> None:
        comm = _ShapeOnlyComm()
        bad_heads = TransformerConfig(hidden_size=24, ffn_size=24, num_heads=6)
        bad_ffn = TransformerConfig(hidden_size=32, ffn_size=30, num_heads=8)
        with self.assertRaisesRegex(ValueError, "num_heads"):
            TensorParallelAttention(bad_heads, comm)
        with self.assertRaisesRegex(ValueError, "ffn_size"):
            TensorParallelSwiGLUFFN(bad_ffn, comm)
        with self.assertRaisesRegex(ValueError, "num_heads"):
            TensorParallelTransformerBlock(bad_heads, comm)

    # -- correctness vs. unsharded reference ---------------------------------

    def test_ffn_matches_reference(self) -> None:
        for bias in (False, True):
            self._launch_all_tp(_ffn_worker, bias=bias)

    def test_attention_qkv_shard_layout(self) -> None:
        self._launch_all_tp(_attn_load_worker)

    def test_attention_matches_reference(self) -> None:
        for bias in (False, True):
            for causal in (True, False):
                self._launch_all_tp(_attn_worker, bias=bias, causal=causal)

    def test_block_matches_reference(self) -> None:
        for bias in (False, True):
            self._launch_all_tp(_block_worker, bias=bias)

    # -- communication contract ----------------------------------------------

    def test_one_all_reduce_per_sublayer_each_direction(self) -> None:
        launch(_collective_count_worker, LaunchConfig(world_size=2, timeout_s=30.0))


if __name__ == "__main__":
    unittest.main()
