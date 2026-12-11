"""T26: tensor-parallel Transformer block (SwiGLU FFN + multi-head attention).

Megatron-style layout, one f/g pair per sub-layer:

    FFN:   x ─f─┬─ gate_local = x W_gate_local^T ─┐
                └─ up_local   = x W_up_local^T   ─┴─ h_local = silu(gate) * up
           y = g(h_local W_down_local^T) + b_down

    Attn:  x ─f─ qkv_local = x W_qkv_local^T        # local heads only
           o_local = SDPA(q_local, k_local, v_local)  # no communication
           y = g(o_local W_o_local^T) + b_o

Forward: exactly one AllReduce per sub-layer (g).
Backward: exactly one AllReduce per sub-layer (f).

Local QKV weight layout contract (tests depend on it):
    With H = hidden, D = head_dim, heads [h0, h1) owned by this rank,
    qkv.weight (local) = cat([Wq[h0*D:h1*D], Wk[h0*D:h1*D], Wv[h0*D:h1*D]], dim=0)
    i.e. shape [3 * local_heads * D, H]; the reference packs [Wq; Wk; Wv] along
    dim 0, so a naive contiguous row shard of the reference weight is WRONG.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as functional
from torch import nn

from ..comm import Communicator
from .layers import (
    ColumnParallelLinear,
    RowParallelLinear,
    copy_to_tensor_parallel_region,
)
from .validate import require_divisible


# ---------------------------------------------------------------------------
# Configuration and validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TransformerConfig:
    hidden_size: int
    ffn_size: int
    num_heads: int
    bias: bool = False
    causal: bool = True
    norm_eps: float = 1e-6

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads


def validate_tp_partition(config: TransformerConfig, tp_size: int) -> None:
    """Reject configurations that cannot be split evenly across ``tp_size`` ranks."""

    if config.hidden_size <= 0 or config.ffn_size <= 0 or config.num_heads <= 0:
        raise ValueError(f"all sizes must be positive, got {config}")
    if config.hidden_size % config.num_heads != 0:
        raise ValueError(
            f"hidden_size={config.hidden_size} must be divisible by "
            f"num_heads={config.num_heads}"
        )
    require_divisible(config.num_heads, tp_size, name="num_heads")
    require_divisible(config.ffn_size, tp_size, name="ffn_size")
    # Implied by the two checks above, kept explicit for clearer error messages.
    require_divisible(config.hidden_size, tp_size, name="hidden_size")


# ---------------------------------------------------------------------------
# Unsharded reference modules (ground truth for tests and benchmarks)
# ---------------------------------------------------------------------------


class SwiGLUFFN(nn.Module):
    """down(silu(gate(x)) * up(x))."""

    def __init__(self, config: TransformerConfig, *, dtype: torch.dtype | None = None):
        super().__init__()
        kw = {"bias": config.bias, "dtype": dtype}
        self.gate_proj = nn.Linear(config.hidden_size, config.ffn_size, **kw)
        self.up_proj = nn.Linear(config.hidden_size, config.ffn_size, **kw)
        self.down_proj = nn.Linear(config.ffn_size, config.hidden_size, **kw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(functional.silu(self.gate_proj(x)) * self.up_proj(x))


class MultiHeadAttention(nn.Module):
    """Fused-QKV multi-head self-attention; qkv.weight rows are [Wq; Wk; Wv]."""

    def __init__(self, config: TransformerConfig, *, dtype: torch.dtype | None = None):
        super().__init__()
        self.config = config
        kw = {"bias": config.bias, "dtype": dtype}
        self.qkv_proj = nn.Linear(config.hidden_size, 3 * config.hidden_size, **kw)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, **kw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, hidden = x.shape
        heads, head_dim = self.config.num_heads, self.config.head_dim
        q, k, v = self.qkv_proj(x).split(hidden, dim=-1)
        # [B, S, H] -> [B, heads, S, D]
        q, k, v = (t.view(batch, seq, heads, head_dim).transpose(1, 2) for t in (q, k, v))
        o = functional.scaled_dot_product_attention(q, k, v, is_causal=self.config.causal)
        o = o.transpose(1, 2).reshape(batch, seq, hidden)
        return self.out_proj(o)


class TransformerBlock(nn.Module):
    """Pre-norm block: x + attn(norm1(x)), then + ffn(norm2(.))."""

    def __init__(self, config: TransformerConfig, *, dtype: torch.dtype | None = None):
        super().__init__()
        self.attn_norm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps, dtype=dtype)
        self.attn = MultiHeadAttention(config, dtype=dtype)
        self.ffn_norm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps, dtype=dtype)
        self.ffn = SwiGLUFFN(config, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        return x + self.ffn(self.ffn_norm(x))


# ---------------------------------------------------------------------------
# Tensor-parallel modules
# ---------------------------------------------------------------------------


class TensorParallelSwiGLUFFN(nn.Module):
    """SwiGLU FFN with column-parallel gate/up and row-parallel down.

    Local parameters:
        gate_proj.weight / up_proj.weight: [ffn / TP, hidden]
        down_proj.weight:                  [hidden, ffn / TP]
    """

    def __init__(
        self,
        config: TransformerConfig,
        comm: Communicator,
        *,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        validate_tp_partition(config, comm.world_size)
        self.config = config
        self.comm = comm
        self.local_ffn_size = config.ffn_size // comm.world_size
        kw = {"bias": config.bias, "dtype": dtype}
        self.gate_proj = ColumnParallelLinear(
            config.hidden_size, config.ffn_size, comm, gather_output=False, **kw
        )
        self.up_proj = ColumnParallelLinear(
            config.hidden_size, config.ffn_size, comm, gather_output=False, **kw
        )
        self.down_proj = RowParallelLinear(
            config.ffn_size, config.hidden_size, comm, input_is_parallel=True, **kw
        )

    def load_from_reference(self, reference: SwiGLUFFN) -> None:
        def bias(layer: nn.Linear) -> torch.Tensor | None:
            return layer.bias

        self.gate_proj.load_full_weight(reference.gate_proj.weight, bias(reference.gate_proj))
        self.up_proj.load_full_weight(reference.up_proj.weight, bias(reference.up_proj))
        self.down_proj.load_full_weight(reference.down_proj.weight, bias(reference.down_proj))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_parallel = copy_to_tensor_parallel_region(x, self.comm)
        gate_local = functional.linear(
            x_parallel, self.gate_proj.weight, self.gate_proj.bias
        )
        up_local = functional.linear(
            x_parallel, self.up_proj.weight, self.up_proj.bias
        )
        return self.down_proj(functional.silu(gate_local).mul_(up_local))


class TensorParallelAttention(nn.Module):
    """Head-sharded attention: column-parallel QKV, row-parallel output.

    Local parameters:
        qkv_proj.weight: [3 * local_heads * head_dim, hidden]  (see module docstring)
        out_proj.weight: [hidden, local_heads * head_dim]
    """

    def __init__(
        self,
        config: TransformerConfig,
        comm: Communicator,
        *,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        validate_tp_partition(config, comm.world_size)
        self.config = config
        self.comm = comm
        self.local_heads = config.num_heads // comm.world_size
        self.local_hidden = self.local_heads * config.head_dim
        kw = {"bias": config.bias, "dtype": dtype}
        self.qkv_proj = ColumnParallelLinear(
            config.hidden_size, 3 * config.hidden_size, comm, gather_output=False, **kw
        )
        self.out_proj = RowParallelLinear(
            config.hidden_size, config.hidden_size, comm, input_is_parallel=True, **kw
        )

    def load_from_reference(self, reference: MultiHeadAttention) -> None:
        hidden = self.config.hidden_size
        start = self.comm.rank * self.local_hidden
        end = start + self.local_hidden

        with torch.no_grad():
            self.qkv_proj.weight.view(3, self.local_hidden, hidden).copy_(
                reference.qkv_proj.weight.view(3, hidden, hidden)[:, start:end]
            )
            if self.qkv_proj.bias is not None and reference.qkv_proj.bias is not None:
                self.qkv_proj.bias.view(3, self.local_hidden).copy_(
                    reference.qkv_proj.bias.view(3, hidden)[:, start:end]
                )

        self.out_proj.load_full_weight(
            reference.out_proj.weight, reference.out_proj.bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv_local = self.qkv_proj(x)
        q, k, v = qkv_local.split(self.local_hidden, dim=-1)
        batch, seq, _ = q.shape
        q = q.view(batch, seq, self.local_heads, self.config.head_dim).transpose(1, 2)
        k = k.view(batch, seq, self.local_heads, self.config.head_dim).transpose(1, 2)
        v = v.view(batch, seq, self.local_heads, self.config.head_dim).transpose(1, 2)
        o = functional.scaled_dot_product_attention(q, k, v, is_causal=self.config.causal)
        o = o.transpose(1, 2).reshape(batch, seq, self.local_hidden)
        return self.out_proj(o)


class TensorParallelTransformerBlock(nn.Module):
    """Pre-norm block with TP attention/FFN; RMSNorm weights are replicated."""

    def __init__(
        self,
        config: TransformerConfig,
        comm: Communicator,
        *,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        validate_tp_partition(config, comm.world_size)
        self.attn_norm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps, dtype=dtype)
        self.attn = TensorParallelAttention(config, comm, dtype=dtype)
        self.ffn_norm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps, dtype=dtype)
        self.ffn = TensorParallelSwiGLUFFN(config, comm, dtype=dtype)

    def load_from_reference(self, reference: TransformerBlock) -> None:
        with torch.no_grad():
            self.attn_norm.weight.copy_(reference.attn_norm.weight)
            self.ffn_norm.weight.copy_(reference.ffn_norm.weight)
        self.attn.load_from_reference(reference.attn)
        self.ffn.load_from_reference(reference.ffn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        return x + self.ffn(self.ffn_norm(x))
