# CUDA M3 baseline comparison

> Pipeline check only: baseline and current are the same files. This is not a
> regression result.

## Environment

| Dataset | GPU | Driver | CUDA | Input files |
|---|---|---|---|---:|
| Baseline | NVIDIA L40S | 13.0 | 12.9 | 9 |
| Current | NVIDIA L40S | 13.0 | 12.9 | 9 |

## Status

| Status | Count |
|---|---:|
| PASS | 239 |
| WARN | 0 |
| FAIL | 0 |
| INVALID | 56 |
| NEW | 0 |
| MISSING | 0 |

## Current derived metrics

| Metric | Value |
|---|---:|
| Pinned H2D uplift at 1073741824 bytes | 14.83% |
| Pinned D2H uplift at 1073741824 bytes | 18.42% |
| P2P uplift at 1073741824 bytes | 16.76% |
| P2P direction asymmetry | 0.01% |
| P2P bidirectional scaling | 1.980x |
| Independent overlap speedup | 1.200x |
| Independent latency reduction | 16.69% |
| Event-dependent latency overhead | 0.97% |
| Legacy-default latency / serial latency | 1.000x |

## Non-passing configurations

| Status | Benchmark | Path | Bytes | Latency change | Bandwidth change | Reason |
|---|---|---|---:|---:|---:|---|
| INVALID | memcpy_bw | D2D | 4096 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | memcpy_bw | D2D | 16384 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | memcpy_bw | D2D | 32768 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | memcpy_bw | D2H | 2048 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | memcpy_bw | D2H | 4096 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | memcpy_bw | D2H | 8192 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | memcpy_bw | D2H | 33554432 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | memcpy_bw | H2D | 2048 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | memcpy_bw | H2D | 2048 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | memcpy_bw | H2D | 4096 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | memcpy_bw | H2D | 8192 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | memcpy_bw | H2D | 32768 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | HOST_STAGED | 1 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | HOST_STAGED | 2 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | HOST_STAGED | 8 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | HOST_STAGED | 16 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | HOST_STAGED | 32 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | HOST_STAGED | 64 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | HOST_STAGED | 128 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | HOST_STAGED | 256 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | HOST_STAGED | 512 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | HOST_STAGED | 1024 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | HOST_STAGED | 2048 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | HOST_STAGED | 8192 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | HOST_STAGED | 8 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | HOST_STAGED | 32 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | HOST_STAGED | 128 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | HOST_STAGED | 4096 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | HOST_STAGED | 8192 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | HOST_STAGED | 16384 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | HOST_STAGED | 32768 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | P2P | 1 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | P2P | 2 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | P2P | 4 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | P2P | 4 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | P2P | 8 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | P2P | 16 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | P2P | 32 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | P2P | 32 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | P2P | 64 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | P2P | 128 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | P2P | 128 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | P2P | 256 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | P2P | 256 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | P2P | 512 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | P2P | 512 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | P2P | 1024 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | P2P | 2048 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | P2P | 4096 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | P2P | 8192 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | P2P | 8192 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | P2P | 1 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | P2P | 2 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | P2P | 16 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | P2P | 128 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
| INVALID | p2p_bw | P2P | 8192 | +0.00% | +0.00% | baseline variation exceeds limit; current variation exceeds limit |
