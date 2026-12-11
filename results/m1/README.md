# M1 reference result

CPU-only, `SIMULATED`, with `α=8 µs`, `β=20 GB/s`:

```bash
./build-codex/bench/sim_rooted_bench \
  --ranks 2,4,8,16 --alpha-us 8 --bw-GBps 20 \
  --min-bytes 1024 --max-bytes 16777216
```

```text
linear   = α + (p - 1)n/β
binomial = log2(p)(α + n/β)
```

Crossover: `n/β = (log2(p)-1)α / (p-1-log2(p))`.

| Ranks | Predicted crossover | Neighboring sweep observation |
|---:|---:|---|
| 2 | none | algorithms are identical |
| 4 | 160 kB (156.25 KiB) | linear wins at 128 KiB; binomial wins at 256 KiB |
| 8 | 80 kB (78.125 KiB) | linear wins at 64 KiB; binomial wins at 128 KiB |
| 16 | 43.6 kB (42.6 KiB) | linear wins at 32 KiB; binomial wins at 64 KiB |

Broadcast and Reduce have equal modeled makespans. Linear wins below the
crossover; binomial wins above it. `wall_time_us` is host overhead, not network time.
