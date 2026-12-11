# M7 benchmarks

T24 contains infrastructure and correctness tests only. DDP bucket/overlap and
tensor-parallel benchmarks are added with T20 and T25/T26.

- `bench_tp_transformer.py` (T26): TP 1/2/4 block correctness vs. an unsharded
  float64 reference plus median forward / forward+backward latency and
  AllReduce count/bytes per iteration. Run `python bench/bench_tp_transformer.py --help`.
