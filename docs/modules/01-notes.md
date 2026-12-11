# M1 implementation notes

- `1 GB/s = 1,000 bytes/µs`; wire time is `bytes / (1000 × beta_GBps)`.
- Unlock before notifying; use `notify_all` because waiters may match different tags.
- Use one absolute deadline so wakeups cannot extend the timeout.
- Self-send is safe under eager buffering.
- NCCL count mismatches may hang or corrupt data; the simulator reports them.
- Virtual ranks support any Broadcast root; large-subtree-first preserves concurrency.
- Float Reduce order can change low bits because addition is non-associative.
- Rank failure aborts all channels so peers wake and the root error propagates.
