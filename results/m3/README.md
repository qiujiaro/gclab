# M3 L40S measurement record

Three `MEASURED` runs per benchmark on 2×L40S, driver 13.0, CUDA 12.9.

## Main results

Three-run medians; transfer results use 1 GiB:

- pinned H2D bandwidth is 14.83% above pageable H2D;
- pinned D2H bandwidth is 18.42% above pageable D2H;
- direct P2P is 16.76% above host-staged;
- P2P asymmetry is 0.01%; bidirectional scaling is 1.980×;
- independent streams reduce makespan by 16.69% (1.200×);
- event dependency adds 0.97%; legacy-default equals serial.

## Artifacts and scope

- `*_run{1,2,3}.csv`: raw data.
- `analysis/`: summaries and plots.
- `stream_overlap_compute.ncu-repz`: profiler artifact.

`analysis/comparison.*` compares the dataset with itself and is not a regression
result. Noisy small-message rows remain `INVALID`. M6 must collect a new run.
