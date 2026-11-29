#include "gclab/common/ring_schedule.h"
#include "gclab/cuda/device_info.h"
#include "gclab/cuda/p2p_transport.h"
#include "gclab/cuda/reduce_kernels.cuh"
#include "gclab/cuda/ring_allreduce.h"
#include "gclab/cuda/timer.h"

int main() {
  // This target proves all public CUDA headers compose without requiring a GPU
  // at runtime. Real correctness tests are added beside it during M3/M4.
  return gclab::make_ring_allreduce_schedule(2, 0).empty() ? 1 : 0;
}
