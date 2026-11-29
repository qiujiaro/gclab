#include "gclab/cuda/ring_allreduce.h"

#include <cuda_runtime_api.h>

#include <utility>

#include "gclab/common/cuda_check.h"
#include "gclab/common/error.h"

namespace gclab::cuda {

RingAllReduceExecutor::RingAllReduceExecutor(std::vector<int> devices)
    : devices_(std::move(devices)) {
  if (devices_.empty()) throw CommError("RingAllReduceExecutor needs devices");
  streams_.reserve(devices_.size());
  try {
    for (int device : devices_) {
      GCLAB_CUDA_CHECK(cudaSetDevice(device));
      cudaStream_t stream = nullptr;
      GCLAB_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      streams_.push_back(stream);
    }
  } catch (...) {
    for (std::size_t index = 0; index < streams_.size(); ++index) {
      (void)cudaSetDevice(devices_[index]);
      (void)cudaStreamDestroy(streams_[index]);
    }
    throw;
  }
}

RingAllReduceExecutor::~RingAllReduceExecutor() {
  for (std::size_t index = 0; index < streams_.size(); ++index) {
    (void)cudaSetDevice(devices_[index]);
    (void)cudaStreamDestroy(streams_[index]);
  }
}

void RingAllReduceExecutor::run(
    const std::vector<const float*>& send_buffers,
    const std::vector<float*>& receive_buffers, std::size_t count, ReduceOp op) {
  (void)send_buffers;
  (void)receive_buffers;
  (void)count;
  (void)op;
  // M4 implementation order:
  // 1. validate buffers and enable P2P in both directions;
  // 2. seed per-device working buffers;
  // 3. execute make_ring_allreduce_schedule() ReduceScatter steps;
  // 4. reduce received chunks with launch_reduce_float();
  // 5. execute AllGather steps;
  // 6. use per-step CUDA events for dependencies, with one final sync only.
  throw NotImplemented("CUDA ring AllReduce executor (M4)");
}

}  // namespace gclab::cuda
