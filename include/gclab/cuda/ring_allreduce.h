#pragma once

#include <cstddef>
#include <vector>

#include "gclab/cuda/reduce_kernels.cuh"

namespace gclab::cuda {

// Central single-process executor. One host thread owns orchestration while
// work is enqueued on one stream per device. M4 will execute the common
// RingStep plan and use events for cross-device step dependencies.
class RingAllReduceExecutor {
 public:
  explicit RingAllReduceExecutor(std::vector<int> devices);
  ~RingAllReduceExecutor();

  RingAllReduceExecutor(const RingAllReduceExecutor&) = delete;
  RingAllReduceExecutor& operator=(const RingAllReduceExecutor&) = delete;

  void run(const std::vector<const float*>& send_buffers,
           const std::vector<float*>& receive_buffers, std::size_t count,
           ReduceOp op);

 private:
  std::vector<int> devices_;
  std::vector<cudaStream_t> streams_;
};

}  // namespace gclab::cuda
