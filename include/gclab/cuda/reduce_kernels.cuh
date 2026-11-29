#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>

namespace gclab::cuda {

enum class ReduceOp {
  Sum,
  Max,
};

void launch_reduce_float(float* destination, const float* source,
                         std::size_t count, ReduceOp op, cudaStream_t stream);

}  // namespace gclab::cuda
