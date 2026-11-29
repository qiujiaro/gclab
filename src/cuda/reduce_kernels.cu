#include "gclab/cuda/reduce_kernels.cuh"

#include <cuda_runtime.h>

#include <cstddef>

#include "gclab/common/cuda_check.h"

namespace gclab::cuda {
namespace {

template <bool kSum>
__global__ void reduce_float_kernel(float* destination, const float* source,
                                    std::size_t count) {
  const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) return;
  destination[index] = kSum ? destination[index] + source[index]
                            : fmaxf(destination[index], source[index]);
}

}  // namespace

void launch_reduce_float(float* destination, const float* source,
                         std::size_t count, ReduceOp op, cudaStream_t stream) {
  if (count == 0) return;
  constexpr unsigned int kThreads = 256;
  const auto blocks = static_cast<unsigned int>((count + kThreads - 1) / kThreads);
  if (op == ReduceOp::Sum) {
    reduce_float_kernel<true><<<blocks, kThreads, 0, stream>>>(destination, source,
                                                               count);
  } else {
    reduce_float_kernel<false><<<blocks, kThreads, 0, stream>>>(destination, source,
                                                                count);
  }
  GCLAB_CUDA_CHECK(cudaGetLastError());
  // M4 optimization point: add float4 loads for aligned bodies and a scalar
  // tail, then measure rather than assuming vectorization is faster.
}

}  // namespace gclab::cuda
