#pragma once

#include <cuda_runtime_api.h>

#include <string>

#include "gclab/common/error.h"

namespace gclab::cuda {

inline void check(cudaError_t status, const char* expression, const char* file,
                  int line) {
  if (status == cudaSuccess) return;
  throw CommError(std::string("CUDA call failed: ") + expression + " at " + file +
                  ":" + std::to_string(line) + ": " + cudaGetErrorString(status));
}

}  // namespace gclab::cuda

#define GCLAB_CUDA_CHECK(expression) \
  ::gclab::cuda::check((expression), #expression, __FILE__, __LINE__)
